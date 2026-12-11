//! Tool access to a paged terrain. This is the target of upstream
//! `VoxelToolTerrain` and `VoxelToolLodTerrain`.
//!
//! Reads borrow the resident LOD-0 blocks directly. Every write is one
//! [`VoxelTerrainCore::try_edit_voxel`] transaction, so an edit marks its data
//! block modified, cascades to the parent LODs and invalidates the affected
//! meshes exactly like a single-voxel edit from the terrain node.

use super::voxel_tool::{ToolInputError, VoxelToolAccess};
use crate::math::funcs;
use crate::math::{Box3i, Vector3i};
use crate::meshers::blocky::BakedLibrary;
use crate::storage::voxel_buffer::{
    channel_id_from_index, get_default_raw_value, raw_voxel_to_real, MAX_CHANNELS, SDF_FAR_OUTSIDE,
};
use crate::storage::{
    ChannelDepth, ChannelId, MetadataValue, VoxelAreaEditor, VoxelBuffer, VoxelFormat,
};
use crate::terrain::{VoxelTerrainCore, VoxelTerrainDataView, VoxelTerrainRuntimeError};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// LOD index terrain tools read and write. Matches upstream tools, which edit
/// the finest LOD and let the storage cascade the edit upwards.
const EDIT_LOD: usize = 0;

/// [`VoxelToolAccess`] over a terrain's paged storage.
///
/// Reads borrow the resident LOD-0 blocks. Writes are buffered, one copy per
/// edited block, and published by [`VoxelToolAccess::post_edit`] as a single
/// [`VoxelTerrainCore::try_edit_voxels`] transaction per operation. A brush
/// therefore copies each affected block once per level however many of its
/// voxels change, and still marks its data blocks modified, cascades to the
/// parent LODs and invalidates the affected meshes exactly like the terrain
/// node's own single-voxel edits.
pub struct VoxelTerrainToolAccess<'a> {
    core: &'a mut VoxelTerrainCore,
    view: VoxelTerrainDataView,
    format: VoxelFormat,
    bounds: Box3i,
    streaming_enabled: bool,
    full_load_completed: bool,
    /// Edited level-0 blocks not published yet.
    drafts: Vec<BlockDraft>,
    /// Voxel range written since the last publication.
    pending_area: Option<Box3i>,
    /// Index of the draft found by the last lookup: brush loops have local
    /// reference, so this is usually the right one.
    recent_draft: usize,
    /// Why the last publication could not happen.
    edit_error: Option<ToolInputError>,
}

/// A private copy of one edited level-0 block.
struct BlockDraft {
    block_pos: Vector3i,
    voxels: VoxelBuffer,
    /// Part of `voxels` that differs from the storage, in block coordinates.
    dirty: Box3i,
    /// Channels written into `dirty`.
    channel_mask: u8,
    /// Whether the draft's voxel metadata differs from the storage. The
    /// draft then replaces the block's metadata whole.
    metadata_dirty: bool,
}

impl<'a> VoxelTerrainToolAccess<'a> {
    pub fn new(core: &'a mut VoxelTerrainCore) -> Self {
        let view = core.data();
        let settings = view.settings_snapshot();
        Self {
            core,
            view,
            format: settings.format,
            bounds: settings.bounds_in_voxels,
            streaming_enabled: settings.streaming_enabled,
            full_load_completed: settings.full_load_completed,
            drafts: Vec::new(),
            pending_area: None,
            recent_draft: 0,
            edit_error: None,
        }
    }

    /// Why the last operation could not publish its writes, if it could not.
    /// The writes are dropped in that case.
    pub fn take_edit_error(&mut self) -> Option<ToolInputError> {
        self.edit_error.take()
    }

    fn split(&self, pos: Vector3i) -> (Vector3i, Vector3i) {
        let shift = u32::from(self.view.block_size_po2());
        (pos >> shift, pos & ((1 << shift) - 1))
    }

    fn with_resident_block<R>(
        &self,
        block_pos: Vector3i,
        read: impl FnOnce(&VoxelBuffer) -> R,
    ) -> Option<R> {
        self.view.with_resident_voxels(block_pos, EDIT_LOD, read)
    }

    /// Whether the storage may materialize a block an edit needs.
    fn materializable(&self) -> bool {
        !self.streaming_enabled && self.full_load_completed
    }

    /// A block can take an edit when it holds voxels, or when the storage is
    /// allowed to materialize it on demand. The second rule mirrors
    /// `prepare_voxel_edit`, which refuses to materialize while streaming is
    /// enabled or a full load is still in progress.
    fn block_is_editable(&self, block_pos: Vector3i, materializable: bool) -> bool {
        materializable || self.with_resident_block(block_pos, |_| ()).is_some()
    }

    /// Publishing an edit also downscales each edited block into its parent,
    /// at every level above, in the same transaction, so that the levels keep
    /// agreeing. A streaming terrain never makes a block up, so those parents
    /// have to hold voxels already: a block the levels above have not caught
    /// up with yet reads fine, answers that it is not editable, and takes no
    /// edit, rather than an edit being refused after it was written.
    fn ancestors_hold_voxels(&self, block_pos: Vector3i) -> bool {
        let mut position = block_pos;
        (1..self.view.lod_count()).all(|lod_index| {
            position = position >> 1;
            self.view
                .with_resident_voxels(position, lod_index, |_| ())
                .is_some()
        })
    }

    fn draft_index(&self, block_pos: Vector3i) -> Option<usize> {
        // Linear search: one operation touches a handful of blocks.
        self.drafts
            .iter()
            .position(|draft| draft.block_pos == block_pos)
    }

    /// Like [`Self::draft_index`], checking the draft found last first:
    /// brush loops have local reference.
    fn draft_index_hinted(&self, block_pos: Vector3i) -> Option<usize> {
        if self
            .drafts
            .get(self.recent_draft)
            .is_some_and(|draft| draft.block_pos == block_pos)
        {
            return Some(self.recent_draft);
        }
        self.draft_index(block_pos)
    }

    fn load_draft(&self, block_pos: Vector3i) -> Option<BlockDraft> {
        let voxels = match self.with_resident_block(block_pos, VoxelBuffer::copy_to_owned) {
            Some(voxels) => voxels,
            None => {
                // The storage materializes this block when the edit is
                // published; only the voxels written on top of it matter here.
                let block_size = i32::try_from(self.view.block_size()).unwrap_or(i32::MAX);
                let mut voxels = VoxelBuffer::with_size(Vector3i::splat(block_size));
                for (channel, depth) in self.format.depths.iter().enumerate() {
                    voxels.set_channel_depth(channel, *depth);
                }
                voxels
            }
        };
        Some(BlockDraft {
            block_pos,
            voxels,
            dirty: Box3i::default(),
            channel_mask: 0,
            metadata_dirty: false,
        })
    }

    /// Index of the draft of `block_pos`, loading the block's copy first when
    /// the operation has not written it yet. `None` when the block cannot
    /// take an edit, or when its copy could not be allocated (reported
    /// through [`Self::take_edit_error`]).
    fn writable_draft(&mut self, block_pos: Vector3i) -> Option<usize> {
        if let Some(index) = self.draft_index_hinted(block_pos) {
            // The block passed the check when its draft was opened.
            self.recent_draft = index;
            return Some(index);
        }
        if !self.block_is_editable(block_pos, self.materializable()) {
            return None;
        }
        let draft = self.load_draft(block_pos)?;
        if self.drafts.try_reserve(1).is_err() {
            self.edit_error = Some(ToolInputError::AllocationFailed);
            return None;
        }
        self.drafts.push(draft);
        Some(self.drafts.len() - 1)
    }

    /// Widen the voxel range the next publication covers with `area`.
    fn extend_pending_area(&mut self, area: Box3i) {
        self.pending_area = Some(match self.pending_area {
            Some(pending) => Box3i::get_bounding_box(pending, area),
            None => area,
        });
    }

    /// Publish every buffered write as one terrain transaction.
    fn flush(&mut self) -> Result<(), ToolInputError> {
        let Some(area) = self.pending_area.take() else {
            return Ok(());
        };
        let Self { core, drafts, .. } = self;
        let mut editor = BlockDraftEditor {
            drafts,
            block_size_po2: core.data().block_size_po2(),
        };
        match core.try_edit_voxels(&area, &mut editor) {
            Ok(Some(_)) => Ok(()),
            Ok(None) => Err(ToolInputError::AreaNotEditable),
            Err(error) => Err(match error {
                VoxelTerrainRuntimeError::InvalidVoxelChannel { .. } => {
                    ToolInputError::InvalidChannel
                }
                VoxelTerrainRuntimeError::CapacityReservationFailed => {
                    ToolInputError::AllocationFailed
                }
                _ => ToolInputError::EditFailed,
            }),
        }
    }
}

impl<'a> VoxelTerrainToolAccess<'a> {
    /// Block size, or `None` when it exceeds the range of block coordinates.
    fn block_size(&self) -> Option<i32> {
        i32::try_from(self.view.block_size()).ok()
    }

    /// Remove the per-voxel values of `area` the storage holds. Only blocks
    /// holding one in `area` get a copy, on top of blocks the operation
    /// already wrote.
    fn erase_stored_values_in(&mut self, area: Box3i) {
        let Some(block_size) = self.block_size() else {
            return;
        };
        let mut erased: Option<Box3i> = None;
        for block_pos in area.downscaled(block_size).iter_cells() {
            let origin = block_pos * block_size;
            let inside = Box3i::new(origin, Vector3i::splat(block_size)).clipped(area);
            if inside.is_empty() {
                continue;
            }
            let holds_values = |access: &Self| {
                access.draft_index(block_pos).is_some()
                    || access.with_resident_block(block_pos, |voxels| {
                        voxels
                            .voxel_metadata_entries()
                            .any(|(position, _)| inside.contains_point(position))
                    }) == Some(true)
            };
            if !holds_values(self) {
                continue;
            }
            let Some(index) = self.writable_draft(block_pos) else {
                continue;
            };
            let local = Box3i::new(inside.position - origin, inside.size);
            self.drafts[index]
                .voxels
                .clear_voxel_metadata_in_area(&local);
            self.drafts[index].metadata_dirty = true;
            erased = Some(match erased {
                Some(erased) => Box3i::get_bounding_box(erased, inside),
                None => inside,
            });
        }
        if let Some(erased) = erased {
            self.extend_pending_area(erased);
        }
    }

    /// Adopt the per-voxel values of `src` inside `src_box`, moved by
    /// `dst_origin` (`dst = src position + dst_origin`). Only blocks a value
    /// lands in get a copy.
    fn copy_values_from(&mut self, src: &VoxelBuffer, src_box: Box3i, dst_origin: Vector3i) {
        let Some(block_size) = self.block_size() else {
            return;
        };
        if !src.has_voxel_metadata() {
            return;
        }
        let mut landings: Vec<(Vector3i, Box3i)> = Vec::new();
        for (position, _) in src.voxel_metadata_entries() {
            if !src_box.contains_point(position) {
                continue;
            }
            let Some(dst) = add_checked(position, dst_origin) else {
                continue;
            };
            if !self.bounds.contains_point(dst) {
                continue;
            }
            let (block_pos, _) = self.split(dst);
            match landings
                .iter_mut()
                .find(|(landing, _)| *landing == block_pos)
            {
                Some((_, landing)) => {
                    *landing =
                        Box3i::get_bounding_box(*landing, Box3i::new(dst, Vector3i::splat(1)))
                }
                None => landings.push((block_pos, Box3i::new(dst, Vector3i::splat(1)))),
            }
        }
        let mut copied: Option<Box3i> = None;
        for (block_pos, landing) in landings {
            let Some(index) = self.writable_draft(block_pos) else {
                continue;
            };
            let origin = block_pos * block_size;
            // Values are placed relative to the block: `dst - origin`.
            let Some(local_origin) = add_checked(dst_origin, -origin) else {
                continue;
            };
            self.drafts[index]
                .voxels
                .copy_voxel_metadata_in_area(src, src_box, local_origin);
            self.drafts[index].metadata_dirty = true;
            copied = Some(match copied {
                Some(copied) => Box3i::get_bounding_box(copied, landing),
                None => landing,
            });
        }
        if let Some(copied) = copied {
            self.extend_pending_area(copied);
        }
    }
}

/// Copies each buffered block's changed region into the transaction's copy of
/// that block.
struct BlockDraftEditor<'a> {
    drafts: &'a [BlockDraft],
    block_size_po2: u8,
}

impl VoxelAreaEditor for BlockDraftEditor<'_> {
    fn wants_block(&mut self, block_position: Vector3i) -> bool {
        self.drafts
            .iter()
            .any(|draft| draft.block_pos == block_position)
    }

    fn edit_block(&mut self, voxels: &mut VoxelBuffer, origin_in_voxels: Vector3i) -> bool {
        let block_position = origin_in_voxels >> u32::from(self.block_size_po2);
        let Some(draft) = self
            .drafts
            .iter()
            .find(|draft| draft.block_pos == block_position)
        else {
            return false;
        };
        let dirty = draft.dirty;
        for channel in 0..MAX_CHANNELS {
            if draft.channel_mask & (1 << channel) != 0 {
                voxels.copy_channel_from_area(
                    &draft.voxels,
                    dirty.position,
                    dirty.position + dirty.size,
                    dirty.position,
                    channel,
                );
            }
        }
        if draft.metadata_dirty {
            voxels.clone_metadata_from(&draft.voxels);
        }
        true
    }
}

fn add_checked(a: Vector3i, b: Vector3i) -> Option<Vector3i> {
    Some(Vector3i::new(
        a.x.checked_add(b.x)?,
        a.y.checked_add(b.y)?,
        a.z.checked_add(b.z)?,
    ))
}

fn sub_checked(a: Vector3i, b: Vector3i) -> Option<Vector3i> {
    Some(Vector3i::new(
        a.x.checked_sub(b.x)?,
        a.y.checked_sub(b.y)?,
        a.z.checked_sub(b.z)?,
    ))
}

impl VoxelToolAccess for VoxelTerrainToolAccess<'_> {
    fn channel_depth(&self, channel: usize) -> Option<ChannelDepth> {
        self.format.depths.get(channel).copied()
    }

    fn editable_bounds(&self) -> Option<Box3i> {
        Some(self.bounds)
    }

    fn get_voxel(&mut self, pos: Vector3i, channel: usize) -> Option<u64> {
        if !self.bounds.contains_point(pos) {
            return None;
        }
        let (block_pos, local) = self.split(pos);
        // Reads see the writes of the operation in progress.
        if let Some(index) = self.draft_index_hinted(block_pos) {
            self.recent_draft = index;
            let draft = &self.drafts[index];
            return Some(draft.voxels.get_voxel(local.x, local.y, local.z, channel));
        }
        self.with_resident_block(block_pos, |voxels| {
            voxels.get_voxel(local.x, local.y, local.z, channel)
        })
    }

    fn set_voxel(&mut self, pos: Vector3i, channel: usize, value: u64) -> bool {
        if !self.bounds.contains_point(pos) {
            return false;
        }
        let (block_pos, local) = self.split(pos);
        let Some(index) = self.writable_draft(block_pos) else {
            return false;
        };
        let draft = &mut self.drafts[index];
        draft
            .voxels
            .set_voxel(value, local.x, local.y, local.z, channel);
        let written = Box3i::new(local, Vector3i::splat(1));
        draft.dirty = if draft.channel_mask == 0 {
            written
        } else {
            Box3i::get_bounding_box(draft.dirty, written)
        };
        draft.channel_mask |= 1 << channel;
        self.extend_pending_area(Box3i::new(pos, Vector3i::splat(1)));
        true
    }

    fn get_voxel_metadata(&mut self, pos: Vector3i) -> Option<MetadataValue> {
        if !self.bounds.contains_point(pos) {
            return None;
        }
        let (block_pos, local) = self.split(pos);
        // Reads see the writes of the operation in progress.
        if let Some(index) = self.draft_index_hinted(block_pos) {
            self.recent_draft = index;
            return self.drafts[index].voxels.voxel_metadata(local).cloned();
        }
        self.with_resident_block(block_pos, |voxels| voxels.voxel_metadata(local).cloned())
            .flatten()
    }

    fn set_voxel_metadata(&mut self, pos: Vector3i, value: Option<MetadataValue>) -> bool {
        if !self.bounds.contains_point(pos) {
            return false;
        }
        let (block_pos, local) = self.split(pos);
        let Some(index) = self.writable_draft(block_pos) else {
            return false;
        };
        self.drafts[index]
            .voxels
            .set_voxel_metadata(local, value.unwrap_or(MetadataValue::Nil));
        self.drafts[index].metadata_dirty = true;
        self.extend_pending_area(Box3i::new(pos, Vector3i::splat(1)));
        true
    }

    fn erase_voxel_metadata_in_area(&mut self, area: &Box3i) {
        let inside = area.clipped(self.bounds);
        if !inside.is_empty() {
            self.erase_stored_values_in(inside);
        }
    }

    fn copy_voxel_metadata_in_area(
        &mut self,
        src: &VoxelBuffer,
        src_box: Box3i,
        dst_origin: Vector3i,
    ) {
        self.copy_values_from(src, src_box, dst_origin);
    }

    fn is_area_editable(&self, area: &Box3i) -> bool {
        if !self.bounds.encloses(*area) {
            return false;
        }
        let materializable = self.materializable();
        let block_size = i32::try_from(self.view.block_size()).unwrap_or(i32::MAX);
        let block_box = area.downscaled(block_size);
        block_box.all_cells_match(|block_pos| {
            self.block_is_editable(block_pos, materializable)
                && (materializable || self.ancestors_hold_voxels(block_pos))
        })
    }

    /// Missing voxels read as far outside, like upstream `VoxelData::get_voxel_f`.
    fn get_voxel_f(&mut self, pos: Vector3i, channel: usize) -> f32 {
        match self.get_voxel(pos, channel) {
            Some(raw) => raw_voxel_to_real(raw, self.format.depths[channel]),
            None => SDF_FAR_OUTSIDE,
        }
    }

    fn post_edit(&mut self, _area: &Box3i) {
        if let Err(error) = self.flush() {
            self.edit_error = Some(error);
        }
        self.drafts.clear();
        self.recent_draft = 0;
    }

    fn defer_edit(&mut self, area: &Box3i, editor: super::voxel_tool::BoxedBlockEditor) -> bool {
        // Writes buffered so far belong below the queued edit.
        if let Err(error) = self.flush() {
            self.edit_error = Some(error);
            return false;
        }
        self.core.try_defer_edit(*area, editor).is_ok()
    }

    fn copy(&mut self, pos: Vector3i, dst: &mut VoxelBuffer, channels_mask: u8) {
        let Some(max_pos) = add_checked(pos, dst.size()) else {
            return VoxelToolAccess::copy(self, pos, dst, channels_mask);
        };
        let shift = u32::from(self.view.block_size_po2());
        let last_block = (max_pos - Vector3i::splat(1)) >> shift;
        let block_box = Box3i::from_min_max(pos >> shift, last_block + Vector3i::splat(1));
        let block_extent = Vector3i::splat(1 << shift);
        for block_pos in block_box.iter_cells() {
            let block_origin = block_pos << shift;
            let Some(src_min) = sub_checked(pos, block_origin) else {
                continue;
            };
            let Some(dst_min) = sub_checked(block_origin, pos) else {
                continue;
            };
            // A block with unpublished writes is read from its draft.
            let draft = self
                .drafts
                .iter()
                .find(|draft| draft.block_pos == block_pos);
            let copied = match draft {
                Some(draft) => {
                    copy_block_area(&draft.voxels, src_min, dst, channels_mask);
                    Some(())
                }
                None => self.with_resident_block(block_pos, |voxels| {
                    copy_block_area(voxels, src_min, dst, channels_mask)
                }),
            };
            // Inexistent blocks default to "empty space".
            if copied.is_none() {
                for channel in 0..MAX_CHANNELS {
                    if channels_mask & (1 << channel) == 0 {
                        continue;
                    }
                    let depth = self.format.depths[channel];
                    let default = channel_id_from_index(channel)
                        .map(|id| get_default_raw_value(id, depth))
                        .unwrap_or(0);
                    dst.fill_area(default, dst_min, dst_min + block_extent, channel);
                }
            }
        }
    }
}

/// Copy the selected channels of one block into `dst`, so that the block's
/// voxel at `src_min` lands at the destination's origin. `src_min` is
/// negative when the block starts inside the copied area; the copy clips it
/// and moves the destination along.
fn copy_block_area(
    source: &VoxelBuffer,
    src_min: Vector3i,
    dst: &mut VoxelBuffer,
    channels_mask: u8,
) {
    for channel in 0..MAX_CHANNELS {
        if channels_mask & (1 << channel) == 0 {
            continue;
        }
        dst.set_channel_depth(channel, source.channel_depth(channel));
        dst.copy_channel_from_area(source, src_min, source.size(), Vector3i::zero(), channel);
    }
}

// ---------------------------------------------------------------------------
// Blocky random ticks
// ---------------------------------------------------------------------------

/// Distinguishes generators created within the same nanosecond.
static TOOL_RANDOM_SALT: AtomicU64 = AtomicU64::new(0);

/// Small PCG generator (64-bit state, 32-bit output), so random ticks need no
/// dependency. Stands in for upstream `RandomPCG`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolRandom {
    state: u64,
}

impl ToolRandom {
    /// A generator with a fixed seed, for reproducible ticks.
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_mul(6364136223846793005).wrapping_add(1),
        }
    }

    /// A generator seeded from the clock, for gameplay ticks.
    pub fn randomized() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| u64::try_from(elapsed.as_nanos()).unwrap_or(0))
            .unwrap_or(0);
        let salt = TOOL_RANDOM_SALT.fetch_add(1, Ordering::Relaxed);
        Self::new((nanos.rotate_left(17)) ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    /// Next value in `0..u32::MAX`.
    pub fn next_u32(&mut self) -> u32 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let xorshifted = (((self.state >> 18) ^ self.state) >> 27) as u32;
        xorshifted.rotate_right((self.state >> 59) as u32)
    }

    /// Uniform value in `0..max`. `max` must be positive.
    fn below(&mut self, max: i32) -> i32 {
        debug_assert!(max > 0);
        i32::try_from(self.next_u32() % max as u32).unwrap_or(0)
    }
}

/// Pick `voxel_count` voxels at random inside `voxel_box` and call `callback`
/// with the position and value of those whose model is random-tickable and has
/// a tag in `tags_mask`. Blocks are chosen at random and picked in batches of
/// `batch_count` to limit block lookups. Stops early when `callback` returns
/// `false`. Matches `run_blocky_random_tick`.
#[allow(clippy::too_many_arguments)]
pub fn run_blocky_random_tick(
    access: &mut dyn VoxelToolAccess,
    voxel_box: Box3i,
    block_size: i32,
    library: &BakedLibrary,
    random: &mut ToolRandom,
    voxel_count: i32,
    batch_count: i32,
    tags_mask: u32,
    mut callback: impl FnMut(Vector3i, u64) -> bool,
) -> Result<(), ToolInputError> {
    if batch_count <= 0 {
        return Err(ToolInputError::InvalidTickBatchCount);
    }
    if voxel_count < 0 {
        return Err(ToolInputError::InvalidTickVoxelCount);
    }
    if voxel_box.size.x < 0 || voxel_box.size.y < 0 || voxel_box.size.z < 0 {
        return Err(ToolInputError::InvalidAreaSize);
    }
    if voxel_box.is_empty() || voxel_count == 0 {
        return Ok(());
    }

    let type_channel = ChannelId::Type.index();
    let block_box = voxel_box.downscaled(block_size);
    let block_count = funcs::ceildiv(voxel_count, batch_count);
    // An extra, shorter batch covers the remainder.
    let remainder = voxel_count % batch_count;
    let last_batch_count = if remainder > 0 {
        remainder
    } else {
        batch_count
    };
    let block_volume = u64::try_from(block_size)
        .ok()
        .and_then(|size| size.checked_pow(3))
        .unwrap_or(0);
    if block_volume == 0 {
        return Ok(());
    }
    let block_extent = Vector3i::splat(block_size);

    for block_index in 0..block_count {
        let block_pos = block_box.position
            + Vector3i::new(
                random.below(block_box.size.x),
                random.below(block_box.size.y),
                random.below(block_box.size.z),
            );
        let block_origin = block_pos * block_size;
        // Only the part of the block inside the area is picked from.
        let local_box = voxel_box.clipped(Box3i::new(block_origin, block_extent));
        let local_box = Box3i::new(local_box.position - block_origin, local_box.size);
        if local_box.is_empty() {
            continue;
        }
        let volume_ratio = local_box.size.volume_u64() as f32 / block_volume as f32;
        let full_batch = if block_index == block_count - 1 {
            last_batch_count
        } else {
            batch_count
        };
        let local_batch_count = (full_batch as f32 * volume_ratio).ceil() as i32;

        // Picks are read first: the callback may edit through the tool.
        let mut picks = Vec::new();
        picks
            .try_reserve_exact(local_batch_count.max(0) as usize)
            .map_err(|_| ToolInputError::AllocationFailed)?;
        for _ in 0..local_batch_count {
            let position = local_box.position
                + Vector3i::new(
                    random.below(local_box.size.x),
                    random.below(local_box.size.y),
                    random.below(local_box.size.z),
                );
            if let Some(value) = access.get_voxel(position, type_channel) {
                picks.push((position, value));
            }
        }
        for (position, value) in picks {
            let Some(model) = library.models.get(value as usize) else {
                continue;
            };
            if model.is_random_tickable
                && (model.tags_mask & tags_mask) != 0
                && !callback(position, value)
            {
                return Ok(());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edition::voxel_tool::{ToolInputError, ToolMode, VoxelToolOps, VoxelToolState};
    use crate::engine::MeshingDependency;
    use crate::generators::base::VoxelGenerator;
    use crate::generators::simple::Flat;
    use crate::math::{conv, Vector3f};
    use crate::meshers::TransvoxelMesher;
    use crate::storage::voxel_buffer::{
        raw_voxel_to_real, QUANTIZED_SDF_16_BITS_SCALE_INV, SDF_FAR_OUTSIDE,
    };
    use crate::storage::VoxelData;
    use crate::streams::MemoryStream;
    use crate::terrain::lod_clipbox::LodClipboxSettings;
    use crate::terrain::{MeshDemand, ViewerUpdate};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    fn viewer() -> ViewerUpdate {
        ViewerUpdate {
            id: 1,
            world_position_voxels: Vector3i::zero(),
            horizontal_view_distance_voxels: 48,
            vertical_view_distance_voxels: 48,
            demand: MeshDemand {
                visuals: true,
                collisions: false,
            },
        }
    }

    fn make_data() -> (VoxelData, Arc<dyn VoxelGenerator>) {
        let mut data = VoxelData::new();
        data.set_bounds(Box3i::new(Vector3i::splat(-1024), Vector3i::splat(2048)));
        let generator: Arc<dyn VoxelGenerator> = Arc::new(Flat::default());
        data.set_generator(Some(generator.clone()));
        (data, generator)
    }

    fn fixed_lod_core() -> VoxelTerrainCore {
        let (data, generator) = make_data();
        let meshing = MeshingDependency::new(Arc::new(TransvoxelMesher::new()), Some(generator));
        VoxelTerrainCore::new(data, Arc::new(MemoryStream::new()), meshing)
    }

    fn variable_lod_core(lod_count: u8) -> VoxelTerrainCore {
        let (data, generator) = make_data();
        variable_lod_core_from(data, generator, lod_count)
    }

    fn variable_lod_core_from(
        data: VoxelData,
        generator: Arc<dyn VoxelGenerator>,
        lod_count: u8,
    ) -> VoxelTerrainCore {
        let block_size = i32::try_from(data.block_size()).unwrap();
        let meshing = MeshingDependency::new(Arc::new(TransvoxelMesher::new()), Some(generator));
        let settings = LodClipboxSettings {
            data_block_size: block_size,
            mesh_block_size: block_size,
            lod_count,
            lod0_distance_voxels: 48,
            secondary_distance_voxels: 96,
            unload_hysteresis_blocks: 2,
        };
        VoxelTerrainCore::new_variable_lod(data, Arc::new(MemoryStream::new()), meshing, settings)
            .expect("variable LOD core")
    }

    fn tick(core: &mut VoxelTerrainCore) -> usize {
        let events = core.try_process(&[viewer()]).expect("viewer process tick");
        core.wait_for_pending_tasks();
        std::thread::sleep(Duration::from_millis(1));
        events.len()
    }

    /// Page the blocks around the origin in, like a viewer arriving.
    fn load_around_origin(core: &mut VoxelTerrainCore) {
        let area = Box3i::from_min_max(Vector3i::splat(-20), Vector3i::splat(20));
        for _ in 0..400 {
            tick(core);
            let loaded = VoxelTerrainToolAccess::new(core).is_area_editable(&area);
            if loaded {
                return;
            }
        }
        panic!("terrain blocks around the origin did not load");
    }

    /// Let queued mesh work finish and count the lifecycle events it emits.
    fn settle_meshing(core: &mut VoxelTerrainCore, ticks: usize) -> usize {
        (0..ticks).map(|_| tick(core)).sum()
    }

    fn sdf_state(allow_out_of_bounds: bool) -> VoxelToolState {
        VoxelToolState::default()
            .with_channel(ChannelId::Sdf)
            .with_allow_out_of_bounds(allow_out_of_bounds)
    }

    fn resident_voxel_f(
        core: &VoxelTerrainCore,
        block_pos: Vector3i,
        local: Vector3i,
        channel: usize,
    ) -> Option<f32> {
        core.data()
            .block_snapshot(block_pos, 0)
            .and_then(|block| block.into_voxels())
            .map(|voxels| voxels.get_voxel_f(local.x, local.y, local.z, channel))
    }

    fn block_count(core: &VoxelTerrainCore) -> usize {
        core.data().resident_block_count(0)
    }

    /// Prints brush timings. Run with
    /// `cargo test -p voxel-core brush_timings -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn brush_timings() {
        for (label, mut core) in [
            ("fixed LOD", fixed_lod_core()),
            ("variable LOD x3", variable_lod_core(3)),
        ] {
            load_around_origin(&mut core);
            settle_meshing(&mut core, 10);
            let state = sdf_state(false);
            for radius in [4.0f32, 8.0, 12.0, 16.0] {
                let side = (radius * 2.0 + 3.0) as i64;
                let voxels = side * side * side;
                let started = Instant::now();
                {
                    let mut access = VoxelTerrainToolAccess::new(&mut core);
                    let mut ops = VoxelToolOps::new(&state, &mut access);
                    ops.do_sphere(Vector3f::new(0.0, 20.0, 0.0), radius)
                        .unwrap();
                }
                let elapsed = started.elapsed();
                eprintln!(
                    "{label}: sphere r={radius} box={voxels} voxels: {elapsed:?} ({:.1} ns/voxel)",
                    elapsed.as_nanos() as f64 / voxels as f64
                );
                settle_meshing(&mut core, 10);
            }
        }
    }

    /// Every voxel of every block within `block_range` of the origin, at
    /// every LOD, with each block's flags: all an edit can change.
    type BlockPicture = (usize, Vector3i, Option<(Vec<u64>, [bool; 3])>);

    fn storage_picture(core: &VoxelTerrainCore, block_range: i32) -> Vec<BlockPicture> {
        let view = core.data();
        let block_size = i32::try_from(view.block_size()).unwrap();
        let mut picture = Vec::new();
        for lod_index in 0..view.lod_count() {
            let range = Box3i::new(
                Vector3i::splat(-block_range),
                Vector3i::splat(2 * block_range),
            );
            for position in range.iter_cells() {
                let entry = view.block_snapshot(position, lod_index).map(|block| {
                    let voxels = block.voxels();
                    let mut values = Vec::new();
                    for z in 0..block_size {
                        for y in 0..block_size {
                            for x in 0..block_size {
                                for channel in 0..MAX_CHANNELS {
                                    values.push(voxels.get_voxel(x, y, z, channel));
                                }
                            }
                        }
                    }
                    (
                        values,
                        [
                            block.is_modified(),
                            block.is_edited(),
                            block.needs_lodding(),
                        ],
                    )
                });
                picture.push((lod_index, position, entry));
            }
        }
        picture
    }

    /// Applies a fixed list of voxel writes through `VoxelAreaEditor`.
    struct ListedWrites {
        block_size_po2: u8,
        /// Block position -> (voxel position, channel, value).
        writes: std::collections::HashMap<Vector3i, Vec<(Vector3i, usize, u64)>>,
    }

    impl ListedWrites {
        fn new(core: &VoxelTerrainCore) -> Self {
            Self {
                block_size_po2: core.data().block_size_po2(),
                writes: std::collections::HashMap::new(),
            }
        }

        fn push(&mut self, position: Vector3i, channel: usize, value: u64) {
            let block_position = position >> u32::from(self.block_size_po2);
            self.writes
                .entry(block_position)
                .or_default()
                .push((position, channel, value));
        }
    }

    impl VoxelAreaEditor for ListedWrites {
        fn wants_block(&mut self, block_position: Vector3i) -> bool {
            self.writes.contains_key(&block_position)
        }

        fn edit_block(&mut self, voxels: &mut VoxelBuffer, origin_in_voxels: Vector3i) -> bool {
            let block_position = origin_in_voxels >> u32::from(self.block_size_po2);
            let Some(writes) = self.writes.get(&block_position) else {
                return false;
            };
            for &(position, channel, value) in writes {
                let local = position - origin_in_voxels;
                voxels.set_voxel(value, local.x, local.y, local.z, channel);
            }
            true
        }
    }

    /// One value per voxel, varying per position and channel.
    fn test_value(position: Vector3i, channel: usize) -> u64 {
        let salt = (position.x.wrapping_mul(73856093)
            ^ position.y.wrapping_mul(19349663)
            ^ position.z.wrapping_mul(83492791)) as u64;
        (salt + channel as u64 * 977) % 4096
    }

    type LocationSet<T> = std::collections::HashSet<T>;

    fn affected_set(
        outcome: &crate::terrain::AreaEditOutcome,
    ) -> LocationSet<crate::meshers::MeshBlockLocation> {
        outcome.affected_mesh_blocks.iter().copied().collect()
    }

    #[test]
    fn area_edit_matches_single_voxel_edits_for_a_filled_box() {
        // Aligned on block bounds, so every touched block is fully written.
        let area = Box3i::new(Vector3i::splat(-32), Vector3i::splat(32));
        for (label, mut single, mut batched) in [
            ("fixed", fixed_lod_core(), fixed_lod_core()),
            ("variable", variable_lod_core(3), variable_lod_core(3)),
        ] {
            load_around_origin(&mut single);
            load_around_origin(&mut batched);
            let sdf = ChannelId::Sdf.index();
            let type_channel = ChannelId::Type.index();
            assert!(
                VoxelTerrainToolAccess::new(&mut single).is_area_editable(&area),
                "{label}"
            );

            let mut writes = ListedWrites::new(&batched);
            let mut touched_meshes = LocationSet::new();
            for position in area.iter_cells() {
                for channel in [sdf, type_channel] {
                    let value = test_value(position, channel);
                    let outcome = single
                        .try_edit_voxel(value, position, channel)
                        .unwrap()
                        .unwrap_or_else(|| panic!("{label}: {position:?} was not editable"));
                    touched_meshes.extend(outcome.affected_mesh_blocks);
                    writes.push(position, channel, value);
                }
            }
            let outcome = batched
                .try_edit_voxels(&area, &mut writes)
                .unwrap()
                .unwrap_or_else(|| panic!("{label}: area was not editable"));

            assert_eq!(
                outcome.edited_blocks.len(),
                8,
                "{label}: two blocks per axis"
            );
            assert_eq!(
                affected_set(&outcome),
                touched_meshes,
                "{label}: the same meshes are invalidated"
            );
            assert_eq!(
                storage_picture(&single, 6),
                storage_picture(&batched, 6),
                "{label}: storage must match the per-voxel path at every LOD"
            );
        }
    }

    #[test]
    fn area_edit_touches_only_the_blocks_the_editor_claims() {
        // An L-shaped set of single-voxel writes in three different blocks.
        let positions = [
            Vector3i::new(1, 8, 1),
            Vector3i::new(-1, 9, 3),
            Vector3i::new(-20, 10, 5),
            Vector3i::new(2, 11, -18),
        ];
        for (label, mut single, mut batched) in [
            ("fixed", fixed_lod_core(), fixed_lod_core()),
            ("variable", variable_lod_core(2), variable_lod_core(2)),
        ] {
            load_around_origin(&mut single);
            load_around_origin(&mut batched);
            let channel = ChannelId::Sdf.index();
            let mut writes = ListedWrites::new(&batched);
            let mut touched_meshes = LocationSet::new();
            for position in positions {
                let value = test_value(position, channel);
                let outcome = single
                    .try_edit_voxel(value, position, channel)
                    .unwrap()
                    .unwrap();
                touched_meshes.extend(outcome.affected_mesh_blocks);
                writes.push(position, channel, value);
            }

            // The requested area covers far more blocks than are written.
            let area = Box3i::from_min_max(Vector3i::splat(-48), Vector3i::splat(48));
            let outcome = batched
                .try_edit_voxels(&area, &mut writes)
                .unwrap()
                .unwrap_or_else(|| panic!("{label}: area was not editable"));

            let block_size_po2 = batched.data().block_size_po2();
            let edited: LocationSet<Vector3i> = outcome
                .edited_blocks
                .iter()
                .map(|(location, _)| location.position)
                .collect();
            let expected: LocationSet<Vector3i> = positions
                .iter()
                .map(|position| *position >> u32::from(block_size_po2))
                .collect();
            assert_eq!(edited, expected, "{label}: only written blocks are edited");
            // Meshes around the bounding box may be invalidated without a
            // voxel behind them, but nothing the per-voxel path touches may be
            // missed.
            assert!(
                touched_meshes.is_subset(&affected_set(&outcome)),
                "{label}: missing {:?}",
                touched_meshes.difference(&affected_set(&outcome))
            );
            assert_eq!(
                storage_picture(&single, 6),
                storage_picture(&batched, 6),
                "{label}: storage must match the per-voxel path at every LOD"
            );
        }
    }

    #[test]
    fn committed_edits_report_their_blocks_until_taken() {
        let mut core = fixed_lod_core();
        load_around_origin(&mut core);
        let channel = ChannelId::Sdf.index();
        let block_size = 1 << core.data().block_size_po2();

        assert!(core
            .try_edit_voxel(7, Vector3i::new(3, 4, 5), channel)
            .unwrap()
            .is_some());
        let areas = core.take_edited_areas();
        assert_eq!(areas.len(), 1);
        assert_eq!(
            areas[0],
            Box3i::new(Vector3i::zero(), Vector3i::splat(block_size))
        );
        assert!(core.take_edited_areas().is_empty());

        // One entry per committed edit, even when an edit changes no value.
        let area = Box3i::new(Vector3i::splat(-5), Vector3i::splat(block_size * 2));
        let outcome = core
            .try_edit_voxels(&area, &mut |voxels: &mut VoxelBuffer, _origin: Vector3i| {
                voxels.set_voxel(9, 1, 2, 3, channel);
                true
            })
            .unwrap()
            .unwrap();
        let areas = core.take_edited_areas();
        assert_eq!(areas.len(), 1);
        // Voxels -5..26 reach blocks -1, 0 and 1 on every axis.
        assert_eq!(
            areas[0],
            Box3i::new(
                Vector3i::splat(-block_size),
                Vector3i::splat(block_size * 3)
            )
        );
        assert_eq!(outcome.edited_blocks.len(), 27);

        // A declined edit reports nothing.
        core.try_edit_voxel(7, Vector3i::new(900, 3, -900), channel)
            .unwrap();
        assert!(core.take_edited_areas().is_empty());
    }

    #[test]
    fn block_replacement_reaches_resident_blocks_in_the_terrain_format() {
        let mut core = fixed_lod_core();
        load_around_origin(&mut core);
        let block_size_po2 = u32::from(core.data().block_size_po2());
        let block_size = 1 << block_size_po2;
        let channel = ChannelId::Sdf.index();
        let origin = Vector3i::zero();
        let mut replacement = VoxelBuffer::with_size(Vector3i::splat(block_size));
        core.data().format().configure_buffer(&mut replacement);
        replacement.fill(5, channel);
        assert_ne!(
            resident_raw(&core, Vector3i::new(1, 2, 3), channel),
            Some(5)
        );

        assert!(core.try_set_block_data(origin, &replacement).unwrap());
        for offset in [Vector3i::new(1, 2, 3), Vector3i::splat(block_size - 1)] {
            assert_eq!(resident_raw(&core, offset, channel), Some(5));
        }

        // A buffer of another size is refused.
        let mut small = VoxelBuffer::with_size(Vector3i::splat(block_size / 2));
        core.data().format().configure_buffer(&mut small);
        assert!(!core.try_set_block_data(origin, &small).unwrap());
        assert_eq!(
            resident_raw(&core, Vector3i::new(1, 2, 3), channel),
            Some(5)
        );

        // A buffer of other channel depths reaches the block converted to the
        // terrain's: distances keep their meaning, within a step of it.
        let step = QUANTIZED_SDF_16_BITS_SCALE_INV / 32767.0;
        let mut shallow = VoxelBuffer::with_size(Vector3i::splat(block_size));
        shallow.set_channel_depth(channel, ChannelDepth::Bit8);
        shallow.set_voxel_f(-3.0, 0, 0, 0, channel);
        let source_value = shallow.get_voxel_f(0, 0, 0, channel);
        assert!(core.try_set_block_data(origin, &shallow).unwrap());
        assert!(
            (resident_voxel_f(&core, origin, Vector3i::zero(), channel).unwrap() - source_value)
                .abs()
                <= step
        );
        // The untouched voxels keep the source's default: as far outside as
        // its depth goes.
        assert!(
            (resident_voxel_f(&core, origin, Vector3i::new(1, 2, 3), channel).unwrap() - 10.0)
                .abs()
                <= step
        );
        // Its voxel metadata comes along, replacing the block's.
        let mut with_metadata = VoxelBuffer::with_size(Vector3i::splat(block_size));
        core.data().format().configure_buffer(&mut with_metadata);
        with_metadata.fill(5, channel);
        with_metadata.set_voxel_metadata(Vector3i::new(1, 2, 3), MetadataValue::Int(1));
        assert!(core.try_set_block_data(origin, &with_metadata).unwrap());
        assert_eq!(
            resident_metadata(&core, Vector3i::new(1, 2, 3)),
            Some(MetadataValue::Int(1))
        );

        // A block streaming never loaded is refused and storage is untouched.
        let far = Vector3i::new(900, 3, -900) >> block_size_po2;
        let picture = storage_picture(&core, 6);
        assert!(!core.try_set_block_data(far, &replacement).unwrap());
        assert_eq!(storage_picture(&core, 6), picture);
    }

    fn resident_metadata(core: &VoxelTerrainCore, position: Vector3i) -> Option<MetadataValue> {
        let shift = u32::from(core.data().block_size_po2());
        let (block_pos, local) = (position >> shift, position & ((1 << shift) - 1));
        core.data()
            .with_resident_voxels(block_pos, 0, |voxels| voxels.voxel_metadata(local).cloned())
            .flatten()
    }

    #[test]
    fn terrain_tool_edits_voxel_metadata() {
        let mut core = fixed_lod_core();
        load_around_origin(&mut core);
        let state = VoxelToolState::default();
        let position = Vector3i::new(1, 2, 3);
        // Beyond the blocks the viewer paged in.
        let unloaded = Vector3i::splat(4000);
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            assert_eq!(ops.get_voxel_metadata(position), None);
            assert!(ops
                .set_voxel_metadata(unloaded, Some(MetadataValue::Int(1)))
                .is_err());
            ops.set_voxel_metadata(position, Some(MetadataValue::Bytes(vec![7, 7])))
                .unwrap();
            // A read sees the write of the operation in progress.
            assert_eq!(
                ops.get_voxel_metadata(position),
                Some(MetadataValue::Bytes(vec![7, 7]))
            );
        }
        assert_eq!(
            resident_metadata(&core, position),
            Some(MetadataValue::Bytes(vec![7, 7]))
        );
        // A metadata-only edit is an edit: the block must be saved again.
        assert!(core
            .data()
            .block_snapshot(Vector3i::zero(), 0)
            .unwrap()
            .is_edited());
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            assert_eq!(
                access.get_voxel_metadata(position),
                Some(MetadataValue::Bytes(vec![7, 7]))
            );
            assert_eq!(access.get_voxel_metadata(unloaded), None);
            // Removing is a write too.
            assert!(access.set_voxel_metadata(position, Some(MetadataValue::Int(8))));
            assert!(access.set_voxel_metadata(position, None));
            assert_eq!(access.get_voxel_metadata(position), None);
            // Writes reach the storage when the operation publishes them.
            access.post_edit(&Box3i::new(position, Vector3i::splat(1)));
            assert_eq!(access.take_edit_error(), None);
        }
        assert_eq!(resident_metadata(&core, position), None);

        // Copy and paste carry the values.
        let mut clipboard = VoxelBuffer::with_size(Vector3i::splat(4));
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            ops.set_voxel_metadata(position, Some(MetadataValue::Int(3)))
                .unwrap();
            ops.copy(position, &mut clipboard, 0, true);
        }
        assert_eq!(
            clipboard.voxel_metadata(Vector3i::zero()),
            Some(&MetadataValue::Int(3))
        );
        // Without the flag the clipboard keeps its values.
        clipboard.clear_all_voxel_metadata();
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            ops.copy(position, &mut clipboard, 0, false);
        }
        assert_eq!(clipboard.voxel_metadata(Vector3i::zero()), None);
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            // The source has no value: the target's own is erased.
            let target = Vector3i::new(17, 18, 19);
            ops.set_voxel_metadata(target, Some(MetadataValue::Int(9)))
                .unwrap();
            ops.paste(target, &clipboard, 0);
        }
        // The pasted area had a value and the source has none: it is erased.
        assert_eq!(resident_metadata(&core, Vector3i::new(17, 18, 19)), None);
        let mut source = VoxelBuffer::with_size(Vector3i::splat(4));
        source.set_voxel_metadata(Vector3i::new(1, 1, 1), MetadataValue::Bytes(vec![5, 5]));
        let pasted = Vector3i::new(-9, 3, 12);
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            ops.paste(pasted, &source, 0);
        }
        assert_eq!(
            resident_metadata(&core, pasted + Vector3i::splat(1)),
            Some(MetadataValue::Bytes(vec![5, 5]))
        );
        assert_eq!(resident_metadata(&core, pasted), None);
    }

    #[test]
    fn metadata_values_are_erased_in_the_area_only() {
        let mut core = fixed_lod_core();
        load_around_origin(&mut core);
        let state = VoxelToolState::default();
        let kept = Vector3i::new(-5, -5, -5);
        let removed = [Vector3i::new(0, 0, 0), Vector3i::new(15, 3, 7)];
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            ops.set_voxel_metadata(kept, Some(MetadataValue::Int(1)))
                .unwrap();
            for position in removed {
                ops.set_voxel_metadata(position, Some(MetadataValue::Int(2)))
                    .unwrap();
            }
        }
        {
            let area = Box3i::new(Vector3i::zero(), Vector3i::splat(16));
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            access.erase_voxel_metadata_in_area(&area);
            // Erasing an unloaded area changes nothing and creates no block.
            access.erase_voxel_metadata_in_area(&Box3i::new(
                Vector3i::splat(4000),
                Vector3i::splat(64),
            ));
            access.post_edit(&area);
            assert_eq!(access.take_edit_error(), None);
        }
        for position in removed {
            assert_eq!(resident_metadata(&core, position), None);
        }
        assert_eq!(resident_metadata(&core, kept), Some(MetadataValue::Int(1)));
        // A block without values in the area keeps its values elsewhere.
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            access.erase_voxel_metadata_in_area(&Box3i::new(
                Vector3i::splat(-16),
                Vector3i::splat(4),
            ));
            access.post_edit(&Box3i::new(Vector3i::splat(-16), Vector3i::splat(4)));
            assert_eq!(access.take_edit_error(), None);
        }
        assert_eq!(resident_metadata(&core, kept), Some(MetadataValue::Int(1)));
    }

    #[test]
    fn area_edit_declines_blocks_streaming_cannot_materialize() {
        let mut core = fixed_lod_core();
        load_around_origin(&mut core);
        let channel = ChannelId::Sdf.index();
        // Inside the volume, but far from the viewer so streaming never
        // loaded it.
        let far = Vector3i::new(900, 3, -900);
        let resident_before = block_count(&core);

        // Claiming an unloaded block rejects the whole edit, like the
        // per-voxel path, and leaves storage untouched.
        let mut writes = ListedWrites::new(&core);
        writes.push(Vector3i::new(0, 8, 0), channel, 1);
        writes.push(far, channel, 1);
        let area = Box3i::from_min_max(Vector3i::new(-1, -1, -901), Vector3i::new(901, 4, 1));
        assert!(core.try_edit_voxels(&area, &mut writes).unwrap().is_none());
        assert_eq!(block_count(&core), resident_before);
        let untouched = storage_picture(&core, 6);

        // Declining that block lets the rest through.
        let mut writes = ListedWrites::new(&core);
        writes.push(Vector3i::new(0, 8, 0), channel, 1);
        let outcome = core.try_edit_voxels(&area, &mut writes).unwrap().unwrap();
        assert_eq!(outcome.edited_blocks.len(), 1);
        assert_ne!(storage_picture(&core, 6), untouched);
        assert!(!core.data().block_has_voxels(far >> 4, 0));
    }

    fn resident_raw(core: &VoxelTerrainCore, position: Vector3i, channel: usize) -> Option<u64> {
        let block_size_po2 = core.data().block_size_po2();
        let block_position = position >> u32::from(block_size_po2);
        let local = position & ((1 << u32::from(block_size_po2)) - 1);
        core.data()
            .block_snapshot(block_position, 0)
            .map(|block| block.voxels().get_voxel(local.x, local.y, local.z, channel))
    }

    #[test]
    fn buffered_tool_writes_are_published_when_the_operation_ends() {
        let mut core = fixed_lod_core();
        load_around_origin(&mut core);
        let channel = ChannelId::Type.index();
        // Each write is published when its operation ends.
        {
            let state = VoxelToolState::default();
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            {
                let mut ops = VoxelToolOps::new(&state, &mut access);
                ops.set_voxel(Vector3i::new(0, 8, 0), 42).unwrap();
                ops.set_voxel(Vector3i::new(17, 9, -3), 43).unwrap();
            }
            assert_eq!(access.take_edit_error(), None);
        }
        assert_eq!(
            resident_raw(&core, Vector3i::new(0, 8, 0), channel),
            Some(42)
        );
        assert_eq!(
            resident_raw(&core, Vector3i::new(17, 9, -3), channel),
            Some(43)
        );
        assert!(core
            .data()
            .block_snapshot(Vector3i::zero(), 0)
            .unwrap()
            .is_edited());

        // With out-of-bounds edits allowed, a brush reaching an unloaded block
        // publishes its loaded part only, and does not create that block.
        let resident_before = block_count(&core);
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            {
                let state = VoxelToolState::default().with_allow_out_of_bounds(true);
                let mut ops = VoxelToolOps::new(&state, &mut access);
                ops.do_sphere(Vector3f::new(4000.0, 8.0, 0.0), 2.0).unwrap();
            }
            assert_eq!(access.take_edit_error(), None);
        }
        assert_eq!(block_count(&core), resident_before);
    }

    #[test]
    fn loaded_area_is_editable_and_unloaded_area_is_not() {
        let mut core = fixed_lod_core();
        let bounds = core.data().bounds();
        let near = Box3i::from_min_max(Vector3i::splat(-10), Vector3i::splat(10));
        assert!(
            !VoxelTerrainToolAccess::new(&mut core).is_area_editable(&near),
            "nothing is loaded before paging"
        );
        load_around_origin(&mut core);
        let access = VoxelTerrainToolAccess::new(&mut core);
        assert!(access.is_area_editable(&near));
        assert_eq!(access.editable_bounds(), Some(bounds));
        assert_eq!(
            access.channel_depth(ChannelId::Sdf.index()),
            Some(ChannelDepth::Bit16)
        );
        // In blocks the viewer never paged in.
        let far = Box3i::from_min_max(Vector3i::splat(4000), Vector3i::splat(4010));
        assert!(!access.is_area_editable(&far));
        // Partly unloaded areas are rejected as a whole.
        let partial = Box3i::from_min_max(Vector3i::splat(-10), Vector3i::splat(4000));
        assert!(!access.is_area_editable(&partial));
        // Outside the volume.
        let outside = Box3i::from_min_max(Vector3i::splat(-1030), Vector3i::splat(-1020));
        assert!(!access.is_area_editable(&outside));
    }

    #[test]
    fn sphere_edit_writes_voxels_marks_blocks_and_remeshes() {
        let sdf = ChannelId::Sdf.index();
        let mut core = fixed_lod_core();
        load_around_origin(&mut core);
        settle_meshing(&mut core, 10);

        // `Flat` leaves the air above its ground plane with a positive SDF.
        let state = sdf_state(false);
        let started = Instant::now();
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            assert!(ops.get_voxel_f(Vector3i::new(0, 8, 0)) > 0.0);
            ops.do_sphere(Vector3f::new(0.0, 8.0, 0.0), 3.0).unwrap();
            assert!(ops.get_voxel_f(Vector3i::new(0, 8, 0)) < 0.0);
            assert!(ops.get_voxel_f(Vector3i::new(0, 12, 0)) > 0.0);
        }
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(5),
            "sphere edit took {elapsed:?}"
        );

        assert!(core
            .data()
            .block_snapshot(Vector3i::zero(), 0)
            .is_some_and(|block| block.is_modified()));
        assert!(
            resident_voxel_f(&core, Vector3i::zero(), Vector3i::new(0, 8, 0), sdf).unwrap() < 0.0
        );

        let events = settle_meshing(&mut core, 60);
        assert!(events > 0, "an edit must schedule mesh updates");
    }

    #[test]
    fn edit_outside_loaded_area_is_rejected_without_creating_blocks() {
        let sdf = ChannelId::Sdf.index();
        let mut core = fixed_lod_core();
        load_around_origin(&mut core);
        let state = sdf_state(false);
        let blocks_before = block_count(&core);
        let far = Vector3f::new(4096.0, 8.0, -4096.0);
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            assert_eq!(
                ops.do_sphere(far, 3.0),
                Err(ToolInputError::AreaNotEditable)
            );
            assert_eq!(
                ops.do_point(conv::floor_to_int(far)),
                Err(ToolInputError::AreaNotEditable)
            );
            assert_eq!(ops.get_voxel_f(conv::floor_to_int(far)), SDF_FAR_OUTSIDE);
        }
        assert_eq!(block_count(&core), blocks_before);

        // Negative coordinates inside the loaded area behave like positive ones.
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            assert!(ops.get_voxel_f(Vector3i::new(-5, 8, -5)) > 0.0);
            ops.do_sphere(Vector3f::new(-5.0, 8.0, -5.0), 3.0).unwrap();
            assert!(ops.get_voxel_f(Vector3i::new(-5, 8, -5)) < 0.0);
        }
        let block_pos = Vector3i::new(-1, 0, -1);
        assert!(core
            .data()
            .block_snapshot(block_pos, 0)
            .is_some_and(|block| block.is_modified()));
        assert!(resident_voxel_f(&core, block_pos, Vector3i::new(11, 8, 11), sdf).unwrap() < 0.0);
    }

    #[test]
    fn blocky_writes_round_trip_through_the_tool() {
        let channel = ChannelId::Type.index();
        let mut core = fixed_lod_core();
        load_around_origin(&mut core);
        let state = VoxelToolState::default().with_value(7);
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            ops.set_voxel(Vector3i::new(3, 8, 3), 7).unwrap();
            assert_eq!(ops.get_voxel(Vector3i::new(3, 8, 3)), 7);
            ops.do_box(Vector3i::new(1, 1, 1), Vector3i::new(3, 3, 3))
                .unwrap();
            assert_eq!(ops.get_voxel(Vector3i::new(2, 2, 2)), 7);
            assert_eq!(
                ops.set_voxel(Vector3i::new(5000, 8, 3), 7),
                Err(ToolInputError::AreaNotEditable)
            );
        }
        assert_eq!(
            core.data()
                .block_snapshot(Vector3i::zero(), 0)
                .and_then(|block| block.into_voxels())
                .map(|voxels| {
                    (
                        voxels.get_voxel(3, 8, 3, channel),
                        voxels.get_voxel(2, 2, 2, channel),
                    )
                }),
            Some((7, 7))
        );
    }

    #[test]
    fn copy_reads_resident_blocks_and_defaults_missing_ones() {
        let sdf = ChannelId::Sdf.index();
        let mut core = fixed_lod_core();
        load_around_origin(&mut core);
        let state = sdf_state(true);
        let depth = core.data().settings_snapshot().format.depths[sdf];
        let air = raw_voxel_to_real(get_default_raw_value(ChannelId::Sdf, depth), depth);

        let mut resident = VoxelBuffer::with_size(Vector3i::splat(16));
        let mut missing = VoxelBuffer::with_size(Vector3i::splat(16));
        let block3_loaded;
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            ops.copy(Vector3i::new(0, 8, 0), &mut resident, 1 << sdf, false);
            ops.copy(Vector3i::new(4000, 8, 0), &mut missing, 1 << sdf, false);
            block3_loaded = ops.is_area_editable(&Box3i::from_min_max(
                Vector3i::new(48, 0, 0),
                Vector3i::new(64, 16, 16),
            ));
        }
        assert_eq!(resident.channel_depth(sdf), depth);
        assert!(resident.get_voxel_f(0, 0, 0, sdf) > 0.0);
        assert!(resident.get_voxel_f(0, 0, 0, sdf) < SDF_FAR_OUTSIDE);
        for y in 0..16 {
            for z in 0..16 {
                for x in 0..16 {
                    assert!(
                        (missing.get_voxel_f(x, y, z, sdf) - air).abs() < 0.5,
                        "missing blocks must read as air"
                    );
                }
            }
        }

        // An area straddling the boundary at x = 48 takes the real data on the
        // resident side and the default on the other.
        let mut straddling = VoxelBuffer::with_size(Vector3i::splat(16));
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            VoxelToolOps::new(&state, &mut access).copy(
                Vector3i::new(40, 8, 0),
                &mut straddling,
                1 << sdf,
                false,
            );
        }
        assert_eq!(
            straddling.get_voxel(7, 0, 0, sdf),
            resident.get_voxel(7, 0, 0, sdf)
        );
        let far_side = straddling.get_voxel_f(8, 0, 0, sdf);
        if block3_loaded {
            assert!(far_side < SDF_FAR_OUTSIDE);
        } else {
            assert!(
                (far_side - air).abs() < 0.5,
                "far side {far_side} vs air {air}"
            );
        }
    }

    #[test]
    fn paste_writes_each_voxel_as_a_modifying_edit() {
        let channel = ChannelId::Type.index();
        let mut core = fixed_lod_core();
        load_around_origin(&mut core);
        let state = VoxelToolState::default();
        let mut src = VoxelBuffer::with_size(Vector3i::splat(4));
        src.fill_area(5, Vector3i::zero(), Vector3i::splat(4), channel);
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            VoxelToolOps::new(&state, &mut access).paste(
                Vector3i::new(1, 8, 1),
                &src,
                1 << channel,
            );
        }
        let block = core
            .data()
            .block_snapshot(Vector3i::zero(), 0)
            .expect("edited block is resident");
        assert!(block.is_modified());
        let voxels = block.into_voxels().unwrap();
        assert_eq!(voxels.get_voxel(1, 8, 1, channel), 5);
        assert_eq!(voxels.get_voxel(4, 11, 4, channel), 5);
        assert_eq!(voxels.get_voxel(5, 8, 1, channel), 0);
    }

    /// A terrain of two levels holding one level-0 block, with its parent
    /// present or not. No block is paged in: no update runs.
    fn two_level_core(parent_loaded: bool, streaming: bool) -> VoxelTerrainCore {
        let (mut data, generator) = make_data();
        data.set_lod_count(2).expect("two levels");
        if !streaming {
            data.set_streaming_enabled(false);
            data.set_full_load_completed(true);
        }
        let block_size = i32::try_from(data.block_size()).unwrap();
        let format = data.format();
        let block = |lod: u8| {
            let mut voxels = VoxelBuffer::with_size(Vector3i::splat(block_size));
            format.configure_buffer(&mut voxels);
            generator.generate_block(crate::generators::base::VoxelQueryData {
                buffer: &mut voxels,
                origin_in_voxels: Vector3i::zero(),
                lod: u32::from(lod),
            });
            crate::storage::voxel_data_block::VoxelDataBlock::with_voxels(voxels, lod)
        };
        assert!(data.try_set_block(Vector3i::zero(), block(0)));
        if parent_loaded {
            assert!(data.try_set_block(Vector3i::zero(), block(1)));
        }
        variable_lod_core_from(data, generator, 2)
    }

    #[test]
    fn streaming_edit_waits_for_the_parent_levels() {
        let sdf = ChannelId::Sdf.index();
        // Inside the block: a brush's bounds are padded, so a brush at the
        // edge would reach other blocks.
        let area = Box3i::new(Vector3i::splat(5), Vector3i::splat(6));
        let center = Vector3i::splat(8);
        let brush = (Vector3f::splat(8.5), 2.0);

        // The block is there, so it reads; the level above is not, so the
        // publication could not downscale the edit into it.
        let mut core = two_level_core(false, true);
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            assert!(access.get_voxel(center, sdf).is_some());
            assert!(!access.is_area_editable(&area));
        }
        let state = sdf_state(false);
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            assert_eq!(
                VoxelToolOps::new(&state, &mut access).do_sphere(brush.0, brush.1),
                Err(ToolInputError::AreaNotEditable)
            );
        }

        // Parent arrived: the edit goes through, and reaches it.
        let mut core = two_level_core(true, true);
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            assert!(access.is_area_editable(&area));
            let mut ops = VoxelToolOps::new(&state, &mut access);
            ops.do_sphere(brush.0, brush.1).unwrap();
            assert!(ops.get_voxel_f(center) < 0.0);
        }
        for lod_index in 0..2 {
            let block = core
                .data()
                .block_snapshot(Vector3i::zero(), lod_index)
                .expect("the edited block and its parent");
            assert!(block.is_modified());
            // Voxel coordinates shrink by two at each level above.
            let local = center >> u32::try_from(lod_index).unwrap();
            assert!(
                block
                    .into_voxels()
                    .unwrap()
                    .get_voxel_f(local.x, local.y, local.z, sdf)
                    < 0.0,
                "level {lod_index} holds the edit"
            );
        }

        // A terrain that makes blocks up needs no parent to be there.
        let mut core = two_level_core(false, false);
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            assert!(access.is_area_editable(&area));
            VoxelToolOps::new(&state, &mut access)
                .do_sphere(brush.0, brush.1)
                .unwrap();
        }
        assert!(core
            .data()
            .block_snapshot(Vector3i::zero(), 1)
            .is_some_and(|block| block.is_modified()));
    }

    #[test]
    fn variable_lod_sphere_edit_cascades_to_the_parent_lod() {
        let sdf = ChannelId::Sdf.index();
        let mut core = variable_lod_core(2);
        load_around_origin(&mut core);
        let state = sdf_state(false);
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            ops.do_sphere(Vector3f::new(2.0, 8.0, 2.0), 3.0).unwrap();
            assert!(ops.get_voxel_f(Vector3i::new(2, 8, 2)) < 0.0);
        }
        let lod0 = core
            .data()
            .block_snapshot(Vector3i::zero(), 0)
            .expect("edited LOD0 block");
        assert!(lod0.is_modified());
        assert!(lod0.into_voxels().unwrap().get_voxel_f(2, 8, 2, sdf) < 0.0);
        assert!(
            core.data()
                .block_snapshot(Vector3i::zero(), 1)
                .is_some_and(|block| block.is_modified()),
            "the edit must cascade to the parent LOD"
        );
        assert!(settle_meshing(&mut core, 60) > 0);
    }

    #[test]
    fn missing_voxels_read_as_far_outside() {
        let sdf = ChannelId::Sdf.index();
        let mut core = fixed_lod_core();
        load_around_origin(&mut core);
        let mut access = VoxelTerrainToolAccess::new(&mut core);
        // Loaded air has a finite positive SDF; unloaded space is far outside.
        assert!(access.get_voxel_f(Vector3i::new(0, 8, 0), sdf) > 0.0);
        assert!(access.get_voxel_f(Vector3i::new(0, 8, 0), sdf) < SDF_FAR_OUTSIDE);
        assert_eq!(
            access.get_voxel_f(Vector3i::new(4096, 8, 0), sdf),
            SDF_FAR_OUTSIDE
        );
        assert_eq!(access.get_voxel(Vector3i::new(4096, 8, 0), sdf), None);
    }

    #[test]
    fn random_tick_only_visits_tickable_models_matching_tags() {
        let channel = ChannelId::Type.index();
        let mut core = fixed_lod_core();
        load_around_origin(&mut core);
        let library = crate::meshers::blocky::BakedLibrary {
            models: vec![
                crate::meshers::blocky::BakedModel::default(),
                crate::meshers::blocky::BakedModel {
                    empty: false,
                    is_random_tickable: true,
                    tags_mask: 0b0011,
                    ..Default::default()
                },
                crate::meshers::blocky::BakedModel {
                    empty: false,
                    is_random_tickable: false,
                    tags_mask: 0xffff,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let area = Box3i::from_min_max(Vector3i::new(-4, 4, -4), Vector3i::new(4, 12, 4));
        let mut random = ToolRandom::new(42);
        let block_size = i32::try_from(core.data().block_size()).unwrap();
        let mut access = VoxelTerrainToolAccess::new(&mut core);
        // A checkerboard of models 1 and 2 fills the area.
        for position in area.iter_cells() {
            let model = if (position.x + position.y + position.z) % 2 == 0 {
                1
            } else {
                2
            };
            assert!(access.set_voxel(position, channel, model));
        }

        let mut visited = Vec::new();
        run_blocky_random_tick(
            &mut access,
            area,
            block_size,
            &library,
            &mut random,
            4000,
            16,
            u32::MAX,
            |position, value| {
                visited.push((position, value));
                true
            },
        )
        .unwrap();
        assert!(!visited.is_empty());
        assert!(
            visited.iter().all(|(_, value)| *value == 1),
            "only model 1 is tickable"
        );
        assert!(visited
            .iter()
            .all(|(position, _)| area.contains_point(*position)));

        // A tag the tickable model lacks visits nothing.
        let mut count = 0;
        run_blocky_random_tick(
            &mut access,
            area,
            block_size,
            &library,
            &mut random,
            4000,
            16,
            0b0100,
            |_, _| {
                count += 1;
                true
            },
        )
        .unwrap();
        assert_eq!(count, 0);

        // Returning false stops the tick.
        let mut count = 0;
        run_blocky_random_tick(
            &mut access,
            area,
            block_size,
            &library,
            &mut random,
            4000,
            1,
            u32::MAX,
            |_, _| {
                count += 1;
                false
            },
        )
        .unwrap();
        assert_eq!(count, 1);

        assert_eq!(
            run_blocky_random_tick(
                &mut access,
                area,
                block_size,
                &library,
                &mut random,
                10,
                0,
                u32::MAX,
                |_, _| true
            )
            .unwrap_err(),
            ToolInputError::InvalidTickBatchCount
        );
    }

    #[test]
    fn tool_random_is_deterministic_per_seed_and_varies_across_seeds() {
        let mut a = ToolRandom::new(7);
        let mut b = ToolRandom::new(7);
        let mut c = ToolRandom::new(8);
        let draw =
            |random: &mut ToolRandom| -> Vec<u32> { (0..16).map(|_| random.next_u32()).collect() };
        let (first_a, first_b, first_c) = (draw(&mut a), draw(&mut b), draw(&mut c));
        assert_eq!(first_a, first_b);
        assert_ne!(first_a, first_c);
        assert!(first_a.windows(2).any(|pair| pair[0] != pair[1]));
    }

    #[test]
    fn remove_mode_carves_through_the_tool() {
        let mut core = fixed_lod_core();
        load_around_origin(&mut core);
        let state = sdf_state(false).with_mode(ToolMode::Remove);
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            // Below its ground plane the `Flat` generator is solid.
            assert!(ops.get_voxel_f(Vector3i::new(0, -8, 0)) < 0.0);
            ops.do_sphere(Vector3f::new(0.0, -8.0, 0.0), 3.0).unwrap();
            assert!(ops.get_voxel_f(Vector3i::new(0, -8, 0)) > 0.0);
        }
    }

    /// `do_sphere_async` returns before the whole sphere is edited, and
    /// finishes over the next updates with the result of `do_sphere`.
    #[test]
    fn sphere_async_spreads_over_updates_and_matches_the_immediate_sphere() {
        let sdf = ChannelId::Sdf.index();
        let center = Vector3f::new(0.0, 8.0, 0.0);
        let state = sdf_state(false);
        let mut immediate = fixed_lod_core();
        load_around_origin(&mut immediate);
        let mut deferred = fixed_lod_core();
        load_around_origin(&mut deferred);

        {
            let mut access = VoxelTerrainToolAccess::new(&mut immediate);
            VoxelToolOps::new(&state, &mut access)
                .do_sphere(center, 12.0)
                .unwrap();
        }
        assert!(immediate
            .data()
            .block_snapshot(Vector3i::zero(), 0)
            .is_some_and(|block| block.is_modified()));
        assert_eq!(immediate.pending_deferred_edit_count(), 0);

        {
            let mut access = VoxelTerrainToolAccess::new(&mut deferred);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            assert!(ops.is_area_editable(&crate::math::Box3i::from_min_max(
                Vector3i::splat(-6),
                Vector3i::splat(22)
            )));
            ops.do_sphere_async(center, 12.0).unwrap();
            assert!(access.take_edit_error().is_none());
        }
        assert_eq!(deferred.pending_deferred_edit_count(), 1);
        // The first row of blocks went through, not the one at the center:
        // rows are applied from the low corner.
        assert!(deferred
            .data()
            .block_snapshot(Vector3i::new(-1, -1, -1), 0)
            .is_some_and(|block| block.is_modified()));
        assert!(!deferred
            .data()
            .block_snapshot(Vector3i::zero(), 0)
            .is_some_and(|block| block.is_modified()));
        assert!(
            resident_voxel_f(&deferred, Vector3i::zero(), Vector3i::splat(8), sdf).unwrap() > 0.0
        );

        for _ in 0..8 {
            tick(&mut deferred);
        }
        assert_eq!(deferred.pending_deferred_edit_count(), 0);
        for local in [Vector3i::splat(8), Vector3i::splat(0), Vector3i::splat(15)] {
            for block in [
                Vector3i::new(-1, -1, -1),
                Vector3i::zero(),
                Vector3i::new(1, 1, 1),
            ] {
                assert_eq!(
                    resident_voxel_f(&deferred, block, local, sdf),
                    resident_voxel_f(&immediate, block, local, sdf),
                    "{block:?} {local:?}"
                );
            }
        }
        assert!(
            resident_voxel_f(&deferred, Vector3i::zero(), Vector3i::splat(8), sdf).unwrap() < 0.0
        );
    }

    /// A graph brush edits the terrain like the other brushes: the blocks
    /// it reaches are marked and the values change.
    #[test]
    fn graph_brush_adds_a_bump_to_the_terrain() {
        use crate::generators::graph::{CompiledGraph, Graph, NodeKind};
        let sdf = ChannelId::Sdf.index();
        let mut graph = Graph::new();
        let input_sdf = graph.push(NodeKind::InputSdf);
        let x = graph.push(NodeKind::InputX);
        let y = graph.push(NodeKind::InputY);
        let z = graph.push(NodeKind::InputZ);
        let radius = graph.push(NodeKind::Constant(1.0));
        let sphere = graph.push(NodeKind::SdfSphere {
            x: Some(crate::generators::graph::GraphPort::new(x)),
            y: Some(crate::generators::graph::GraphPort::new(y)),
            z: Some(crate::generators::graph::GraphPort::new(z)),
            radius: Some(crate::generators::graph::GraphPort::new(radius)),
        });
        let union = graph.push(NodeKind::Min {
            a: Some(crate::generators::graph::GraphPort::new(input_sdf)),
            b: Some(crate::generators::graph::GraphPort::new(sphere)),
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(crate::generators::graph::GraphPort::new(union)),
        });
        let graph = CompiledGraph::compile(&graph).unwrap();

        let mut core = fixed_lod_core();
        load_around_origin(&mut core);
        let state = sdf_state(false);
        let center = Vector3f::new(0.0, 8.0, 0.0);
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            assert!(ops.get_voxel_f(Vector3i::new(0, 8, 0)) > 0.0);
            ops.do_graph(
                &graph,
                crate::math::Transform3f {
                    basis: crate::math::Basis3f {
                        rows: [
                            Vector3f::new(4.0, 0.0, 0.0),
                            Vector3f::new(0.0, 4.0, 0.0),
                            Vector3f::new(0.0, 0.0, 4.0),
                        ],
                    },
                    origin: center,
                },
                Vector3f::splat(2.0),
            )
            .unwrap();
        }
        assert!(
            resident_voxel_f(&core, Vector3i::zero(), Vector3i::new(0, 8, 0), sdf).unwrap() < -3.0
        );
        assert!(core
            .data()
            .block_snapshot(Vector3i::zero(), 0)
            .unwrap()
            .is_modified());
    }
}
