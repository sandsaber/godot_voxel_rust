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
use crate::storage::{ChannelDepth, ChannelId, VoxelBuffer, VoxelFormat};
use crate::terrain::{VoxelTerrainCore, VoxelTerrainDataView};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// LOD index terrain tools read and write. Matches upstream tools, which edit
/// the finest LOD and let the storage cascade the edit upwards.
const EDIT_LOD: usize = 0;

/// [`VoxelToolAccess`] over a terrain's paged storage.
pub struct VoxelTerrainToolAccess<'a> {
    core: &'a mut VoxelTerrainCore,
    view: VoxelTerrainDataView,
    format: VoxelFormat,
    bounds: Box3i,
    streaming_enabled: bool,
    full_load_completed: bool,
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
        }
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

    /// A block can take an edit when it holds voxels, or when the storage is
    /// allowed to materialize it on demand. The second rule mirrors
    /// `prepare_voxel_edit`, which refuses to materialize while streaming is
    /// enabled or a full load is still in progress.
    fn block_is_editable(&self, block_pos: Vector3i, materializable: bool) -> bool {
        self.view.block_has_voxels(block_pos, EDIT_LOD) || materializable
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
        self.with_resident_block(block_pos, |voxels| {
            voxels.get_voxel(local.x, local.y, local.z, channel)
        })
    }

    fn set_voxel(&mut self, pos: Vector3i, channel: usize, value: u64) -> bool {
        matches!(self.core.try_edit_voxel(value, pos, channel), Ok(Some(_)))
    }

    fn is_area_editable(&self, area: &Box3i) -> bool {
        if !self.bounds.encloses(*area) {
            return false;
        }
        let materializable = !self.streaming_enabled && self.full_load_completed;
        let block_size = i32::try_from(self.view.block_size()).unwrap_or(i32::MAX);
        let block_box = area.downscaled(block_size);
        block_box.all_cells_match(|block_pos| self.block_is_editable(block_pos, materializable))
    }

    /// Missing voxels read as far outside, like upstream `VoxelData::get_voxel_f`.
    fn get_voxel_f(&mut self, pos: Vector3i, channel: usize) -> f32 {
        match self.get_voxel(pos, channel) {
            Some(raw) => raw_voxel_to_real(raw, self.format.depths[channel]),
            None => SDF_FAR_OUTSIDE,
        }
    }

    fn post_edit(&mut self, _area: &Box3i) {
        // Each written voxel already published its own remesh invalidation.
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
            let copied = self.with_resident_block(block_pos, |voxels| {
                for channel in 0..MAX_CHANNELS {
                    if channels_mask & (1 << channel) == 0 {
                        continue;
                    }
                    dst.set_channel_depth(channel, voxels.channel_depth(channel));
                    dst.copy_channel_from_area(
                        voxels,
                        src_min,
                        voxels.size(),
                        Vector3i::zero(),
                        channel,
                    );
                }
            });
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
    use crate::storage::voxel_buffer::{raw_voxel_to_real, SDF_FAR_OUTSIDE};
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
            ops.copy(Vector3i::new(0, 8, 0), &mut resident, 1 << sdf);
            ops.copy(Vector3i::new(4000, 8, 0), &mut missing, 1 << sdf);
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
}
