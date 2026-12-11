//! `streams::stream_memory` — supported in-memory voxel stream backend.
//!
//! Ported from `streams/voxel_stream_memory.{h,cpp}`. This runtime backend
//! stores blocks in a map keyed on `(position, lod)` and round-trips them
//! through `save_block` / `load_block` without touching the filesystem. It is
//! suitable for transient terrain data that only needs to live for the current
//! process.
//!
//! ## What changed from C++
//!
//! The C++ `VoxelStreamMemory` inherits `VoxelStream` (a Godot `Resource`,
//! which drags in `ClassDB`, `GDCLASS`, `_bind_methods`, per-LoD maps, an
//! `artificial_save_latency_usec` knob and instance blocks). The Rust port keeps
//! the engine-agnostic data storage and implements the Phase 4
//! [`VoxelStream`](super::voxel_stream::VoxelStream) trait.
//!
//! The C++ storage is `FixedArray<Lod, MAX_LOD>` with one
//! `StdUnorderedMap<Vector3i, VoxelChunk>` per LoD, each `VoxelChunk` wrapping
//! a `VoxelBuffer`. We collapse that to a flat
//! [`HashMap`]`<(Vector3i, u8), Stored>` keyed on `(position, lod)`, which
//! is the same shape the sibling [`BlockCache`](crate::streams::BlockCache)
//! uses; the per-LoD split only existed to shard the `Mutex`.

use super::compressed_data::Compression;
use super::voxel_stream::{
    LoadResult, SaveMode, StreamResult, VoxelLoadQuery, VoxelSaveQuery, VoxelStream,
    VoxelStreamError,
};
use crate::constants::voxel_constants::MAX_LOD;
use crate::math::Vector3i;
use crate::storage::voxel_buffer::ALL_CHANNELS_MASK;
use crate::storage::VoxelBuffer;
use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    PoisonError, RwLock as StdRwLock, RwLockReadGuard as StdRwLockReadGuard,
    RwLockWriteGuard as StdRwLockWriteGuard,
};

/// Supported in-memory [`VoxelStream`] backend that stores block copies in a
/// `HashMap` without touching the filesystem.
///
/// The stream owns every stored [`VoxelBuffer`]. [`MemoryStream::save_block`]
/// copies the supplied buffer in (matching the C++ `copy_to`), and
/// [`MemoryStream::load_block`] hands back a fresh copy on a hit — the C++
/// memory stream likewise retains ownership and the caller's buffer is
/// populated by copy.
/// What the stream keeps for one block.
#[derive(Debug)]
enum Stored {
    /// The voxels themselves.
    Voxels(Box<VoxelBuffer>),
    /// Serialized and compressed voxels, as a file stream keeps them.
    Compressed(Vec<u8>),
}

#[derive(Debug, Default)]
pub struct MemoryStream {
    blocks: StdRwLock<HashMap<(Vector3i, u8), Stored>>,
    save_generator_output: AtomicBool,
    /// How the blocks saved from now on are kept: `None`, as voxels.
    compression: StdRwLock<Option<Compression>>,
}

impl MemoryStream {
    /// Empty stream. Matches a default-constructed `VoxelStreamMemory`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Make the terrain save into this stream the blocks a generator fills.
    pub fn set_save_generator_output(&self, enabled: bool) {
        self.save_generator_output.store(enabled, Ordering::Relaxed);
    }

    /// Number of blocks currently stored. The C++ class has no exact
    /// equivalent (it exposes `load_all_blocks` instead), but the count is the
    /// natural invariant for tests.
    pub fn len(&self) -> usize {
        self.read_blocks().len()
    }

    /// Whether the stream holds any blocks.
    pub fn is_empty(&self) -> bool {
        self.read_blocks().is_empty()
    }

    /// Whether the stream reports the given persistence mode. Always
    /// [`SaveMode::Memory`] for [`MemoryStream`]; provided so a generic test
    /// harness can branch on it the way it would on `VoxelStream::supports_*`.
    pub fn get_supported_save_mode(&self) -> SaveMode {
        SaveMode::Memory
    }

    /// Keep the blocks saved from now on compressed with `compression`.
    /// Blocks saved before keep what they have. Matches the inherited
    /// `compression_mode` of `VoxelStreamMemory`: compressing costs time here,
    /// and saves memory, which suits the tests and small worlds of this stream.
    pub fn set_compression(&self, compression: Option<Compression>) {
        *self.write_compression() = compression;
    }

    /// How many stored blocks are kept compressed.
    pub fn compressed_block_count(&self) -> usize {
        self.read_blocks()
            .values()
            .filter(|stored| matches!(stored, Stored::Compressed(_)))
            .count()
    }

    /// Store `voxels` at `(position, lod)`, overwriting any prior block at
    /// that key. Ported from `save_voxel_blocks` (single-block path).
    ///
    /// Without a compression, the block is copied in, as the C++ does through
    /// `voxel_buffer.copy_to(dst.voxels, true)`, so the caller keeps its own
    /// copy. With one, it is serialized and compressed, the way a file stream
    /// would keep it; a block that cannot be is kept as voxels, so it stays
    /// readable. Saving a block whose size is empty is silently ignored,
    /// matching the "you can't have meaningfully saved nothing" invariant the
    /// cache enforces too.
    pub fn save_block(&self, position: Vector3i, lod: u8, voxels: &VoxelBuffer) {
        if voxels.size().is_empty_size() {
            return;
        }
        let as_voxels = || {
            let mut entry = VoxelBuffer::new(voxels.allocator());
            voxels.copy_to(&mut entry);
            Stored::Voxels(Box::new(entry))
        };
        let compression = *self.read_compression();
        let stored = match compression {
            Some(compression @ (Compression::Lz4 | Compression::Lz4Be | Compression::Zstd)) => {
                let mut bytes = Vec::new();
                match super::block_serializer::serialize_and_compress(
                    voxels,
                    &mut bytes,
                    compression,
                ) {
                    Ok(_) => Stored::Compressed(bytes),
                    Err(_) => as_voxels(),
                }
            }
            _ => as_voxels(),
        };
        self.write_blocks().insert((position, lod), stored);
    }

    /// Load the block at `(position, lod)` into `out_voxels`. Ported from
    /// `load_voxel_blocks` (single-block path).
    ///
    /// Returns [`LoadResult::Found`] and copies the stored buffer into
    /// `out_voxels` (resized to match) on a hit; [`LoadResult::NotFound`] on a
    /// miss, leaving `out_voxels` untouched — exactly as the C++ code leaves
    /// `q.voxel_buffer` untouched when setting `RESULT_BLOCK_NOT_FOUND`.
    pub fn load_block(
        &self,
        position: Vector3i,
        lod: u8,
        out_voxels: &mut VoxelBuffer,
    ) -> LoadResult {
        self.try_load_block(position, lod, out_voxels)
            .unwrap_or(LoadResult::NotFound)
    }

    /// [`Self::load_block`], reporting a stored block that cannot be decoded.
    pub fn try_load_block(
        &self,
        position: Vector3i,
        lod: u8,
        out_voxels: &mut VoxelBuffer,
    ) -> StreamResult<LoadResult> {
        let blocks = self.read_blocks();
        match blocks.get(&(position, lod)) {
            Some(Stored::Voxels(stored)) => stored.copy_to(out_voxels),
            Some(Stored::Compressed(bytes)) => {
                if let Err(error) =
                    super::block_serializer::decompress_and_deserialize(bytes, out_voxels)
                {
                    return Err(VoxelStreamError::CorruptData(error.to_string()));
                }
            }
            None => return Ok(LoadResult::NotFound),
        }
        Ok(LoadResult::Found)
    }

    /// Remove a stored block. Useful when a test wants to model a block being
    /// deleted between a save and a subsequent load. No direct C++ counterpart
    /// (the memory stream never erases), but trivially faithful to the
    /// underlying map storage.
    pub fn remove(&self, position: Vector3i, lod: u8) -> bool {
        self.write_blocks().remove(&(position, lod)).is_some()
    }

    /// Drop every stored block.
    pub fn clear(&self) {
        self.write_blocks().clear();
    }

    fn read_blocks(&self) -> StdRwLockReadGuard<'_, HashMap<(Vector3i, u8), Stored>> {
        self.blocks.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write_blocks(&self) -> StdRwLockWriteGuard<'_, HashMap<(Vector3i, u8), Stored>> {
        self.blocks.write().unwrap_or_else(PoisonError::into_inner)
    }

    fn read_compression(&self) -> StdRwLockReadGuard<'_, Option<Compression>> {
        self.compression
            .read()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn write_compression(&self) -> StdRwLockWriteGuard<'_, Option<Compression>> {
        self.compression
            .write()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

impl VoxelStream for MemoryStream {
    fn load_voxel_block(&self, query: VoxelLoadQuery<'_>) -> StreamResult<LoadResult> {
        self.try_load_block(
            query.position_in_blocks,
            query.lod_index,
            query.voxel_buffer,
        )
    }

    fn save_voxel_block(&self, query: VoxelSaveQuery<'_>) -> StreamResult<()> {
        self.save_block(
            query.position_in_blocks,
            query.lod_index,
            query.voxel_buffer,
        );
        Ok(())
    }

    fn get_used_channels_mask(&self) -> u8 {
        ALL_CHANNELS_MASK
    }

    fn get_lod_count(&self) -> u8 {
        MAX_LOD as u8
    }

    fn get_supported_save_mode(&self) -> SaveMode {
        SaveMode::Memory
    }

    fn get_save_generator_output(&self) -> bool {
        self.save_generator_output.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vector3i;
    use crate::storage::{Allocator, ChannelDepth, ChannelId, VoxelBuffer};
    use crate::streams::{VoxelLoadQuery, VoxelSaveQuery, VoxelStream};

    /// Build a small non-uniform block: a 2³ buffer with `value` written to one
    /// voxel in the Type channel, so a copy is observably different from a
    /// freshly-created uniform-default buffer.
    fn sample_block(value: u64) -> VoxelBuffer {
        let mut b = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        b.set_voxel(value, 1, 0, 1, ChannelId::Type.index());
        b
    }

    /// Read the Type-channel voxel back, exercising the (de)compress path so
    /// stored copies stay byte-identical with the original.
    fn type_voxel(buf: &VoxelBuffer, x: i32, y: i32, z: i32) -> u64 {
        buf.get_voxel(x, y, z, ChannelId::Type.index())
    }

    #[test]
    fn supported_save_mode_is_memory() {
        let stream = MemoryStream::new();
        assert_eq!(stream.get_supported_save_mode(), SaveMode::Memory);
    }

    #[test]
    fn save_then_load_round_trips_block_data() {
        let stream = MemoryStream::new();
        let pos = Vector3i::new(5, -3, 1);
        let stored = sample_block(123);

        stream.save_block(pos, 0, &stored);
        assert_eq!(stream.len(), 1);

        let mut loaded = VoxelBuffer::new(Allocator::Default);
        assert_eq!(stream.load_block(pos, 0, &mut loaded), LoadResult::Found);
        assert_eq!(loaded.size(), Vector3i::new(2, 2, 2));
        assert_eq!(type_voxel(&loaded, 1, 0, 1), 123);
        // Untouched voxels keep the (now-materialized) default of 0.
        assert_eq!(type_voxel(&loaded, 0, 0, 0), 0);
    }

    #[test]
    fn save_then_load_preserves_block_and_voxel_metadata() {
        let stream = MemoryStream::new();
        let pos = Vector3i::new(1, 2, 3);
        let mut stored = sample_block(9);
        stored.set_block_metadata(crate::storage::MetadataValue::Text("meta".into()));
        stored.set_voxel_metadata(
            Vector3i::new(1, 0, 1),
            crate::storage::MetadataValue::Int(4),
        );

        stream.save_block(pos, 0, &stored);

        let mut loaded = VoxelBuffer::new(Allocator::Default);
        assert_eq!(stream.load_block(pos, 0, &mut loaded), LoadResult::Found);
        assert_eq!(
            *loaded.block_metadata(),
            crate::storage::MetadataValue::Text("meta".into())
        );
        assert_eq!(
            loaded.voxel_metadata(Vector3i::new(1, 0, 1)),
            Some(&crate::storage::MetadataValue::Int(4))
        );
    }

    #[test]
    fn compressed_blocks_round_trip_and_count_as_compressed() {
        let stream = MemoryStream::new();
        let pos = Vector3i::new(5, -3, 1);
        let stored = sample_block(77);
        stream.save_block(pos, 0, &stored);
        assert_eq!(stream.compressed_block_count(), 0);

        stream.set_compression(Some(Compression::Lz4));
        let mut stored = sample_block(123);
        stored.set_block_metadata(crate::storage::MetadataValue::Text("meta".into()));
        stream.save_block(pos, 0, &stored);
        assert_eq!(stream.len(), 1);
        assert_eq!(stream.compressed_block_count(), 1);

        let mut loaded = VoxelBuffer::new(Allocator::Default);
        assert_eq!(stream.load_block(pos, 0, &mut loaded), LoadResult::Found);
        assert_eq!(loaded.size(), Vector3i::new(2, 2, 2));
        assert_eq!(type_voxel(&loaded, 1, 0, 1), 123);
        assert_eq!(
            *loaded.block_metadata(),
            crate::storage::MetadataValue::Text("meta".into())
        );

        // Back to voxels for the blocks saved from now on.
        stream.set_compression(None);
        stream.save_block(pos, 1, &sample_block(5));
        assert_eq!(stream.len(), 2);
        assert_eq!(stream.compressed_block_count(), 1);
    }

    #[test]
    fn try_load_block_answers_through_the_stream_result() {
        let stream = MemoryStream::new();
        stream.set_compression(Some(Compression::Lz4));
        stream.save_block(Vector3i::zero(), 0, &sample_block(3));
        assert!(matches!(
            stream.try_load_block(
                Vector3i::zero(),
                0,
                &mut VoxelBuffer::new(Allocator::Default)
            ),
            Ok(LoadResult::Found)
        ));
        assert_eq!(
            stream.try_load_block(
                Vector3i::zero(),
                1,
                &mut VoxelBuffer::new(Allocator::Default)
            ),
            Ok(LoadResult::NotFound)
        );
    }

    #[test]
    fn load_returns_not_found_on_miss_and_leaves_buffer_untouched() {
        let stream = MemoryStream::new();
        let mut out = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        out.set_voxel(7, 0, 0, 0, ChannelId::Type.index());

        assert_eq!(
            stream.load_block(Vector3i::new(0, 0, 0), 0, &mut out),
            LoadResult::NotFound
        );
        // Miss must not touch the caller's buffer.
        assert_eq!(type_voxel(&out, 0, 0, 0), 7);
    }

    #[test]
    fn save_overwrites_existing_block_at_same_key() {
        let stream = MemoryStream::new();
        let pos = Vector3i::new(2, 2, 2);

        stream.save_block(pos, 0, &sample_block(1));
        stream.save_block(pos, 0, &sample_block(2));
        assert_eq!(stream.len(), 1, "overwrite must not grow the entry count");

        let mut loaded = VoxelBuffer::new(Allocator::Default);
        assert_eq!(stream.load_block(pos, 0, &mut loaded), LoadResult::Found);
        assert_eq!(type_voxel(&loaded, 1, 0, 1), 2);
    }

    #[test]
    fn save_ignores_empty_size_buffer() {
        let stream = MemoryStream::new();
        let empty = VoxelBuffer::new(Allocator::Default); // size (0,0,0)
        stream.save_block(Vector3i::new(0, 0, 0), 0, &empty);
        assert!(stream.is_empty(), "empty-size buffer must not be stored");
    }

    #[test]
    fn keys_distinct_on_position_and_lod() {
        let stream = MemoryStream::new();
        let pos = Vector3i::new(1, 1, 1);

        stream.save_block(pos, 0, &sample_block(10));
        stream.save_block(pos, 2, &sample_block(20));
        assert_eq!(stream.len(), 2);

        let mut a = VoxelBuffer::new(Allocator::Default);
        let mut b = VoxelBuffer::new(Allocator::Default);
        assert_eq!(stream.load_block(pos, 0, &mut a), LoadResult::Found);
        assert_eq!(stream.load_block(pos, 2, &mut b), LoadResult::Found);
        assert_eq!(type_voxel(&a, 1, 0, 1), 10);
        assert_eq!(type_voxel(&b, 1, 0, 1), 20);
    }

    #[test]
    fn round_trips_custom_channel_depths() {
        let stream = MemoryStream::new();
        let pos = Vector3i::new(-4, 5, 6);
        let mut stored = sample_block(0x1234_5678);
        stored.set_channel_depth(ChannelId::Type.index(), ChannelDepth::Bit32);
        stored.set_voxel(0x1234_5678, 1, 0, 1, ChannelId::Type.index());

        stream.save_block(pos, 0, &stored);

        let mut loaded = VoxelBuffer::new(Allocator::Default);
        assert_eq!(stream.load_block(pos, 0, &mut loaded), LoadResult::Found);
        assert_eq!(
            loaded.channel_depth(ChannelId::Type.index()),
            ChannelDepth::Bit32
        );
        assert_eq!(type_voxel(&loaded, 1, 0, 1), 0x1234_5678);
    }

    #[test]
    fn implements_voxel_stream_contract() {
        let stream = MemoryStream::new();
        let pos = Vector3i::new(8, 0, -2);
        let stored = sample_block(77);
        stream
            .save_voxel_block(VoxelSaveQuery::new(&stored, pos, 0))
            .unwrap();

        let mut loaded = VoxelBuffer::new(Allocator::Default);
        let result = stream
            .load_voxel_block(VoxelLoadQuery::new(&mut loaded, pos, 0))
            .unwrap();

        assert_eq!(result, LoadResult::Found);
        assert_eq!(type_voxel(&loaded, 1, 0, 1), 77);
        assert_eq!(stream.get_supported_save_mode(), SaveMode::Memory);
        assert_eq!(stream.get_used_channels_mask(), ALL_CHANNELS_MASK);
        assert_eq!(stream.get_lod_count(), MAX_LOD as u8);
    }
}
