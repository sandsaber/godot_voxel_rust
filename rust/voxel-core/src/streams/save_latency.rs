//! A stream whose saves take as long as asked.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Duration;

use super::{LoadResult, SaveMode, StreamResult, VoxelLoadQuery, VoxelSaveQuery, VoxelStream};
use crate::math::Box3i;

/// A stream around another, whose every save takes `latency_usec`
/// microseconds: the artificial save latency of `VoxelStreamMemory`, which
/// fakes a slow drive. Loads and everything else go straight through.
pub struct SaveLatencyStream<S: VoxelStream> {
    stream: Arc<S>,
    latency_usec: AtomicU32,
}

impl<S: VoxelStream> SaveLatencyStream<S> {
    pub fn new(stream: Arc<S>) -> Self {
        Self {
            stream,
            latency_usec: AtomicU32::new(0),
        }
    }

    /// How long every save takes.
    pub fn latency_usec(&self) -> u32 {
        self.latency_usec.load(Ordering::Relaxed)
    }

    /// Make every save take `usec` microseconds.
    pub fn set_latency_usec(&self, usec: u32) {
        self.latency_usec.store(usec, Ordering::Relaxed);
    }
}

impl<S: VoxelStream> VoxelStream for SaveLatencyStream<S> {
    fn load_voxel_block(&self, query: VoxelLoadQuery<'_>) -> StreamResult<LoadResult> {
        self.stream.load_voxel_block(query)
    }

    fn save_voxel_block(&self, query: VoxelSaveQuery<'_>) -> StreamResult<()> {
        let latency_usec = self.latency_usec();
        if latency_usec > 0 {
            std::thread::sleep(Duration::from_micros(u64::from(latency_usec)));
        }
        self.stream.save_voxel_block(query)
    }

    fn load_voxel_blocks(
        &self,
        queries: &mut [VoxelLoadQuery<'_>],
    ) -> Vec<StreamResult<LoadResult>> {
        self.stream.load_voxel_blocks(queries)
    }

    fn save_voxel_blocks(&self, queries: &[VoxelSaveQuery<'_>]) -> Vec<StreamResult<()>> {
        self.stream.save_voxel_blocks(queries)
    }

    fn get_used_channels_mask(&self) -> u8 {
        self.stream.get_used_channels_mask()
    }

    fn get_block_size_po2(&self) -> u8 {
        self.stream.get_block_size_po2()
    }

    fn get_lod_count(&self) -> u8 {
        self.stream.get_lod_count()
    }

    fn get_supported_save_mode(&self) -> SaveMode {
        self.stream.get_supported_save_mode()
    }

    fn get_supported_block_range(&self) -> Box3i {
        self.stream.get_supported_block_range()
    }

    fn flush(&self) -> StreamResult<()> {
        self.stream.flush()
    }

    fn get_save_generator_output(&self) -> bool {
        self.stream.get_save_generator_output()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vector3i;
    use crate::storage::VoxelBuffer;
    use std::time::Instant;

    #[test]
    fn saves_take_the_latency_and_still_save() {
        let memory = Arc::new(crate::streams::MemoryStream::new());
        let slow = SaveLatencyStream::new(memory.clone());
        slow.set_latency_usec(20_000);
        let buffer = VoxelBuffer::with_size(Vector3i::splat(16));
        let start = Instant::now();
        slow.save_voxel_block(VoxelSaveQuery::new(&buffer, Vector3i::new(3, -1, 2), 0))
            .unwrap();
        assert!(start.elapsed() >= Duration::from_micros(20_000));
        assert_eq!(memory.len(), 1, "the block is saved after the wait");
    }

    #[test]
    fn loads_and_metadata_go_straight_through() {
        let memory = Arc::new(crate::streams::MemoryStream::new());
        let slow = SaveLatencyStream::new(memory.clone());
        slow.set_latency_usec(50_000);
        let start = Instant::now();
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(16));
        let loaded = slow.load_voxel_block(VoxelLoadQuery::new(&mut buffer, Vector3i::zero(), 0));
        assert!(start.elapsed() < Duration::from_millis(50));
        assert_eq!(loaded.unwrap(), LoadResult::NotFound);
        assert_eq!(slow.latency_usec(), 50_000);
        assert_eq!(slow.get_block_size_po2(), memory.get_block_size_po2());
        assert_eq!(
            slow.get_supported_save_mode(),
            memory.get_supported_save_mode()
        );
        slow.set_latency_usec(0);
        let start = Instant::now();
        slow.save_voxel_block(VoxelSaveQuery::new(&buffer, Vector3i::zero(), 0))
            .unwrap();
        assert!(start.elapsed() < Duration::from_millis(50));
        assert_eq!(memory.len(), 1);
    }
}
