use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use godot::classes::ProjectSettings;
use godot::prelude::*;
/// `VoxelStream.compression_mode` values.
const COMPRESSION_MODE_NONE: i32 = 0;
const COMPRESSION_MODE_LZ4BE: i32 = 1;
const COMPRESSION_MODE_LZ4: i32 = 2;

use voxel_core::streams::compressed_data::Compression;
use voxel_core::streams::{
    LoadResult, MemoryStream, RegionFilesLayout, RegionFilesLayoutError, RegionFilesStream,
    VoxelLoadQuery, VoxelSaveQuery, VoxelStream, DEFAULT_REGION_SIZE_PO2,
};

fn compression_from_mode(mode: i32) -> Compression {
    match mode {
        COMPRESSION_MODE_NONE => Compression::None,
        COMPRESSION_MODE_LZ4BE => Compression::Lz4Be,
        _ => Compression::Lz4,
    }
}

/// `VoxelStream` result codes.
const RESULT_ERROR: i32 = 0;
const RESULT_BLOCK_FOUND: i32 = 2;
const RESULT_BLOCK_NOT_FOUND: i32 = 1;

/// Load one block through `stream` into `out_buffer`, which must already have
/// the terrain's format. See `VoxelStream.load_voxel_block`.
fn load_voxel_block_from(
    stream: &dyn VoxelStream,
    mut out_buffer: Gd<crate::voxel_buffer::VoxelBufferGD>,
    block_position: Vector3i,
    lod_index: i32,
    caller: &str,
) -> i32 {
    let Ok(lod_index) = u8::try_from(lod_index) else {
        godot_error!("{caller}: lod_index must be in 0..=255");
        return RESULT_ERROR;
    };
    let position =
        voxel_core::math::Vector3i::new(block_position.x, block_position.y, block_position.z);
    let mut bound = out_buffer.bind_mut();
    match stream.load_voxel_block(VoxelLoadQuery::new(
        bound.core_buffer_mut(),
        position,
        lod_index,
    )) {
        Ok(LoadResult::Found) => RESULT_BLOCK_FOUND,
        Ok(LoadResult::NotFound) => RESULT_BLOCK_NOT_FOUND,
        Err(error) => {
            godot_error!("{caller}: {error}");
            RESULT_ERROR
        }
    }
}

/// Store a copy of `buffer` through `stream`. See `VoxelStream.save_voxel_block`.
fn save_voxel_block_to(
    stream: &dyn VoxelStream,
    buffer: Gd<crate::voxel_buffer::VoxelBufferGD>,
    block_position: Vector3i,
    lod_index: i32,
    caller: &str,
) {
    let Ok(lod_index) = u8::try_from(lod_index) else {
        godot_error!("{caller}: lod_index must be in 0..=255");
        return;
    };
    let position =
        voxel_core::math::Vector3i::new(block_position.x, block_position.y, block_position.z);
    let bound = buffer.bind();
    if let Err(error) = stream.save_voxel_block(VoxelSaveQuery::new(
        bound.core_buffer(),
        position,
        lod_index,
    )) {
        godot_error!("{caller}: {error}");
    }
}

/// Wait until everything saved so far reached `stream`'s storage.
fn flush_stream(stream: &dyn VoxelStream, caller: &str) {
    if let Err(error) = stream.flush() {
        godot_error!("{caller}: {error}");
    }
}

#[derive(Clone, Default)]
pub(crate) struct MemoryStreamHandle {
    stream: Arc<MemoryStream>,
}

impl MemoryStreamHandle {
    #[cfg(test)]
    pub(crate) fn typed_stream(&self) -> Arc<MemoryStream> {
        self.stream.clone()
    }

    pub(crate) fn core_stream(&self) -> Arc<dyn VoxelStream> {
        self.stream.clone()
    }

    fn block_count(&self) -> usize {
        self.stream.len()
    }

    fn clear(&self) {
        self.stream.clear();
    }
}

#[derive(GodotClass)]
#[class(base = Resource, tool)]
pub struct VoxelStreamMemory {
    base: Base<Resource>,
    handle: MemoryStreamHandle,
    /// Pinned `artificial_save_latency_usec` (backing field). Upstream default 0.
    artificial_save_latency_usec_value: i32,
    /// The pinned GDScript-facing `artificial_save_latency_usec` property.
    #[var(get = get_artificial_save_latency_usec, set = set_artificial_save_latency_usec)]
    artificial_save_latency_usec: PhantomVar<i32>,
    /// Inherited `compression_mode` (backing field): 0 None, 1 Lz4Be, 2 Lz4.
    compression_mode_value: i32,
    /// Inherited `save_generator_output` (backing field).
    save_generator_output_value: bool,
    /// The inherited GDScript-facing `compression_mode` property.
    #[var(get = get_compression_mode, set = set_compression_mode)]
    compression_mode: PhantomVar<i32>,
    /// The inherited GDScript-facing `save_generator_output` property.
    #[var(get = get_save_generator_output, set = set_save_generator_output)]
    save_generator_output: PhantomVar<bool>,
}

#[godot_api]
impl IResource for VoxelStreamMemory {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            handle: MemoryStreamHandle::default(),
            artificial_save_latency_usec_value: 0,
            artificial_save_latency_usec: PhantomVar::default(),
            compression_mode_value: COMPRESSION_MODE_LZ4,
            save_generator_output_value: false,
            compression_mode: PhantomVar::default(),
            save_generator_output: PhantomVar::default(),
        }
    }
}

#[godot_api]
impl VoxelStreamMemory {
    /// Compression algorithm used when saving blocks (0=None, 1=Lz4Be,
    /// 2=Lz4). Inherited from `VoxelStream`.
    #[func]
    fn get_compression_mode(&self) -> i32 {
        self.compression_mode_value
    }

    #[func]
    fn set_compression_mode(&mut self, mode: i32) {
        if !(0..=2).contains(&mode) {
            godot_error!(
                "VoxelStreamMemory.set_compression_mode: mode must be one of 0 (None), 1 (Lz4Be), 2 (Lz4)"
            );
            return;
        }
        self.compression_mode_value = mode;
    }

    /// Whether generator output is persisted on save, not only modified
    /// blocks. Inherited from `VoxelStream`.
    #[func]
    fn get_save_generator_output(&self) -> bool {
        self.save_generator_output_value
    }

    #[func]
    fn set_save_generator_output(&mut self, enabled: bool) {
        self.save_generator_output_value = enabled;
    }
    #[func]
    fn get_block_count(&self) -> i32 {
        i32::try_from(self.handle.block_count()).unwrap_or(i32::MAX)
    }

    #[func]
    fn clear(&self) {
        self.handle.clear();
    }

    pub(crate) fn core_stream(&self) -> Arc<dyn VoxelStream> {
        self.handle.core_stream()
    }

    /// Load the block at `block_position` and `lod_index` into `out_buffer`.
    /// Returns a `RESULT_*` code of `VoxelStream`.
    #[func]
    fn load_voxel_block(
        &self,
        out_buffer: Gd<crate::voxel_buffer::VoxelBufferGD>,
        block_position: Vector3i,
        lod_index: i32,
    ) -> i32 {
        let stream = self.handle.core_stream();
        load_voxel_block_from(
            stream.as_ref(),
            out_buffer,
            block_position,
            lod_index,
            "VoxelStreamMemory.load_voxel_block",
        )
    }

    /// Store a copy of `buffer` as the block at `block_position` and `lod_index`.
    #[func]
    fn save_voxel_block(
        &self,
        buffer: Gd<crate::voxel_buffer::VoxelBufferGD>,
        block_position: Vector3i,
        lod_index: i32,
    ) {
        let stream = self.handle.core_stream();
        save_voxel_block_to(
            stream.as_ref(),
            buffer,
            block_position,
            lod_index,
            "VoxelStreamMemory.save_voxel_block",
        );
    }

    /// Does nothing: this stream holds its blocks in memory.
    #[func]
    fn flush(&self) {
        let stream = self.handle.core_stream();
        flush_stream(stream.as_ref(), "VoxelStreamMemory.flush");
    }

    // -----------------------------------------------------------------
    // Pinned VoxelStreamMemory properties
    // (upstream 5828cbeb: VoxelStreamMemory.xml).
    // -----------------------------------------------------------------

    /// Fakes long saving by making the calling thread sleep for some amount of
    /// time, in microseconds (upstream default 0).
    #[func]
    fn get_artificial_save_latency_usec(&self) -> i32 {
        self.artificial_save_latency_usec_value
    }

    #[func]
    fn set_artificial_save_latency_usec(&mut self, latency_usec: i32) {
        self.artificial_save_latency_usec_value = latency_usec;
    }
}

/// Whether `resource` is one of the stream classes the terrain can page
/// through.
pub(crate) fn is_supported_stream(resource: &Gd<Resource>) -> bool {
    resource.clone().try_cast::<VoxelStreamMemory>().is_ok()
        || resource
            .clone()
            .try_cast::<VoxelStreamRegionFiles>()
            .is_ok()
}

/// The core stream behind `resource`, shared with its direct block loads and
/// saves. `None` when `resource` is of another class or its settings are
/// invalid; the latter is reported.
pub(crate) fn resolve_core_stream(resource: Gd<Resource>) -> Option<Arc<dyn VoxelStream>> {
    if let Ok(stream) = resource.clone().try_cast::<VoxelStreamMemory>() {
        return Some(stream.bind().core_stream());
    }
    if let Ok(stream) = resource.clone().try_cast::<VoxelStreamRegionFiles>() {
        let stream = stream.bind();
        let handle = stream.handle.clone();
        let settings = stream.settings();
        drop(stream);
        let stream = handle.stream(&settings);
        if stream.is_none() {
            report_invalid_settings("VoxelStreamRegionFiles", &settings);
        }
        return stream.map(|stream| stream as Arc<dyn VoxelStream>);
    }
    None
}

fn report_invalid_settings(caller: &str, settings: &RegionFilesSettings) {
    let reason = match &settings.layout {
        Ok(_) => String::from("the layout is not usable"),
        Err(error) => error.to_string(),
    };
    godot_error!(
        "{caller}: {reason} (directory=\"{}\", block_size_po2={}, region_size_po2={}, sector_size={}, compression_mode={})",
        settings.directory.display(),
        settings.block_size_po2,
        settings.region_size_po2,
        settings.sector_size,
        settings.compression_mode,
    );
}

/// Everything a region files stream is built from. Compared as a whole: any
/// change rebuilds the stream, which drops its cached region files.
#[derive(Clone, PartialEq)]
struct RegionFilesSettings {
    directory: PathBuf,
    block_size_po2: i32,
    region_size_po2: i32,
    sector_size: i32,
    compression_mode: i32,
    /// `Err` while a property holds a value a region file cannot store, or
    /// while `directory` is empty.
    layout: Result<RegionFilesLayout, RegionFilesLayoutError>,
}

/// Caches the stream of one `VoxelStreamRegionFiles`, so the terrain paging
/// through it and direct block loads and saves share their open region files.
#[derive(Clone, Default)]
pub(crate) struct RegionFilesHandle {
    cache: Arc<Mutex<RegionFilesCache>>,
}

/// The settings a stream was built for, and the stream once they are usable.
type RegionFilesCache = Option<(RegionFilesSettings, Option<Arc<RegionFilesStream>>)>;

impl RegionFilesHandle {
    /// The stream for `settings`, rebuilt when they change. `None` when the
    /// settings are invalid.
    fn stream(&self, settings: &RegionFilesSettings) -> Option<Arc<RegionFilesStream>> {
        let mut cache = self.cache.lock().unwrap_or_else(|error| error.into_inner());
        if cache.as_ref().is_none_or(|(cached, _)| cached != settings) {
            let stream = settings.layout.ok().map(|layout| {
                Arc::new(RegionFilesStream::with_layout(
                    settings.directory.clone(),
                    layout,
                ))
            });
            *cache = Some((settings.clone(), stream.clone()));
        }
        cache.as_ref().and_then(|(_, stream)| stream.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel_core::math::Vector3i;
    use voxel_core::storage::VoxelBuffer;

    #[test]
    fn memory_handle_exposes_one_shared_stream() {
        let handle = MemoryStreamHandle::default();
        let core = handle.typed_stream();
        core.save_block(
            Vector3i::new(2, -1, 4),
            0,
            &VoxelBuffer::with_size(Vector3i::splat(1)),
        );

        assert_eq!(handle.block_count(), 1);
        handle.clear();
        assert_eq!(core.len(), 0);
    }
}

// ---------------------------------------------------------------------------
// VoxelStreamRegionFiles — disk persistence via .vxr region files
// ---------------------------------------------------------------------------

/// A Godot `Resource` that saves/loads voxel data to region files on disk.
/// Set the `directory` property to a writable folder, then assign this stream
/// to a [`VoxelTerrain`](crate::terrain::VoxelTerrain) to enable persistence.
///
/// `block_size_po2`, `region_size_po2`, `sector_size` and `compression_mode`
/// decide where and how blocks are stored, like upstream
/// `VoxelStreamRegionFiles`. The default region edge is 32 blocks
/// (`region_size_po2 = 5`), the layout this port has always written: upstream
/// defaults to 16 and also keeps files under `regions/` with a `meta.vxrm`,
/// so worlds of the two are not interchangeable.
#[derive(GodotClass)]
#[class(base = Resource, tool)]
pub struct VoxelStreamRegionFiles {
    base: Base<Resource>,
    /// Directory where `.vxr` region files are stored.
    #[var]
    directory: GString,
    /// Stream over that directory, keeping opened region files cached.
    handle: RegionFilesHandle,
    /// Pinned `block_size_po2` (backing field). Upstream default 4.
    block_size_po2_value: i32,
    /// log2 of the region edge in blocks (backing field). Upstream default 4.
    region_size_po2_value: i32,
    /// Sector size in bytes of new region files (backing field). Upstream
    /// default 512.
    sector_size_value: i32,
    /// The pinned GDScript-facing `block_size_po2` property.
    #[var(get = get_block_size_po2, set = set_block_size_po2)]
    block_size_po2: PhantomVar<i32>,
    /// The pinned GDScript-facing `region_size_po2` property.
    #[var(get = get_region_size_po2, set = set_region_size_po2)]
    region_size_po2: PhantomVar<i32>,
    /// The pinned GDScript-facing `sector_size` property.
    #[var(get = get_sector_size, set = set_sector_size)]
    sector_size: PhantomVar<i32>,
    /// Inherited `compression_mode` (backing field): 0 None, 1 Lz4Be, 2 Lz4.
    compression_mode_value: i32,
    /// Inherited `save_generator_output` (backing field).
    save_generator_output_value: bool,
    /// The inherited GDScript-facing `compression_mode` property.
    #[var(get = get_compression_mode, set = set_compression_mode)]
    compression_mode: PhantomVar<i32>,
    /// The inherited GDScript-facing `save_generator_output` property.
    #[var(get = get_save_generator_output, set = set_save_generator_output)]
    save_generator_output: PhantomVar<bool>,
}

#[godot_api]
impl IResource for VoxelStreamRegionFiles {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            directory: "user://voxel_data".to_godot(),
            handle: RegionFilesHandle::default(),
            block_size_po2_value: 4,
            region_size_po2_value: i32::from(DEFAULT_REGION_SIZE_PO2),
            sector_size_value: 512,
            block_size_po2: PhantomVar::default(),
            region_size_po2: PhantomVar::default(),
            sector_size: PhantomVar::default(),
            compression_mode_value: COMPRESSION_MODE_LZ4,
            save_generator_output_value: false,
            compression_mode: PhantomVar::default(),
            save_generator_output: PhantomVar::default(),
        }
    }
}

#[godot_api]
impl VoxelStreamRegionFiles {
    /// Compression algorithm used when saving blocks (0=None, 1=Lz4Be,
    /// 2=Lz4). Inherited from `VoxelStream`.
    #[func]
    fn get_compression_mode(&self) -> i32 {
        self.compression_mode_value
    }

    #[func]
    fn set_compression_mode(&mut self, mode: i32) {
        if !(0..=2).contains(&mode) {
            godot_error!(
                "VoxelStreamRegionFiles.set_compression_mode: mode must be one of 0 (None), 1 (Lz4Be), 2 (Lz4)"
            );
            return;
        }
        self.compression_mode_value = mode;
    }

    /// Whether generator output is persisted on save, not only modified
    /// blocks. Inherited from `VoxelStream`.
    #[func]
    fn get_save_generator_output(&self) -> bool {
        self.save_generator_output_value
    }

    #[func]
    fn set_save_generator_output(&mut self, enabled: bool) {
        self.save_generator_output_value = enabled;
    }
    /// The properties as the core stream needs them.
    fn settings(&self) -> RegionFilesSettings {
        let directory = ProjectSettings::singleton().globalize_path(&self.directory);
        let directory = PathBuf::from(directory.to_string());
        let layout = if self.directory.to_string().trim().is_empty() {
            Err(RegionFilesLayoutError::EmptyDirectory)
        } else {
            RegionFilesLayout::new(
                u8::try_from(self.block_size_po2_value).unwrap_or(0),
                u8::try_from(self.region_size_po2_value).unwrap_or(0),
                u32::try_from(self.sector_size_value).unwrap_or(0),
                compression_from_mode(self.compression_mode_value),
            )
        };
        RegionFilesSettings {
            directory,
            block_size_po2: self.block_size_po2_value,
            region_size_po2: self.region_size_po2_value,
            sector_size: self.sector_size_value,
            compression_mode: self.compression_mode_value,
            layout,
        }
    }

    /// The shared stream over the configured directory, or `None` (reported)
    /// when the properties don't form a usable layout.
    fn stream(&self, caller: &str) -> Option<Arc<RegionFilesStream>> {
        let settings = self.settings();
        let stream = self.handle.stream(&settings);
        if stream.is_none() {
            report_invalid_settings(caller, &settings);
        }
        stream
    }

    /// Load the block at `block_position` and `lod_index` from the region
    /// files into `out_buffer`, which may be uncreated. Returns a `RESULT_*`
    /// code of `VoxelStream`.
    #[func]
    fn load_voxel_block(
        &self,
        out_buffer: Gd<crate::voxel_buffer::VoxelBufferGD>,
        block_position: Vector3i,
        lod_index: i32,
    ) -> i32 {
        let Some(stream) = self.stream("VoxelStreamRegionFiles.load_voxel_block") else {
            return RESULT_ERROR;
        };
        load_voxel_block_from(
            stream.as_ref(),
            out_buffer,
            block_position,
            lod_index,
            "VoxelStreamRegionFiles.load_voxel_block",
        )
    }

    /// Store a copy of `buffer` as the block at `block_position` and
    /// `lod_index` in the region files.
    #[func]
    fn save_voxel_block(
        &self,
        buffer: Gd<crate::voxel_buffer::VoxelBufferGD>,
        block_position: Vector3i,
        lod_index: i32,
    ) {
        let Some(stream) = self.stream("VoxelStreamRegionFiles.save_voxel_block") else {
            return;
        };
        save_voxel_block_to(
            stream.as_ref(),
            buffer,
            block_position,
            lod_index,
            "VoxelStreamRegionFiles.save_voxel_block",
        );
    }

    /// Wait until everything saved so far is written to the region files.
    #[func]
    fn flush(&self) {
        if let Some(stream) = self.stream("VoxelStreamRegionFiles.flush") {
            flush_stream(stream.as_ref(), "VoxelStreamRegionFiles.flush");
        }
    }

    // -----------------------------------------------------------------
    // Pinned VoxelStreamRegionFiles methods
    // (upstream 5828cbeb: VoxelStreamRegionFiles.xml).
    // -----------------------------------------------------------------

    /// Converts existing region files to a new settings profile
    /// (canonical `convert_files`). `new_settings` carries the target
    /// parameters. Faithful stub: the Rust binding does not yet rewrite on-disk
    /// region files, so the call is a bounded no-op.
    #[func]
    fn convert_files(&self, _new_settings: VarDictionary) {
        // TODO(port): implement region-file conversion when the disk format
        // is fully wired.
    }

    /// Edge of a region in blocks, as a `Vector3` (canonical `get_region_size`).
    #[func]
    fn get_region_size(&self) -> Vector3 {
        let blocks_per_axis = 2f32.powi(self.region_size_po2_value.clamp(0, 30));
        Vector3::new(blocks_per_axis, blocks_per_axis, blocks_per_axis)
    }

    // -----------------------------------------------------------------
    // Pinned VoxelStreamRegionFiles properties
    // (upstream 5828cbeb: VoxelStreamRegionFiles.xml).
    // -----------------------------------------------------------------

    /// log2 of the block edge in voxels (default 4 ⇒ 16³). Blocks of another
    /// size are rejected when saved.
    #[func]
    fn get_block_size_po2(&self) -> i32 {
        self.block_size_po2_value
    }

    #[func]
    fn set_block_size_po2(&mut self, po2: i32) {
        self.block_size_po2_value = po2;
    }

    /// log2 of the region edge in blocks (default 5, upstream 4). Blocks are
    /// looked up in the region file it selects, so changing it makes blocks
    /// saved under another value unreachable until they are converted.
    #[func]
    fn get_region_size_po2(&self) -> i32 {
        self.region_size_po2_value
    }

    #[func]
    fn set_region_size_po2(&mut self, po2: i32) {
        self.region_size_po2_value = po2;
    }

    /// Sector size in bytes of newly created region files (default 512).
    #[func]
    fn get_sector_size(&self) -> i32 {
        self.sector_size_value
    }

    #[func]
    fn set_sector_size(&mut self, size: i32) {
        self.sector_size_value = size;
    }
}
