use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use godot::classes::ProjectSettings;
use godot::prelude::*;
/// `VoxelStream.compression_mode` values: upstream's `VoxelBlockSerializer.Compression`.
pub(crate) const COMPRESSION_MODE_NONE: i32 = 0;
pub(crate) const COMPRESSION_MODE_LZ4: i32 = 1;
pub(crate) const COMPRESSION_MODE_ZSTD: i32 = 2;

use voxel_core::streams::compressed_data::Compression;
use voxel_core::streams::{
    LoadResult, MemoryStream, RegionFilesStream, SaveLatencyStream, VoxelLoadQuery, VoxelSaveQuery,
    VoxelStream,
};

/// The compression a `compression_mode` has blocks written with. Zstandard is
/// not built into voxel-core, so that mode is refused rather than written as
/// LZ4 under another name.
pub(crate) fn compression_from_mode(mode: i32) -> Result<Compression, &'static str> {
    match mode {
        COMPRESSION_MODE_NONE => Ok(Compression::None),
        COMPRESSION_MODE_LZ4 => Ok(Compression::Lz4),
        COMPRESSION_MODE_ZSTD => {
            Err("ZSTD (2) is not available in this build, which has no zstd; use LZ4 (1)")
        }
        _ => Err("mode must be one of 0 (None), 1 (LZ4), 2 (ZSTD)"),
    }
}

/// `VoxelStream` result codes.
/// Every channel of a buffer, as upstream `VoxelBuffer::ALL_CHANNELS_MASK`.
pub(crate) const ALL_CHANNELS_MASK: i32 = 255;
pub(crate) const RESULT_ERROR: i32 = 0;
pub(crate) const RESULT_BLOCK_FOUND: i32 = 2;
pub(crate) const RESULT_BLOCK_NOT_FOUND: i32 = 1;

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

fn replace_region_directory(
    source: &std::path::Path,
    converted: &std::path::Path,
) -> Result<(), String> {
    // Move the OLD region trees aside first (rename, not delete): a crash
    // mid-swap leaves the backup recoverable. Delete only after every
    // converted entry has landed.
    let backup = source.with_extension("vxr-backup");
    let _ = std::fs::remove_dir_all(&backup);
    std::fs::create_dir_all(&backup).map_err(|e| format!("create {}: {e}", backup.display()))?;

    let entries =
        std::fs::read_dir(source).map_err(|e| format!("read {}: {e}", source.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("read entry: {e}"))?;
        let path = entry.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let is_region =
            name.starts_with("lod") || (name.starts_with("r.") && name.ends_with(".vxr"));
        if is_region {
            let to = backup.join(entry.file_name());
            std::fs::rename(&path, &to)
                .map_err(|e| format!("move {} -> {}: {e}", path.display(), to.display()))?;
        }
    }

    let converted_entries =
        std::fs::read_dir(converted).map_err(|e| format!("read {}: {e}", converted.display()))?;
    for entry in converted_entries {
        let entry = entry.map_err(|e| format!("read converted entry: {e}"))?;
        let from = entry.path();
        let to = source.join(entry.file_name());
        std::fs::rename(&from, &to)
            .map_err(|e| format!("move {} -> {}: {e}", from.display(), to.display()))?;
    }

    // Only now is the old data safe to discard.
    let _ = std::fs::remove_dir_all(&backup);
    Ok(())
}

#[derive(Clone)]
pub(crate) struct MemoryStreamHandle {
    stream: Arc<MemoryStream>,
    /// What terrains page through: the same stream, saving as slowly as the
    /// resource asks.
    paged: Arc<SaveLatencyStream<MemoryStream>>,
}

impl Default for MemoryStreamHandle {
    fn default() -> Self {
        let stream = Arc::new(MemoryStream::new());
        Self {
            paged: Arc::new(SaveLatencyStream::new(stream.clone())),
            stream,
        }
    }
}

impl MemoryStreamHandle {
    #[cfg(test)]
    pub(crate) fn typed_stream(&self) -> Arc<MemoryStream> {
        self.stream.clone()
    }

    pub(crate) fn core_stream(&self) -> Arc<dyn VoxelStream> {
        self.paged.clone()
    }

    fn set_save_latency_usec(&self, usec: u32) {
        self.paged.set_latency_usec(usec);
    }

    fn set_save_generator_output(&self, enabled: bool) {
        self.stream.set_save_generator_output(enabled);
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
    /// The inherited GDScript-facing `save_generator_output` property.
    #[export]
    #[var(get = get_save_generator_output, set = set_save_generator_output)]
    save_generator_output: PhantomVar<bool>,
    /// Inherited `compression_mode` (backing field): 0 None, 1 LZ4, 2 ZSTD.
    compression_mode_value: i32,
    /// Inherited `save_generator_output` (backing field).
    save_generator_output_value: bool,
    /// The inherited GDScript-facing `compression_mode` property.
    #[export]
    #[var(hint = ENUM, hint_string = "None,LZ4,ZSTD", get = get_compression_mode, set = set_compression_mode)]
    compression_mode: PhantomVar<i32>,
    /// The pinned GDScript-facing `artificial_save_latency_usec` property.
    #[export]
    #[var(get = get_artificial_save_latency_usec, set = set_artificial_save_latency_usec)]
    artificial_save_latency_usec: PhantomVar<i32>,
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
    /// Compression algorithm used when saving blocks (0=None, 1=LZ4,
    /// 2=ZSTD). Inherited from `VoxelStream`.
    #[func]
    fn get_compression_mode(&self) -> i32 {
        self.compression_mode_value
    }

    #[func]
    fn set_compression_mode(&mut self, mode: i32) {
        if let Err(reason) = compression_from_mode(mode) {
            godot_error!("VoxelStreamMemory.set_compression_mode: {reason}");
            return;
        }
        self.compression_mode_value = mode;
    }

    /// Whether the blocks a generator fills are kept in the stream as the
    /// terrain loads them, so they are loaded, not generated again, next
    /// time. Inherited from `VoxelStream`.
    #[func]
    fn get_save_generator_output(&self) -> bool {
        self.save_generator_output_value
    }

    #[func]
    fn set_save_generator_output(&mut self, enabled: bool) {
        self.save_generator_output_value = enabled;
        self.handle.set_save_generator_output(enabled);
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

    /// Size of a stream block in voxels. Inherited from `VoxelStream`.
    #[func]
    fn get_block_size(&self) -> Vector3 {
        let edge = (1u32 << self.handle.core_stream().get_block_size_po2()) as f32;
        Vector3::new(edge, edge, edge)
    }

    /// Bitmask of the channels the stream stores: all of them. Inherited from
    /// `VoxelStream`.
    #[func]
    fn get_used_channels_mask(&self) -> i32 {
        i32::from(self.handle.core_stream().get_used_channels_mask())
    }

    /// An error occurred when loading the block; the request will be aborted.
    #[constant]
    const RESULT_ERROR: i64 = RESULT_ERROR as i64;

    /// The block was not found; the requester may fall back on a generator.
    #[constant]
    const RESULT_BLOCK_NOT_FOUND: i64 = RESULT_BLOCK_NOT_FOUND as i64;

    /// The block was found.
    #[constant]
    const RESULT_BLOCK_FOUND: i64 = RESULT_BLOCK_FOUND as i64;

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
        self.artificial_save_latency_usec_value = latency_usec.max(0);
        self.handle
            .set_save_latency_usec(latency_usec.max(0) as u32);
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
        || is_script_stream(resource)
}

/// How an error names the script stream, when the build has it.
pub(crate) const SUPPORTED_SCRIPT_STREAM: &str = if cfg!(feature = "script-callbacks") {
    " or VoxelStreamScript"
} else {
    ""
};

#[cfg(feature = "script-callbacks")]
fn is_script_stream(resource: &Gd<Resource>) -> bool {
    resource
        .clone()
        .try_cast::<crate::script_callbacks::VoxelStreamScript>()
        .is_ok()
}

/// A build without the feature has no script stream to page through.
#[cfg(not(feature = "script-callbacks"))]
fn is_script_stream(_resource: &Gd<Resource>) -> bool {
    false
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
    #[cfg(feature = "script-callbacks")]
    if let Ok(script) = resource
        .clone()
        .try_cast::<crate::script_callbacks::VoxelStreamScript>()
    {
        return Some(script.bind().core_stream(&script));
    }
    None
}

fn report_invalid_settings(caller: &str, settings: &RegionFilesSettings) {
    let reason = match &settings.validity {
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

/// Why the properties of a `VoxelStreamRegionFiles` cannot build a stream.
/// Ranges follow upstream `VoxelStreamRegionFiles::check_meta`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegionFilesSettingsError {
    BlockSizePo2(i32),
    RegionSizePo2(i32),
    SectorSize(i32),
    EmptyDirectory,
}

impl std::fmt::Display for RegionFilesSettingsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BlockSizePo2(po2) => write!(f, "block_size_po2 must be in 1..=8, got {po2}"),
            Self::RegionSizePo2(po2) => {
                write!(f, "region_size_po2 must be in 0..=8, got {po2}")
            }
            Self::SectorSize(size) => {
                write!(f, "sector_size must be in 1..=65536, got {size}")
            }
            Self::EmptyDirectory => write!(f, "directory is empty"),
        }
    }
}

/// Check the properties of a region files stream.
fn validate_settings(
    has_directory: bool,
    block_size_po2: i32,
    region_size_po2: i32,
    sector_size: i32,
) -> Result<(), RegionFilesSettingsError> {
    if !has_directory {
        return Err(RegionFilesSettingsError::EmptyDirectory);
    }
    if !(1..=8).contains(&block_size_po2) {
        return Err(RegionFilesSettingsError::BlockSizePo2(block_size_po2));
    }
    if !(0..=8).contains(&region_size_po2) {
        return Err(RegionFilesSettingsError::RegionSizePo2(region_size_po2));
    }
    if !(1..=65536).contains(&sector_size) {
        return Err(RegionFilesSettingsError::SectorSize(sector_size));
    }
    Ok(())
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
    save_generator_output: bool,
    /// `Err` while a property holds a value a region file cannot store, or
    /// while `directory` is empty.
    validity: Result<(), RegionFilesSettingsError>,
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
            let stream = settings.validity.ok().map(|_| {
                // A region of less than one block holds nothing, and so does
                // a sector.
                let stream = Arc::new(
                    RegionFilesStream::with_block_size(
                        settings.directory.clone(),
                        1i32 << settings.region_size_po2,
                        settings.sector_size.max(1) as u32,
                        settings.block_size_po2 as u8,
                    )
                    // The setter lets no other mode through.
                    .with_compression(
                        compression_from_mode(settings.compression_mode)
                            .unwrap_or(Compression::Lz4),
                    ),
                );
                stream.set_save_generator_output(settings.save_generator_output);
                stream
            });
            *cache = Some((settings.clone(), stream.clone()));
        }
        cache.as_ref().and_then(|(_, stream)| stream.clone())
    }

    /// Give `enabled` to the stream built for the current settings, if there
    /// is one: a terrain paging through it keeps the same stream.
    fn set_save_generator_output(&self, enabled: bool) {
        let cache = self.cache.lock().unwrap_or_else(|error| error.into_inner());
        if let Some((settings, Some(stream))) = cache.as_ref() {
            if settings.validity.is_ok() {
                stream.set_save_generator_output(enabled);
            }
        }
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
/// `VoxelStreamRegionFiles`. The first save locks the layout and the channel
/// depths into a `meta.vxrm` file, which later streams read back. The default
/// region edge is 32 blocks (`region_size_po2 = 5`), the layout this port has
/// always written; upstream defaults to 16.
#[derive(GodotClass)]
#[class(base = Resource, tool)]
pub struct VoxelStreamRegionFiles {
    base: Base<Resource>,
    /// The inherited GDScript-facing `save_generator_output` property.
    #[export]
    #[var(get = get_save_generator_output, set = set_save_generator_output)]
    save_generator_output: PhantomVar<bool>,
    /// Stream over that directory, keeping opened region files cached.
    handle: RegionFilesHandle,
    /// Pinned `block_size_po2` (backing field). Upstream default 4.
    block_size_po2_value: i32,
    /// log2 of the region edge in blocks (backing field). Upstream default 4.
    region_size_po2_value: i32,
    /// Sector size in bytes of new region files (backing field). Upstream
    /// default 512.
    sector_size_value: i32,
    /// The inherited GDScript-facing `compression_mode` property.
    #[export]
    #[var(hint = ENUM, hint_string = "None,LZ4,ZSTD", get = get_compression_mode, set = set_compression_mode)]
    compression_mode: PhantomVar<i32>,
    /// Directory where `.vxr` region files are stored.
    #[export]
    #[var(hint = DIR)]
    directory: GString,
    /// The pinned GDScript-facing `region_size_po2` property.
    #[export_group(name = "Dimensions")]
    #[export]
    #[var(get = get_region_size_po2, set = set_region_size_po2)]
    region_size_po2: PhantomVar<i32>,
    /// Inherited `compression_mode` (backing field): 0 None, 1 LZ4, 2 ZSTD.
    compression_mode_value: i32,
    /// Inherited `save_generator_output` (backing field).
    save_generator_output_value: bool,
    /// The pinned GDScript-facing `block_size_po2` property.
    #[export]
    #[var(get = get_block_size_po2, set = set_block_size_po2)]
    block_size_po2: PhantomVar<i32>,
    /// The pinned GDScript-facing `sector_size` property.
    #[export]
    #[var(get = get_sector_size, set = set_sector_size)]
    sector_size: PhantomVar<i32>,
}

#[godot_api]
impl IResource for VoxelStreamRegionFiles {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            directory: GString::new(),
            handle: RegionFilesHandle::default(),
            block_size_po2_value: 4,
            region_size_po2_value: 5,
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
    /// Compression algorithm used when saving blocks (0=None, 1=LZ4,
    /// 2=ZSTD). Inherited from `VoxelStream`.
    #[func]
    fn get_compression_mode(&self) -> i32 {
        self.compression_mode_value
    }

    #[func]
    fn set_compression_mode(&mut self, mode: i32) {
        if let Err(reason) = compression_from_mode(mode) {
            godot_error!("VoxelStreamRegionFiles.set_compression_mode: {reason}");
            return;
        }
        self.compression_mode_value = mode;
    }

    /// Whether the blocks a generator fills are written to the files as the
    /// terrain loads them, so they are loaded, not generated again, next
    /// time. Inherited from `VoxelStream`.
    #[func]
    fn get_save_generator_output(&self) -> bool {
        self.save_generator_output_value
    }

    #[func]
    fn set_save_generator_output(&mut self, enabled: bool) {
        self.save_generator_output_value = enabled;
        self.handle.set_save_generator_output(enabled);
    }
    /// The properties as the core stream needs them.
    fn settings(&self) -> RegionFilesSettings {
        let directory = ProjectSettings::singleton().globalize_path(&self.directory);
        let directory = PathBuf::from(directory.to_string());
        let validity = validate_settings(
            !self.directory.to_string().trim().is_empty(),
            self.block_size_po2_value,
            self.region_size_po2_value,
            self.sector_size_value,
        );
        RegionFilesSettings {
            directory,
            block_size_po2: self.block_size_po2_value,
            region_size_po2: self.region_size_po2_value,
            sector_size: self.sector_size_value,
            compression_mode: self.compression_mode_value,
            save_generator_output: self.save_generator_output_value,
            validity,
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

    /// Rewrite on-disk `.vxr` files to a new region/sector size. Keys:
    /// `region_size_po2`, `sector_size`. Writes into a sibling temp folder,
    /// then replaces `lod*` trees on success.
    #[func]
    fn convert_files(&mut self, new_settings: VarDictionary) {
        let region_po2 = new_settings
            .get("region_size_po2")
            .and_then(|value| value.try_to::<i32>().ok())
            .unwrap_or(self.region_size_po2_value)
            .clamp(0, 8);
        let sector_size = new_settings
            .get("sector_size")
            .and_then(|value| value.try_to::<i32>().ok())
            .unwrap_or(self.sector_size_value)
            .max(1);
        let requested_block_po2 = new_settings
            .get("block_size_po2")
            .and_then(|value| value.try_to::<i32>().ok())
            .unwrap_or(self.block_size_po2_value)
            .clamp(1, 8);
        // Block-size conversion is NOT supported: loaded VoxelBuffers keep
        // their original dimensions, so a destination stream with a
        // different block size rejects every save (BlockFormatMismatch).
        if requested_block_po2 != self.block_size_po2_value {
            godot_error!(
                "VoxelStreamRegionFiles.convert_files: block_size_po2 cannot be changed (source={}, requested={}); use the current value",
                self.block_size_po2_value,
                requested_block_po2
            );
        }
        let block_po2 = self.block_size_po2_value;
        let globalized = ProjectSettings::singleton().globalize_path(&self.directory);
        let source = PathBuf::from(globalized.to_string());
        if !source.is_dir() {
            godot_error!(
                "VoxelStreamRegionFiles.convert_files: directory {} does not exist",
                source.display()
            );
            return;
        }
        let dest = source.with_file_name(format!(
            "{}.convert-{}",
            source
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("voxel_data"),
            std::process::id()
        ));
        let region_blocks = 1i32 << region_po2;
        match RegionFilesStream::convert_directory_ex(
            source.clone(),
            dest.clone(),
            region_blocks,
            u32::try_from(sector_size).unwrap_or(512),
            u8::try_from(block_po2).unwrap_or(4),
        ) {
            Ok(copied) => {
                if let Err(error) = replace_region_directory(&source, &dest) {
                    godot_error!("VoxelStreamRegionFiles.convert_files: {error}");
                    let _ = std::fs::remove_dir_all(&dest);
                    return;
                }
                self.region_size_po2_value = region_po2;
                self.sector_size_value = sector_size;
                self.block_size_po2_value = block_po2;
                godot_print!("VoxelStreamRegionFiles.convert_files: rewrote {copied} blocks");
            }
            Err(error) => {
                godot_error!("VoxelStreamRegionFiles.convert_files: {error}");
                let _ = std::fs::remove_dir_all(&dest);
            }
        }
    }

    /// Size of a stream block in voxels, from `block_size_po2`. Inherited from
    /// `VoxelStream`.
    #[func]
    fn get_block_size(&self) -> Vector3 {
        let edge = (1u32 << self.block_size_po2_value.clamp(0, 8)) as f32;
        Vector3::new(edge, edge, edge)
    }

    /// Bitmask of the channels the stream stores: all of them, since the
    /// files can hold any channel. Does not need a valid directory.
    /// Inherited from `VoxelStream`.
    #[func]
    fn get_used_channels_mask(&self) -> i32 {
        ALL_CHANNELS_MASK
    }

    /// An error occurred when loading the block; the request will be aborted.
    #[constant]
    const RESULT_ERROR: i64 = RESULT_ERROR as i64;

    /// The block was not found; the requester may fall back on a generator.
    #[constant]
    const RESULT_BLOCK_NOT_FOUND: i64 = RESULT_BLOCK_NOT_FOUND as i64;

    /// The block was found.
    #[constant]
    const RESULT_BLOCK_FOUND: i64 = RESULT_BLOCK_FOUND as i64;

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
        self.block_size_po2_value = po2.clamp(0, 8);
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
        self.region_size_po2_value = po2.clamp(0, 8);
    }

    /// Sector size in bytes of newly created region files (default 512).
    #[func]
    fn get_sector_size(&self) -> i32 {
        self.sector_size_value
    }

    #[func]
    fn set_sector_size(&mut self, size: i32) {
        self.sector_size_value = size.max(1);
    }
}
