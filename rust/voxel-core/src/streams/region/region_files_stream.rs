use super::{RegionError, RegionFile, RegionFormat};
use crate::constants::voxel_constants::MAX_LOD;
use crate::math::Vector3i;
use crate::storage::voxel_buffer::{
    ALL_CHANNELS_MASK, DEFAULT_CHANNEL_DEPTH, DEFAULT_INDICES_CHANNEL_DEPTH,
    DEFAULT_SDF_CHANNEL_DEPTH, DEFAULT_TYPE_CHANNEL_DEPTH, DEFAULT_WEIGHTS_CHANNEL_DEPTH,
    MAX_CHANNELS,
};
use crate::storage::ChannelDepth;
use crate::storage::VoxelBuffer;
use crate::streams::compressed_data::Compression;
use crate::streams::{
    LoadResult, SaveMode, StreamResult, VoxelLoadQuery, VoxelSaveQuery, VoxelStream,
    VoxelStreamError,
};
use std::collections::HashMap;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};

/// Region edge in blocks this port has always written. Upstream's default is
/// 16 (`region_size_po2 = 4`); worlds saved by earlier builds rely on 32.
pub const DEFAULT_REGION_SIZE_PO2: u8 = 5;

type RegionRegistry = HashMap<PathBuf, Weak<SharedRegionFile>>;

// Paths are normalized before lookup. Publishing an empty entry under this
// short-held registry lock lets the entry's own mutex serialize lazy open and
// file I/O without serializing unrelated region files.
static REGION_REGISTRY: OnceLock<Mutex<RegionRegistry>> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegionKey {
    lod_index: u8,
    region_position: Vector3i,
}

impl RegionKey {
    fn from_block_position(position: Vector3i, lod_index: u8, region_size_po2: u8) -> Self {
        let region_size = 1 << region_size_po2;
        Self {
            lod_index,
            region_position: Vector3i::new(
                position.x.div_euclid(region_size),
                position.y.div_euclid(region_size),
                position.z.div_euclid(region_size),
            ),
        }
    }

    fn local_block_position(self, position: Vector3i, region_size_po2: u8) -> Vector3i {
        let region_size = 1 << region_size_po2;
        Vector3i::new(
            position.x.rem_euclid(region_size),
            position.y.rem_euclid(region_size),
            position.z.rem_euclid(region_size),
        )
    }
}

struct SharedRegionFile {
    path: PathBuf,
    file: Mutex<Option<RegionFile>>,
}

impl SharedRegionFile {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            file: Mutex::new(None),
        }
    }

    fn open(
        &self,
        create_if_not_found: bool,
        format: RegionFormat,
    ) -> Result<bool, VoxelStreamError> {
        let mut file = self.lock();
        if file.is_some() {
            return Ok(true);
        }

        match RegionFile::open_with_format(&self.path, create_if_not_found, format) {
            Ok(region) => {
                *file = Some(region);
                Ok(true)
            }
            Err(RegionError::NotFound(_)) if !create_if_not_found => Ok(false),
            Err(error) => Err(map_region_error(error, &self.path)),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Option<RegionFile>> {
        self.file.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn with_file<T>(
        &self,
        operation: impl FnOnce(&mut RegionFile) -> Result<T, RegionError>,
    ) -> Result<T, RegionError> {
        let mut file = self.lock();
        let Some(file) = file.as_mut() else {
            return Err(RegionError::Io(
                "shared region file was used before it was opened".to_owned(),
            ));
        };
        operation(file)
    }
}

/// Where and how a [`RegionFilesStream`] stores blocks.
///
/// A block is looked up in the region file chosen by `region_size_po2`, so
/// blocks saved under another layout stay unreachable until they are converted.
/// The defaults keep the layout this port has always written, so existing
/// worlds remain readable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionFilesLayout {
    /// log2 of the block edge in voxels. Blocks of another size are rejected.
    pub block_size_po2: u8,
    /// log2 of the region edge in blocks.
    pub region_size_po2: u8,
    /// Block data starts at multiples of this many bytes.
    pub sector_size: u32,
    /// Compression written into saved blocks. Blocks are read back whichever
    /// compression they were saved with.
    pub compression: Compression,
}

/// Why a [`RegionFilesLayout`] was rejected. Ranges follow upstream
/// `VoxelStreamRegionFiles::check_meta`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionFilesLayoutError {
    BlockSizePo2(u8),
    RegionSizePo2(u8),
    SectorSize(u32),
    /// Each size is in range, but together they need more sectors per block,
    /// or sector indexes, than a region file header can address.
    TooLargeForHeader,
    /// No directory to store region files in.
    EmptyDirectory,
}

impl std::fmt::Display for RegionFilesLayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BlockSizePo2(po2) => write!(f, "block_size_po2 must be in 1..=8, got {po2}"),
            Self::RegionSizePo2(po2) => {
                write!(f, "region_size_po2 must be in 1..=8, got {po2}")
            }
            Self::SectorSize(size) => {
                write!(f, "sector_size must be in 1..=65536, got {size}")
            }
            Self::TooLargeForHeader => write!(
                f,
                "block_size_po2, region_size_po2 and sector_size cannot be stored together: \
                 use a larger sector_size or smaller blocks or regions"
            ),
            Self::EmptyDirectory => write!(f, "directory is empty"),
        }
    }
}

impl std::error::Error for RegionFilesLayoutError {}

impl Default for RegionFilesLayout {
    fn default() -> Self {
        Self {
            block_size_po2: 4, // 16³ blocks
            region_size_po2: DEFAULT_REGION_SIZE_PO2,
            sector_size: 512,
            compression: Compression::Lz4,
        }
    }
}

impl RegionFilesLayout {
    /// Validate the ranges a region file header can store.
    pub fn new(
        block_size_po2: u8,
        region_size_po2: u8,
        sector_size: u32,
        compression: Compression,
    ) -> Result<Self, RegionFilesLayoutError> {
        if !(1..=8).contains(&block_size_po2) {
            return Err(RegionFilesLayoutError::BlockSizePo2(block_size_po2));
        }
        if !(1..=8).contains(&region_size_po2) {
            return Err(RegionFilesLayoutError::RegionSizePo2(region_size_po2));
        }
        if !(1..=65536).contains(&sector_size) {
            return Err(RegionFilesLayoutError::SectorSize(sector_size));
        }
        let layout = Self {
            block_size_po2,
            region_size_po2,
            sector_size,
            compression,
        };
        // The ranges alone allow combinations a region file cannot address.
        let mut depths = [DEFAULT_CHANNEL_DEPTH; MAX_CHANNELS];
        depths[0] = DEFAULT_TYPE_CHANNEL_DEPTH;
        depths[1] = DEFAULT_SDF_CHANNEL_DEPTH;
        depths[3] = DEFAULT_INDICES_CHANNEL_DEPTH;
        depths[4] = DEFAULT_WEIGHTS_CHANNEL_DEPTH;
        if layout.header_format(depths).validate_result().is_err() {
            return Err(RegionFilesLayoutError::TooLargeForHeader);
        }
        Ok(layout)
    }

    /// The header a region file created under this layout starts with.
    fn header_format(self, channel_depths: [ChannelDepth; MAX_CHANNELS]) -> RegionFormat {
        RegionFormat {
            block_size_po2: self.block_size_po2,
            region_size: Vector3i::splat(1 << self.region_size_po2),
            channel_depths,
            sector_size: self.sector_size,
            ..RegionFormat::default()
        }
    }

    /// The header of a region file created before its first block is known.
    fn template_format(self) -> RegionFormat {
        self.header_format([DEFAULT_CHANNEL_DEPTH; MAX_CHANNELS])
    }
}

pub struct RegionFilesStream {
    directory: PathBuf,
    layout: RegionFilesLayout,
    regions: Mutex<HashMap<RegionKey, Arc<SharedRegionFile>>>,
}

impl RegionFilesStream {
    /// Stream over `directory` using the default layout.
    pub fn new(directory: PathBuf) -> Self {
        Self::with_layout(directory, RegionFilesLayout::default())
    }

    /// Stream over `directory` using `layout`.
    pub fn with_layout(directory: PathBuf, layout: RegionFilesLayout) -> Self {
        Self {
            directory: normalize_directory(directory),
            layout,
            regions: Mutex::new(HashMap::new()),
        }
    }

    /// The layout blocks are stored under.
    pub fn layout(&self) -> RegionFilesLayout {
        self.layout
    }

    fn region_path(&self, key: RegionKey) -> PathBuf {
        let position = key.region_position;
        self.directory
            .join(format!("lod{}", key.lod_index))
            .join(format!(
                "r.{}.{}.{}.vxr",
                position.x, position.y, position.z
            ))
    }

    fn legacy_region_path(&self, key: RegionKey) -> Option<PathBuf> {
        if key.lod_index != 0 {
            return None;
        }
        let position = key.region_position;
        Some(self.directory.join(format!(
            "r.{}.{}.{}.vxr",
            position.x, position.y, position.z
        )))
    }

    fn get_cached_region(&self, key: RegionKey) -> Option<Arc<SharedRegionFile>> {
        self.lock_regions().get(&key).cloned()
    }

    fn get_or_open_region(
        &self,
        key: RegionKey,
        create_if_not_found: bool,
        format: RegionFormat,
    ) -> Result<Option<Arc<SharedRegionFile>>, VoxelStreamError> {
        if let Some(region) = self.get_cached_region(key) {
            return Ok(Some(region));
        }

        let current_path = self.region_path(key);
        // The current layout is authoritative when both layouts exist.
        if let Some(region) = open_shared_region(current_path.clone(), false, format.clone())? {
            return self.cached_if_layout_matches(key, region);
        }

        // Keep an existing legacy LOD0 file as this region's read/write target.
        // Creating the current path only after both probes prevents split data.
        if let Some(legacy_path) = self.legacy_region_path(key) {
            if let Some(region) = open_shared_region(legacy_path, false, format.clone())? {
                return self.cached_if_layout_matches(key, region);
            }
        }

        if !create_if_not_found {
            return Ok(None);
        }

        let lod_directory = current_path
            .parent()
            .expect("region path always has a LOD directory");
        std::fs::create_dir_all(lod_directory).map_err(|error| {
            VoxelStreamError::Io(format!(
                "create region directory {}: {error}",
                lod_directory.display()
            ))
        })?;
        let region = open_shared_region(current_path, true, format)?
            .expect("create_if_not_found always returns a region or an error");
        Ok(Some(self.cache_region(key, region)))
    }

    /// Cache `region` for `key`, unless it was written under another block or
    /// region size: blocks would then be read from the wrong slots.
    fn cached_if_layout_matches(
        &self,
        key: RegionKey,
        region: Arc<SharedRegionFile>,
    ) -> Result<Option<Arc<SharedRegionFile>>, VoxelStreamError> {
        let expected = self.layout.template_format();
        let matches = region
            .with_file(|file| -> Result<bool, RegionError> {
                let format = file.format();
                Ok(format.block_size_po2 == expected.block_size_po2
                    && format.region_size == expected.region_size)
            })
            .unwrap_or(false);
        if !matches {
            return Err(VoxelStreamError::BlockFormatMismatch);
        }
        Ok(Some(self.cache_region(key, region)))
    }

    fn cache_region(&self, key: RegionKey, region: Arc<SharedRegionFile>) -> Arc<SharedRegionFile> {
        self.lock_regions().entry(key).or_insert(region).clone()
    }

    fn lock_regions(&self) -> MutexGuard<'_, HashMap<RegionKey, Arc<SharedRegionFile>>> {
        self.regions.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl VoxelStream for RegionFilesStream {
    fn load_voxel_block(&self, query: VoxelLoadQuery<'_>) -> StreamResult<LoadResult> {
        // An uncreated buffer takes the size of the stored block.
        if query.voxel_buffer.size() != Vector3i::zero() {
            check_block_size(query.voxel_buffer, &self.layout)?;
        }
        let region_size_po2 = self.layout.region_size_po2;
        let key = RegionKey::from_block_position(
            query.position_in_blocks,
            query.lod_index,
            region_size_po2,
        );
        let local_position = key.local_block_position(query.position_in_blocks, region_size_po2);
        let region = if let Some(region) = self.get_cached_region(key) {
            region
        } else {
            let Some(region) =
                self.get_or_open_region(key, false, self.layout.template_format())?
            else {
                return Ok(LoadResult::NotFound);
            };
            region
        };
        let result = region.with_file(|file| file.load_block(local_position, query.voxel_buffer));
        match result {
            // The file decides what is deserialized; refuse a block of a size
            // the terrain using this stream does not expect.
            Ok(()) => check_block_size(query.voxel_buffer, &self.layout).map(|_| LoadResult::Found),
            Err(RegionError::BlockNotFound | RegionError::NotFound(_)) => Ok(LoadResult::NotFound),
            Err(error) => Err(map_region_error(error, &region.path)),
        }
    }

    fn save_voxel_block(&self, query: VoxelSaveQuery<'_>) -> StreamResult<()> {
        check_block_size(query.voxel_buffer, &self.layout)?;
        let region_size_po2 = self.layout.region_size_po2;
        let key = RegionKey::from_block_position(
            query.position_in_blocks,
            query.lod_index,
            region_size_po2,
        );
        let local_position = key.local_block_position(query.position_in_blocks, region_size_po2);
        let format = format_for_block(query.voxel_buffer, &self.layout)?;
        let region = self
            .get_or_open_region(key, true, format)?
            .expect("create_if_not_found always returns a region or an error");
        let compression = self.layout.compression;
        region
            .with_file(|file| file.save_block(local_position, query.voxel_buffer, compression))
            .map_err(|error| map_region_error(error, &region.path))
    }

    fn get_block_size_po2(&self) -> u8 {
        self.layout.block_size_po2
    }

    fn get_used_channels_mask(&self) -> u8 {
        ALL_CHANNELS_MASK
    }

    fn get_lod_count(&self) -> u8 {
        MAX_LOD as u8
    }

    fn get_supported_save_mode(&self) -> SaveMode {
        SaveMode::Filesystem
    }

    fn flush(&self) -> StreamResult<()> {
        let regions = self.lock_regions().values().cloned().collect::<Vec<_>>();
        flush_all(regions, |region| {
            region
                .with_file(RegionFile::flush)
                .map_err(|error| map_region_error(error, &region.path))
        })
    }
}

fn open_shared_region(
    path: PathBuf,
    create_if_not_found: bool,
    format: RegionFormat,
) -> Result<Option<Arc<SharedRegionFile>>, VoxelStreamError> {
    // Never publish a lexical fallback: another alias may become resolvable
    // before this thread reaches `RegionFile::open`, yielding two handles.
    let Some(path) = region_identity_path(&path).map_err(|error| {
        VoxelStreamError::Io(format!("resolve region path {}: {error}", path.display()))
    })?
    else {
        if create_if_not_found {
            return Err(VoxelStreamError::Io(format!(
                "resolve region path {} after creating its parent",
                path.display()
            )));
        }
        return Ok(None);
    };
    let region = shared_region(path);
    if region.open(create_if_not_found, format)? {
        Ok(Some(region))
    } else {
        Ok(None)
    }
}

fn region_identity_path(path: &Path) -> io::Result<Option<PathBuf>> {
    region_identity_path_with(
        path,
        |path| std::fs::canonicalize(path),
        |path| std::fs::metadata(path).map(|metadata| metadata.is_dir()),
    )
}

fn region_identity_path_with<C, D>(
    path: &Path,
    mut canonicalize: C,
    mut is_directory: D,
) -> io::Result<Option<PathBuf>>
where
    C: FnMut(&Path) -> io::Result<PathBuf>,
    D: FnMut(&Path) -> io::Result<bool>,
{
    match canonicalize(path) {
        Ok(canonical) => return Ok(Some(canonical)),
        Err(error) if is_resolution_absence(error.kind()) => {}
        Err(error) => return Err(error),
    }

    let Some((parent, file_name)) = path.parent().zip(path.file_name()) else {
        return Ok(None);
    };
    let canonical_parent = match canonicalize(parent) {
        Ok(canonical_parent) => canonical_parent,
        Err(error) if is_resolution_absence(error.kind()) => return Ok(None),
        Err(error) => return Err(error),
    };
    match is_directory(&canonical_parent) {
        Ok(true) => Ok(Some(canonical_parent.join(file_name))),
        Ok(false) => Ok(None),
        Err(error) if is_resolution_absence(error.kind()) => Ok(None),
        Err(error) => Err(error),
    }
}

fn is_resolution_absence(kind: io::ErrorKind) -> bool {
    matches!(kind, io::ErrorKind::NotFound | io::ErrorKind::NotADirectory)
}

fn shared_region(path: PathBuf) -> Arc<SharedRegionFile> {
    let registry = REGION_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
    let mut registry = registry.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(region) = registry.get(&path).and_then(Weak::upgrade) {
        return region;
    }

    registry.retain(|_, region| region.strong_count() > 0);
    let region = Arc::new(SharedRegionFile::new(path.clone()));
    registry.insert(path, Arc::downgrade(&region));
    region
}

fn normalize_directory(directory: PathBuf) -> PathBuf {
    let absolute = if directory.is_absolute() {
        directory
    } else {
        match std::env::current_dir() {
            Ok(current_directory) => current_directory.join(directory),
            Err(_) => directory,
        }
    };

    let mut ancestor = Some(absolute.as_path());
    while let Some(path) = ancestor {
        if let Ok(canonical) = path.canonicalize() {
            let suffix = absolute.strip_prefix(path).unwrap_or(Path::new(""));
            return normalize_lexically(canonical.join(suffix));
        }
        ancestor = path.parent();
    }
    normalize_lexically(absolute)
}

fn normalize_lexically(path: PathBuf) -> PathBuf {
    let is_absolute = path.is_absolute();
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(_) | Component::RootDir | Component::Normal(_) => {
                normalized.push(component.as_os_str());
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() && !is_absolute {
                    normalized.push(component.as_os_str());
                }
            }
        }
    }
    normalized
}

fn flush_all<I, T, F, E>(items: I, mut flush: F) -> Result<(), E>
where
    I: IntoIterator<Item = T>,
    F: FnMut(T) -> Result<(), E>,
{
    let mut first_error = None;
    for item in items {
        if let Err(error) = flush(item) {
            first_error.get_or_insert(error);
        }
    }
    match first_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

/// Reject blocks that are not the cube the layout stores.
fn check_block_size(block: &VoxelBuffer, layout: &RegionFilesLayout) -> StreamResult<()> {
    if block.size() == Vector3i::splat(1 << layout.block_size_po2) {
        return Ok(());
    }
    Err(VoxelStreamError::BlockFormatMismatch)
}

fn format_for_block(
    block: &VoxelBuffer,
    layout: &RegionFilesLayout,
) -> Result<RegionFormat, VoxelStreamError> {
    check_block_size(block, layout)?;
    let mut format = layout.header_format([DEFAULT_CHANNEL_DEPTH; MAX_CHANNELS]);
    for channel_index in 0..MAX_CHANNELS {
        format.channel_depths[channel_index] = block.channel_depth(channel_index);
    }
    format
        .validate_result()
        .map_err(|_| VoxelStreamError::BlockFormatMismatch)?;
    Ok(format)
}

fn map_region_error(error: RegionError, path: &Path) -> VoxelStreamError {
    match error {
        RegionError::BlockFormatMismatch => VoxelStreamError::BlockFormatMismatch,
        RegionError::InvalidBlockPosition => VoxelStreamError::InvalidBlockPosition {
            position: Vector3i::zero(),
        },
        RegionError::NotFound(message) | RegionError::Io(message) => {
            VoxelStreamError::Io(format!("region {}: {message}", path.display()))
        }
        RegionError::BadHeader(message) => {
            VoxelStreamError::CorruptData(format!("region {}: {message}", path.display()))
        }
        RegionError::UnsupportedVersion(version) => VoxelStreamError::CorruptData(format!(
            "region {} has unsupported version {version}",
            path.display()
        )),
        RegionError::BlockSerializer(error) => {
            VoxelStreamError::CorruptData(format!("region {} block data: {error}", path.display()))
        }
        RegionError::BlockNotFound => VoxelStreamError::CorruptData(format!(
            "region {} block unexpectedly missing",
            path.display()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        flush_all, format_for_block, open_shared_region, region_identity_path_with,
        RegionFilesLayout, RegionFilesLayoutError, RegionFilesStream, RegionKey,
        DEFAULT_REGION_SIZE_PO2, REGION_REGISTRY,
    };
    use crate::math::Vector3i;
    use crate::storage::{Allocator, ChannelId, VoxelBuffer};
    use crate::streams::compressed_data::Compression;
    use crate::streams::region::RegionFile;
    use crate::streams::{
        LoadResult, VoxelLoadQuery, VoxelSaveQuery, VoxelStream, VoxelStreamError,
    };
    use std::io;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{mpsc, Arc, Barrier};
    use std::time::Duration;

    static NEXT_TEMP_DIR: AtomicU64 = AtomicU64::new(0);

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            let unique = NEXT_TEMP_DIR.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "godot-voxel-region-stream-{}-{unique}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn sample_block(value: u64) -> VoxelBuffer {
        let mut block = VoxelBuffer::with_size(Vector3i::splat(16));
        block.set_voxel(value, 1, 2, 3, ChannelId::Type.index());
        block
    }

    fn save(
        stream: &RegionFilesStream,
        position: Vector3i,
        lod_index: u8,
        block: &VoxelBuffer,
    ) -> Result<(), VoxelStreamError> {
        stream.save_voxel_block(VoxelSaveQuery::new(block, position, lod_index))
    }

    fn load(
        stream: &RegionFilesStream,
        position: Vector3i,
        lod_index: u8,
    ) -> Result<(LoadResult, VoxelBuffer), VoxelStreamError> {
        let mut block = VoxelBuffer::new(Allocator::Default);
        let result =
            stream.load_voxel_block(VoxelLoadQuery::new(&mut block, position, lod_index))?;
        Ok((result, block))
    }

    fn test_layout(
        block_size_po2: u8,
        region_size_po2: u8,
        sector_size: u32,
        compression: Compression,
    ) -> RegionFilesLayout {
        RegionFilesLayout::new(block_size_po2, region_size_po2, sector_size, compression).unwrap()
    }

    #[test]
    fn layout_rejects_values_a_region_header_cannot_store() {
        assert_eq!(
            RegionFilesLayout::new(0, 4, 512, Compression::Lz4),
            Err(RegionFilesLayoutError::BlockSizePo2(0))
        );
        assert_eq!(
            RegionFilesLayout::new(9, 4, 512, Compression::Lz4),
            Err(RegionFilesLayoutError::BlockSizePo2(9))
        );
        assert_eq!(
            RegionFilesLayout::new(4, 0, 512, Compression::Lz4),
            Err(RegionFilesLayoutError::RegionSizePo2(0))
        );
        assert_eq!(
            RegionFilesLayout::new(4, 4, 0, Compression::Lz4),
            Err(RegionFilesLayoutError::SectorSize(0))
        );
        assert_eq!(
            RegionFilesLayout::new(4, 4, 65537, Compression::Lz4),
            Err(RegionFilesLayoutError::SectorSize(65537))
        );
        assert_eq!(
            RegionFilesLayout::new(4, 4, 64, Compression::Lz4),
            Err(RegionFilesLayoutError::TooLargeForHeader)
        );
        assert!(RegionFilesLayout::new(6, 4, 65536, Compression::None).is_ok());
    }

    #[test]
    fn default_layout_keeps_regions_of_32_blocks() {
        let position = Vector3i::new(31, 32, -33);
        let key = RegionKey::from_block_position(position, 0, DEFAULT_REGION_SIZE_PO2);

        assert_eq!(RegionFilesLayout::default().region_size_po2, 5);
        assert_eq!(key.region_position, Vector3i::new(0, 1, -2));
        assert_eq!(
            key.local_block_position(position, DEFAULT_REGION_SIZE_PO2),
            Vector3i::new(31, 0, 31)
        );
    }

    #[test]
    fn region_size_po2_decides_which_file_holds_a_block() {
        let dir = TestDir::new();
        let layout = test_layout(4, 1, 512, Compression::Lz4);
        let stream = RegionFilesStream::with_layout(dir.path().to_path_buf(), layout);
        assert_eq!(stream.layout(), layout);

        save(&stream, Vector3i::new(1, 0, 2), 0, &sample_block(7)).unwrap();
        save(&stream, Vector3i::new(2, 0, 2), 0, &sample_block(9)).unwrap();
        stream.flush().unwrap();
        drop(stream);
        assert!(dir.path().join("lod0/r.0.0.1.vxr").is_file());
        assert!(dir.path().join("lod0/r.1.0.1.vxr").is_file());

        let reopened = RegionFilesStream::with_layout(dir.path().to_path_buf(), layout);
        let (_, first) = load(&reopened, Vector3i::new(1, 0, 2), 0).unwrap();
        let (_, second) = load(&reopened, Vector3i::new(2, 0, 2), 0).unwrap();
        assert_eq!(first.get_voxel(1, 2, 3, ChannelId::Type.index()), 7);
        assert_eq!(second.get_voxel(1, 2, 3, ChannelId::Type.index()), 9);

        // Blocks stored under another region size are not looked up there.
        let other = RegionFilesStream::new(dir.path().to_path_buf());
        let (result, _) = load(&other, Vector3i::new(1, 0, 2), 0).unwrap();
        assert_eq!(result, LoadResult::NotFound);
    }

    #[test]
    fn block_size_po2_applies_to_saved_and_loaded_blocks() {
        let dir = TestDir::new();
        let layout = test_layout(3, 5, 512, Compression::Lz4);
        let stream = RegionFilesStream::with_layout(dir.path().to_path_buf(), layout);

        assert_eq!(
            save(&stream, Vector3i::zero(), 0, &sample_block(1)),
            Err(VoxelStreamError::BlockFormatMismatch)
        );

        let mut small_block = VoxelBuffer::with_size(Vector3i::splat(8));
        small_block.set_voxel(5, 7, 7, 7, ChannelId::Type.index());
        save(&stream, Vector3i::zero(), 0, &small_block).unwrap();

        // A buffer the caller already sized must also be the expected cube.
        let mut mismatched = sample_block(0);
        assert_eq!(
            stream.load_voxel_block(VoxelLoadQuery::new(&mut mismatched, Vector3i::zero(), 0)),
            Err(VoxelStreamError::BlockFormatMismatch)
        );

        let (result, loaded) = load(&stream, Vector3i::zero(), 0).unwrap();
        assert_eq!(result, LoadResult::Found);
        assert_eq!(loaded.size(), Vector3i::splat(8));
        assert_eq!(loaded.get_voxel(7, 7, 7, ChannelId::Type.index()), 5);

        // A file holding other block sizes is refused instead of returning a
        // block of an unexpected size.
        let wrong_size = test_layout(4, 5, 512, Compression::Lz4);
        let other = RegionFilesStream::with_layout(dir.path().to_path_buf(), wrong_size);
        assert_eq!(
            other.load_voxel_block(VoxelLoadQuery::new(
                &mut VoxelBuffer::new(Allocator::Default),
                Vector3i::zero(),
                0
            )),
            Err(VoxelStreamError::BlockFormatMismatch)
        );
    }

    #[test]
    fn compression_and_sector_size_of_the_layout_are_written() {
        for compression in [Compression::None, Compression::Lz4Be, Compression::Lz4] {
            let dir = TestDir::new();
            let layout = test_layout(4, 4, 256, compression);
            let stream = RegionFilesStream::with_layout(dir.path().to_path_buf(), layout);

            save(&stream, Vector3i::new(-1, 3, 5), 2, &sample_block(17)).unwrap();
            stream.flush().unwrap();
            drop(stream);

            let region = RegionFile::open(&dir.path().join("lod2/r.-1.0.0.vxr"), false).unwrap();
            assert_eq!(region.format().sector_size, 256);
            drop(region);

            // Blocks read back whatever compression and sector size wrote them.
            let reader = test_layout(4, 4, 512, Compression::Lz4);
            let reopened = RegionFilesStream::with_layout(dir.path().to_path_buf(), reader);
            let (result, loaded) = load(&reopened, Vector3i::new(-1, 3, 5), 2).unwrap();
            assert_eq!(result, LoadResult::Found);
            assert_eq!(loaded.get_voxel(1, 2, 3, ChannelId::Type.index()), 17);
        }
    }

    #[test]
    fn region_file_of_another_region_size_is_refused() {
        let dir = TestDir::new();
        let writer = test_layout(4, 4, 512, Compression::Lz4);
        let stream = RegionFilesStream::with_layout(dir.path().to_path_buf(), writer);
        // Every coordinate falls in region (-1, -1, -1) under both layouts, so
        // both open the same file, whose 16-block regions cannot hold the
        // 32-block local position.
        let position = Vector3i::new(-1, -3, -5);
        save(&stream, position, 0, &sample_block(3)).unwrap();
        stream.flush().unwrap();
        drop(stream);

        let other = test_layout(4, 5, 512, Compression::Lz4);
        let reader = RegionFilesStream::with_layout(dir.path().to_path_buf(), other);
        assert_eq!(
            reader.load_voxel_block(VoxelLoadQuery::new(
                &mut VoxelBuffer::new(Allocator::Default),
                position,
                0
            )),
            Err(VoxelStreamError::BlockFormatMismatch)
        );
    }

    #[test]
    fn round_trips_negative_block_position() {
        let dir = TestDir::new();
        let stream = RegionFilesStream::new(dir.path().to_path_buf());
        let position = Vector3i::new(-1, -33, 2);

        save(&stream, position, 0, &sample_block(41)).unwrap();
        stream.flush().unwrap();
        drop(stream);
        let reopened = RegionFilesStream::new(dir.path().to_path_buf());
        let (result, loaded) = load(&reopened, position, 0).unwrap();

        assert_eq!(result, LoadResult::Found);
        assert_eq!(loaded.get_voxel(1, 2, 3, ChannelId::Type.index()), 41);
        assert!(dir.path().join("lod0/r.-1.-2.0.vxr").is_file());
    }

    #[test]
    fn keeps_same_position_separate_across_lods() {
        let dir = TestDir::new();
        let stream = RegionFilesStream::new(dir.path().to_path_buf());
        let position = Vector3i::new(3, 4, 5);

        save(&stream, position, 0, &sample_block(10)).unwrap();
        save(&stream, position, 1, &sample_block(20)).unwrap();

        let (lod0_result, lod0) = load(&stream, position, 0).unwrap();
        let (lod1_result, lod1) = load(&stream, position, 1).unwrap();
        assert_eq!(lod0_result, LoadResult::Found);
        assert_eq!(lod1_result, LoadResult::Found);
        assert_eq!(lod0.get_voxel(1, 2, 3, ChannelId::Type.index()), 10);
        assert_eq!(lod1.get_voxel(1, 2, 3, ChannelId::Type.index()), 20);
    }

    #[test]
    fn concurrent_saves_to_one_region_preserve_every_block() {
        const BLOCK_COUNT: usize = 8;

        let dir = TestDir::new();
        let stream = Arc::new(RegionFilesStream::new(dir.path().to_path_buf()));
        let start = Arc::new(Barrier::new(BLOCK_COUNT));
        let mut threads = Vec::new();
        for index in 0..BLOCK_COUNT {
            let stream = stream.clone();
            let start = start.clone();
            threads.push(std::thread::spawn(move || {
                let block = sample_block(index as u64 + 1);
                start.wait();
                save(&stream, Vector3i::new(index as i32, 0, 0), 0, &block).unwrap();
            }));
        }
        for thread in threads {
            thread.join().unwrap();
        }
        stream.flush().unwrap();
        drop(stream);
        let reopened = RegionFilesStream::new(dir.path().to_path_buf());

        for index in 0..BLOCK_COUNT {
            let (result, block) = load(&reopened, Vector3i::new(index as i32, 0, 0), 0).unwrap();
            assert_eq!(result, LoadResult::Found);
            assert_eq!(
                block.get_voxel(1, 2, 3, ChannelId::Type.index()),
                index as u64 + 1
            );
        }
    }

    #[test]
    fn unresolved_load_probe_does_not_publish_a_registry_entry() {
        let dir = TestDir::new();
        let unresolved_path = dir
            .path()
            .join("not-created")
            .join("lod0")
            .join("r.0.0.0.vxr");

        let region = open_shared_region(
            unresolved_path.clone(),
            false,
            format_for_block(&sample_block(1), &RegionFilesLayout::default()).unwrap(),
        )
        .unwrap();

        assert!(region.is_none());
        if let Some(registry) = REGION_REGISTRY.get() {
            let registry = registry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert!(
                !registry.contains_key(&unresolved_path),
                "an unresolved raw path was published before its physical identity existed"
            );
        }
    }

    #[test]
    fn missing_region_load_returns_not_found() {
        let dir = TestDir::new();
        let stream = RegionFilesStream::new(dir.path().join("not-created"));

        let (result, _) = load(&stream, Vector3i::zero(), 0).unwrap();

        assert_eq!(result, LoadResult::NotFound);
    }

    #[test]
    fn creating_region_requires_a_resolved_parent() {
        let dir = TestDir::new();
        let unresolved_path = dir
            .path()
            .join("not-created")
            .join("lod0")
            .join("r.0.0.0.vxr");

        let error = match open_shared_region(
            unresolved_path,
            true,
            format_for_block(&sample_block(1), &RegionFilesLayout::default()).unwrap(),
        ) {
            Err(error) => error,
            Ok(_) => panic!("creation must not publish a region without a resolved parent"),
        };

        assert!(matches!(error, VoxelStreamError::Io(_)));
    }

    #[test]
    fn resolver_classifies_missing_or_non_directory_parent_as_absent() {
        for parent_error in [io::ErrorKind::NotFound, io::ErrorKind::NotADirectory] {
            let path = Path::new("/unresolved/lod0/r.0.0.0.vxr");
            let resolved = region_identity_path_with(
                path,
                |candidate| {
                    if candidate == path {
                        Err(io::Error::new(io::ErrorKind::NotFound, "missing target"))
                    } else {
                        Err(io::Error::new(parent_error, "unusable parent"))
                    }
                },
                |_| panic!("metadata must not run for an unresolved parent"),
            )
            .unwrap();

            assert_eq!(resolved, None);
        }
    }

    #[test]
    fn resolver_propagates_permission_denied() {
        let error = region_identity_path_with(
            Path::new("/unreadable/lod0/r.0.0.0.vxr"),
            |_| {
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "permission denied",
                ))
            },
            |_| panic!("metadata must not run after a canonicalization error"),
        )
        .unwrap_err();

        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn resolver_propagates_parent_metadata_error() {
        let path = Path::new("/pending/lod0/r.0.0.0.vxr");
        let canonical_parent = PathBuf::from("/canonical/lod0");
        let error = region_identity_path_with(
            path,
            |candidate| {
                if candidate == path {
                    Err(io::Error::new(io::ErrorKind::NotFound, "missing target"))
                } else {
                    Ok(canonical_parent.clone())
                }
            },
            |_| Err(io::Error::new(io::ErrorKind::TimedOut, "metadata timeout")),
        )
        .unwrap_err();

        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
    }

    #[cfg(unix)]
    #[test]
    fn region_identity_resolution_io_error_is_reported_not_missing() {
        let dir = TestDir::new();
        let directory = dir.path().join("loop");
        std::os::unix::fs::symlink("loop", &directory).unwrap();
        let stream = RegionFilesStream::new(directory);

        let error = load(&stream, Vector3i::zero(), 0).unwrap_err();

        let VoxelStreamError::Io(message) = error else {
            panic!("expected I/O error");
        };
        assert!(message.contains("resolve region path"));
        assert!(message.contains("r.0.0.0.vxr"));
    }

    #[test]
    fn separate_streams_share_one_handle_for_concurrent_saves() {
        let dir = TestDir::new();
        let directory = dir.path().join("not-created").join("voxel-data");
        let alias = dir
            .path()
            .join("not-created")
            .join("unused")
            .join("..")
            .join("voxel-data");
        let first = Arc::new(RegionFilesStream::new(directory.clone()));
        let second = Arc::new(RegionFilesStream::new(alias));
        let key = RegionKey::from_block_position(Vector3i::zero(), 0, DEFAULT_REGION_SIZE_PO2);
        let format = format_for_block(&sample_block(1), &RegionFilesLayout::default()).unwrap();

        save(&first, Vector3i::zero(), 0, &sample_block(1)).unwrap();
        let first_region = first
            .get_or_open_region(key, true, format.clone())
            .unwrap()
            .unwrap();
        let second_region = second
            .get_or_open_region(key, true, format)
            .unwrap()
            .unwrap();
        assert!(
            Arc::ptr_eq(&first_region, &second_region),
            "separate streams opened distinct handles for one normalized region path"
        );

        let start = Arc::new(Barrier::new(2));
        let first_thread = {
            let stream = first.clone();
            let start = start.clone();
            std::thread::spawn(move || {
                start.wait();
                save(&stream, Vector3i::new(1, 0, 0), 0, &sample_block(11)).unwrap();
            })
        };
        let second_thread = {
            let stream = second.clone();
            let start = start.clone();
            std::thread::spawn(move || {
                start.wait();
                save(&stream, Vector3i::new(2, 0, 0), 0, &sample_block(22)).unwrap();
            })
        };
        first_thread.join().unwrap();
        second_thread.join().unwrap();
        first.flush().unwrap();
        second.flush().unwrap();
        drop(first_region);
        drop(second_region);
        drop(first);
        drop(second);

        let reopened = RegionFilesStream::new(directory);
        for (position, expected) in [(Vector3i::new(1, 0, 0), 11), (Vector3i::new(2, 0, 0), 22)] {
            let (result, block) = load(&reopened, position, 0).unwrap();
            assert_eq!(result, LoadResult::Found);
            assert_eq!(block.get_voxel(1, 2, 3, ChannelId::Type.index()), expected);
        }
    }

    #[cfg(unix)]
    #[test]
    fn simultaneous_first_saves_through_physical_aliases_share_one_handle() {
        let dir = TestDir::new();
        let physical_directory = dir.path().join("physical");
        let first_directory = dir.path().join("first-alias").join("voxel-data");
        let second_directory = dir.path().join("second-alias").join("voxel-data");
        let first = Arc::new(RegionFilesStream::new(first_directory));
        let second = Arc::new(RegionFilesStream::new(second_directory));
        std::fs::create_dir_all(&physical_directory).unwrap();
        std::os::unix::fs::symlink(&physical_directory, dir.path().join("first-alias")).unwrap();
        std::os::unix::fs::symlink(&physical_directory, dir.path().join("second-alias")).unwrap();

        let key = RegionKey::from_block_position(Vector3i::zero(), 0, DEFAULT_REGION_SIZE_PO2);
        let start = Arc::new(Barrier::new(2));
        let first_thread = {
            let stream = first.clone();
            let start = start.clone();
            std::thread::spawn(move || {
                start.wait();
                save(&stream, Vector3i::new(1, 0, 0), 0, &sample_block(11)).unwrap();
            })
        };
        let second_thread = {
            let stream = second.clone();
            let start = start.clone();
            std::thread::spawn(move || {
                start.wait();
                save(&stream, Vector3i::new(2, 0, 0), 0, &sample_block(22)).unwrap();
            })
        };
        first_thread.join().unwrap();
        second_thread.join().unwrap();

        let first_region = first.get_cached_region(key).unwrap();
        let second_region = second.get_cached_region(key).unwrap();
        assert!(
            Arc::ptr_eq(&first_region, &second_region),
            "physical aliases opened distinct handles for one region file"
        );
        first.flush().unwrap();
        second.flush().unwrap();
        first.lock_regions().clear();
        second.lock_regions().clear();
        drop(first_region);
        drop(second_region);

        let reload_start = Arc::new(Barrier::new(2));
        let first_load = {
            let stream = first.clone();
            let start = reload_start.clone();
            std::thread::spawn(move || {
                start.wait();
                load(&stream, Vector3i::new(1, 0, 0), 0).unwrap()
            })
        };
        let second_load = {
            let stream = second.clone();
            let start = reload_start.clone();
            std::thread::spawn(move || {
                start.wait();
                load(&stream, Vector3i::new(2, 0, 0), 0).unwrap()
            })
        };
        let (first_result, first_block) = first_load.join().unwrap();
        let (second_result, second_block) = second_load.join().unwrap();
        assert_eq!(first_result, LoadResult::Found);
        assert_eq!(second_result, LoadResult::Found);
        assert_eq!(first_block.get_voxel(1, 2, 3, ChannelId::Type.index()), 11);
        assert_eq!(second_block.get_voxel(1, 2, 3, ChannelId::Type.index()), 22);
        let first_region = first.get_cached_region(key).unwrap();
        let second_region = second.get_cached_region(key).unwrap();
        assert!(
            Arc::ptr_eq(&first_region, &second_region),
            "existing physical aliases opened distinct handles for one region file"
        );
        drop(first_region);
        drop(second_region);
        drop(first);
        drop(second);

        let reopened = RegionFilesStream::new(physical_directory.join("voxel-data"));
        for (position, expected) in [(Vector3i::new(1, 0, 0), 11), (Vector3i::new(2, 0, 0), 22)] {
            let (result, block) = load(&reopened, position, 0).unwrap();
            assert_eq!(result, LoadResult::Found);
            assert_eq!(block.get_voxel(1, 2, 3, ChannelId::Type.index()), expected);
        }
    }

    #[test]
    fn current_lod0_region_is_authoritative_when_legacy_also_exists() {
        let dir = TestDir::new();
        let current_directory = dir.path().join("lod0");
        std::fs::create_dir_all(&current_directory).unwrap();
        let current_path = current_directory.join("r.0.0.0.vxr");
        let legacy_path = dir.path().join("r.0.0.0.vxr");
        let existing_position = Vector3i::new(3, 0, 0);
        let added_position = Vector3i::new(4, 0, 0);
        let format = format_for_block(&sample_block(1), &RegionFilesLayout::default()).unwrap();

        let mut legacy = RegionFile::open_with_format(&legacy_path, true, format.clone()).unwrap();
        legacy
            .save_block(existing_position, &sample_block(31), Compression::Lz4)
            .unwrap();
        legacy.flush().unwrap();
        drop(legacy);

        let mut current = RegionFile::open_with_format(&current_path, true, format).unwrap();
        current
            .save_block(existing_position, &sample_block(59), Compression::Lz4)
            .unwrap();
        current.flush().unwrap();
        drop(current);

        let stream = RegionFilesStream::new(dir.path().to_path_buf());
        let (result, loaded) = load(&stream, existing_position, 0).unwrap();
        assert_eq!(result, LoadResult::Found);
        assert_eq!(loaded.get_voxel(1, 2, 3, ChannelId::Type.index()), 59);
        save(&stream, added_position, 0, &sample_block(67)).unwrap();
        stream.flush().unwrap();
        drop(stream);

        let mut legacy = RegionFile::open(&legacy_path, false).unwrap();
        let mut legacy_block = VoxelBuffer::new(Allocator::Default);
        assert!(matches!(
            legacy.load_block(added_position, &mut legacy_block),
            Err(crate::streams::region::RegionError::BlockNotFound)
        ));
    }

    #[test]
    fn legacy_lod0_region_remains_the_read_write_target() {
        let dir = TestDir::new();
        let legacy_path = dir.path().join("r.0.0.0.vxr");
        let original_position = Vector3i::new(3, 0, 0);
        let added_position = Vector3i::new(4, 0, 0);
        let original_block = sample_block(31);
        let mut legacy = RegionFile::open_with_format(
            &legacy_path,
            true,
            format_for_block(&original_block, &RegionFilesLayout::default()).unwrap(),
        )
        .unwrap();
        legacy
            .save_block(original_position, &original_block, Compression::Lz4)
            .unwrap();
        legacy.flush().unwrap();
        drop(legacy);

        let stream = RegionFilesStream::new(dir.path().to_path_buf());
        let (result, loaded) = load(&stream, original_position, 0).unwrap();
        assert_eq!(result, LoadResult::Found);
        assert_eq!(loaded.get_voxel(1, 2, 3, ChannelId::Type.index()), 31);

        save(&stream, added_position, 0, &sample_block(47)).unwrap();
        stream.flush().unwrap();
        drop(stream);

        assert!(
            !dir.path().join("lod0/r.0.0.0.vxr").exists(),
            "writing a discovered legacy region must not create a second LOD0 file"
        );
        let reopened = RegionFilesStream::new(dir.path().to_path_buf());
        for (position, expected) in [(original_position, 31), (added_position, 47)] {
            let (result, block) = load(&reopened, position, 0).unwrap();
            assert_eq!(result, LoadResult::Found);
            assert_eq!(block.get_voxel(1, 2, 3, ChannelId::Type.index()), expected);
        }
    }

    #[test]
    fn locking_one_region_does_not_block_saving_another() {
        let dir = TestDir::new();
        std::fs::create_dir_all(dir.path().join("lod0")).unwrap();
        let stream = Arc::new(RegionFilesStream::new(dir.path().to_path_buf()));
        let first_key =
            RegionKey::from_block_position(Vector3i::zero(), 0, DEFAULT_REGION_SIZE_PO2);
        let first_region = stream
            .get_or_open_region(
                first_key,
                true,
                format_for_block(&sample_block(1), &RegionFilesLayout::default()).unwrap(),
            )
            .unwrap()
            .unwrap();
        let first_guard = first_region.lock();
        let (sender, receiver) = mpsc::channel();
        let worker = {
            let stream = stream.clone();
            std::thread::spawn(move || {
                let result = save(&stream, Vector3i::new(32, 0, 0), 0, &sample_block(2));
                sender.send(result).unwrap();
            })
        };

        let result = receiver.recv_timeout(Duration::from_secs(2));
        drop(first_guard);
        worker.join().unwrap();

        assert!(
            matches!(result, Ok(Ok(()))),
            "a different region was blocked by an unrelated region lock: {result:?}"
        );
    }

    #[test]
    fn corrupt_region_is_reported_not_missing() {
        let dir = TestDir::new();
        let lod_dir = dir.path().join("lod0");
        std::fs::create_dir_all(&lod_dir).unwrap();
        std::fs::write(lod_dir.join("r.0.0.0.vxr"), b"not a region").unwrap();
        let stream = RegionFilesStream::new(dir.path().to_path_buf());

        let error = load(&stream, Vector3i::zero(), 0).unwrap_err();

        assert!(matches!(error, VoxelStreamError::CorruptData(_)));
    }

    #[test]
    fn directory_creation_failure_is_reported() {
        let dir = TestDir::new();
        let file_path = dir.path().join("not-a-directory");
        std::fs::write(&file_path, b"file").unwrap();
        let stream = RegionFilesStream::new(file_path);

        let error = save(&stream, Vector3i::zero(), 0, &sample_block(1)).unwrap_err();

        assert!(matches!(error, VoxelStreamError::Io(_)));
    }

    #[test]
    fn flush_flushes_all_cached_regions() {
        let mut attempted = Vec::new();

        let result = flush_all([0, 1, 2], |region| {
            attempted.push(region);
            if region == 1 {
                Err("middle region failed")
            } else {
                Ok(())
            }
        });

        assert_eq!(attempted, [0, 1, 2]);
        assert_eq!(result, Err("middle region failed"));
    }
}
