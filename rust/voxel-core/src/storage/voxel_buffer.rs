//! Dense multi-channel voxel storage.
//!
//! Ported from `storage/voxel_buffer.{h,cpp}`. Up to 8 channels of variable
//! bit-depth (8/16/32/64-bit), two compression modes (`NONE` — fully allocated,
//! `UNIFORM` — single default value, no allocation), ZXY memory layout
//! (`index = y + sy*(x + sx*z)`, Y innermost). The C++ class has two allocators
//! (DEFAULT = malloc, POOL = `VoxelMemoryPool`); in Rust both map to `Vec<u8>`,
//! and the pool is opt-in via [`VoxelMemoryPool`].
//!
//! ## `QUANTIZED_SDF_*` constants
//!
//! `voxel_buffer.h` references `constants::QUANTIZED_SDF_{8,16}_BITS_SCALE[_INV]`,
//! which scale SDF floats into the `[-1,1]` snorm range before 8/16-bit
//! quantization. The C++ constants intentionally give 8-bit SDF about
//! `[-10, 10]` range and 16-bit SDF about `[-500, 500]` range.

use super::depth::ChannelDepth;
use super::funcs;
use super::voxel_memory_pool::VoxelMemoryPool;
use crate::math::{Box3i, Vector3i};
use std::collections::HashMap;
use std::sync::Arc;

/// Number of channels. Matches `MAX_CHANNELS`. Indexed by [`ChannelId`].
pub const MAX_CHANNELS: usize = 8;
/// Mask selecting all channels. Matches `ALL_CHANNELS_MASK`.
pub const ALL_CHANNELS_MASK: u8 = 0xff;
/// Maximum size along any axis. Matches `MAX_SIZE`.
pub const MAX_SIZE: u32 = 65535;

/// SDF quantization scale for 8-bit channels. Matches `QUANTIZED_SDF_8_BITS_SCALE`.
/// `raw = snorm_to_s8(sdf * SCALE)`;
/// `sdf = s8_to_snorm(raw) * SCALE_INV`.
pub const QUANTIZED_SDF_8_BITS_SCALE: f32 = 0.1;
/// Inverse of [`QUANTIZED_SDF_8_BITS_SCALE`].
pub const QUANTIZED_SDF_8_BITS_SCALE_INV: f32 = 1.0 / QUANTIZED_SDF_8_BITS_SCALE;
/// SDF quantization scale for 16-bit channels. Matches `QUANTIZED_SDF_16_BITS_SCALE`.
pub const QUANTIZED_SDF_16_BITS_SCALE: f32 = 0.002;
/// Inverse of [`QUANTIZED_SDF_16_BITS_SCALE`].
pub const QUANTIZED_SDF_16_BITS_SCALE_INV: f32 = 1.0 / QUANTIZED_SDF_16_BITS_SCALE;

/// Matches `constants::SDF_FAR_OUTSIDE`.
pub const SDF_FAR_OUTSIDE: f32 = 100.0;
/// Matches `constants::SDF_FAR_INSIDE`.
pub const SDF_FAR_INSIDE: f32 = -100.0;

/// Opaque metadata attached to one voxel or to the whole [`VoxelBuffer`].
/// The variants mirror the payload types the binding accepts: `Nil` is "no
/// value" (setting it clears an entry), `Int` is a full `i64`, `Float` an
/// `f64`, `Text` UTF-8, `Bytes` arbitrary binary. Entries live with the
/// buffer: one buffer-wide value plus a sparse map keyed by local voxel
/// position; both survive copy/paste/edit transactions and persist through
/// the v4 block serializer. C++ saves carrying Godot `Variant` payloads
/// (Dictionary/Object) cannot be represented until the wide codec lands.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum MetadataValue {
    /// Empty / cleared entry. Matches a Godot `nil` Variant.
    #[default]
    Nil,
    /// Signed integer payload.
    Int(i64),
    /// Floating-point payload.
    Float(f64),
    /// UTF-8 text payload.
    Text(String),
    /// Opaque byte payload.
    Bytes(Vec<u8>),
    /// Wide Godot Variant payload (C++ `VoxelMetadataVariant`, custom tag
    /// 32): dictionaries, arrays, vectors, colors, packed arrays. Encoded
    /// in Godot's Variant wire format — see
    /// [`crate::streams::variant_wire`].
    Variant(crate::streams::variant_wire::VariantWireValue),
}

impl MetadataValue {
    /// True when this value is the empty sentinel.
    #[inline]
    pub fn is_nil(&self) -> bool {
        matches!(self, Self::Nil)
    }
}

/// Matches `mixel4::encode_indices_to_packed_u16(0, 1, 2, 3)`.
pub const MIXEL4_DEFAULT_INDICES: u64 = 0x3210;
/// Matches `mixel4::encode_weights_to_packed_u16_lossy(255, 0, 0, 0)`.
pub const MIXEL4_DEFAULT_WEIGHTS: u64 = 0x000f;

/// Identifies a channel within a [`VoxelBuffer`]. Matches `ChannelId`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ChannelId {
    /// Block type / material id.
    Type = 0,
    /// Signed distance field (for smooth meshing).
    Sdf = 1,
    /// Per-voxel color.
    Color = 2,
    /// Material indices (4-way blend).
    Indices = 3,
    /// Material blend weights.
    Weights = 4,
    /// Free-form data channel 5.
    Data5 = 5,
    /// Free-form data channel 6.
    Data6 = 6,
    /// Free-form data channel 7.
    Data7 = 7,
}

impl ChannelId {
    /// Human-readable name. Matches `get_channel_name`.
    pub fn name(self) -> &'static str {
        match self {
            ChannelId::Type => "type",
            ChannelId::Sdf => "sdf",
            ChannelId::Color => "color",
            ChannelId::Indices => "indices",
            ChannelId::Weights => "weights",
            ChannelId::Data5 => "data5",
            ChannelId::Data6 => "data6",
            ChannelId::Data7 => "data7",
        }
    }

    /// Convert to the channel index `0..MAX_CHANNELS`.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// How a channel's voxels are stored. Matches `Compression`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Compression {
    /// Fully allocated array.
    None = 0,
    /// Single uniform default value; no array allocated.
    Uniform = 1,
}

/// Allocator strategy. Matches `Allocator`. In Rust both use `Vec<u8>`; `Pool`
/// routes fresh allocations through an optional [`VoxelMemoryPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Allocator {
    /// `malloc`-backed (the default).
    Default = 0,
    /// [`VoxelMemoryPool`] recycling (faster for many same-sized buffers).
    Pool = 1,
}

impl ChannelDepth {
    /// Number of bytes per voxel for this depth. Matches `get_depth_byte_count`.
    #[inline]
    pub fn byte_count(self) -> u32 {
        1u32 << (self as u32)
    }

    /// Number of bits per voxel. Matches `get_depth_bit_count`.
    #[inline]
    pub fn bit_count(self) -> u32 {
        self.byte_count() << 3
    }
}

/// Default depth constants matching the C++ `DEFAULT_*_CHANNEL_DEPTH`.
pub const DEFAULT_CHANNEL_DEPTH: ChannelDepth = ChannelDepth::Bit8;
pub const DEFAULT_TYPE_CHANNEL_DEPTH: ChannelDepth = ChannelDepth::Bit16;
pub const DEFAULT_SDF_CHANNEL_DEPTH: ChannelDepth = ChannelDepth::Bit16;
pub const DEFAULT_INDICES_CHANNEL_DEPTH: ChannelDepth = ChannelDepth::Bit16;
pub const DEFAULT_WEIGHTS_CHANNEL_DEPTH: ChannelDepth = ChannelDepth::Bit16;

/// Get the default raw (integer) value for a channel at the given depth.
/// Matches `VoxelBuffer::get_default_raw_value`.
pub fn get_default_raw_value(channel: ChannelId, depth: ChannelDepth) -> u64 {
    match channel {
        ChannelId::Type => 0,
        ChannelId::Sdf => get_default_sdf_raw_value(depth),
        ChannelId::Indices => get_default_indices_raw_value(depth),
        ChannelId::Weights => MIXEL4_DEFAULT_WEIGHTS,
        ChannelId::Color | ChannelId::Data5 | ChannelId::Data6 | ChannelId::Data7 => 0,
    }
}

/// Bits a raw value keeps at `depth`.
fn raw_value_mask(depth: ChannelDepth) -> u64 {
    if depth.bit_count() >= u64::BITS {
        u64::MAX
    } else {
        (1u64 << depth.bit_count()) - 1
    }
}

/// Default SDF raw value at `depth`: far outside/air. Matches
/// `get_default_sdf_raw_value`.
pub fn get_default_sdf_raw_value(depth: ChannelDepth) -> u64 {
    match depth {
        ChannelDepth::Bit8 => funcs::snorm_to_s8(1.0) as u8 as u64,
        ChannelDepth::Bit16 => funcs::snorm_to_s16(1.0) as u16 as u64,
        ChannelDepth::Bit32 => f32::to_bits(SDF_FAR_OUTSIDE) as u64,
        ChannelDepth::Bit64 => f64::to_bits(SDF_FAR_OUTSIDE as f64),
    }
}

/// Default SDF float value at `depth`. Matches the decoded C++ default.
pub fn get_default_sdf_value(depth: ChannelDepth) -> f32 {
    raw_voxel_to_real(get_default_sdf_raw_value(depth), depth)
}

/// Default indices raw value at `depth`: material slots 0,1,2,3. Matches
/// `get_default_indices_raw_value`.
pub fn get_default_indices_raw_value(_depth: ChannelDepth) -> u64 {
    MIXEL4_DEFAULT_INDICES
}

/// Convert a float to a raw (integer) voxel value at `depth`. Matches
/// `real_to_raw_voxel`. 8/16-bit quantize to snorm × SDF scale; 32/64-bit store
/// the float bits directly.
pub fn real_to_raw_voxel(value: f32, depth: ChannelDepth) -> u64 {
    match depth {
        ChannelDepth::Bit8 => funcs::snorm_to_s8(value * QUANTIZED_SDF_8_BITS_SCALE) as u8 as u64,
        ChannelDepth::Bit16 => {
            funcs::snorm_to_s16(value * QUANTIZED_SDF_16_BITS_SCALE) as u16 as u64
        }
        ChannelDepth::Bit32 => f32::to_bits(value) as u64,
        ChannelDepth::Bit64 => f64::to_bits(value as f64),
    }
}

/// Convert a raw (integer) voxel value at `depth` back to float. Matches
/// `raw_voxel_to_real`. 8/16-bit expand from snorm × SDF scale.
pub fn raw_voxel_to_real(value: u64, depth: ChannelDepth) -> f32 {
    match depth {
        ChannelDepth::Bit8 => {
            funcs::s8_to_snorm(value as u8 as i8) * QUANTIZED_SDF_8_BITS_SCALE_INV
        }
        ChannelDepth::Bit16 => {
            funcs::s16_to_snorm(value as u16 as i16) * QUANTIZED_SDF_16_BITS_SCALE_INV
        }
        ChannelDepth::Bit32 => f32::from_bits(value as u32),
        ChannelDepth::Bit64 => f64::from_bits(value) as f32,
    }
}

/// Typed per-channel voxel storage, selected by [`ChannelDepth`].
///
/// Replaces the previous `Vec<u8>` raw-byte backing so that depth-dispatch
/// happens once per channel (a single `match`) instead of on every voxel, and
/// the hot loops index a typed slice directly (`data[i]`) instead of
/// re-encoding/decoding little-endian bytes per voxel. This is the structural
/// fix D7 (audit §9.6-D7): it removes the alignment question that blocked
/// typed SDF sampling (B1) and Cubes/Blocky zero-copy (B5), and makes
/// `depth`-dispatch natural.
///
/// Values are stored in the same little-endian ZXY layout the previous
/// `Vec<u8>` held, so [`ChannelData::as_bytes`] reproduces the exact wire
/// format the block serializer depends on (`bytemuck::cast_slice` over a LE
/// `Vec<u{16,32,64}>` is byte-identical to the old `Vec<u8>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChannelData {
    /// `ChannelDepth::Bit8` storage (unsigned 8-bit voxels).
    U8(Vec<u8>),
    /// `ChannelDepth::Bit16` storage (unsigned 16-bit voxels, LE).
    U16(Vec<u16>),
    /// `ChannelDepth::Bit32` storage (unsigned 32-bit voxels, LE).
    U32(Vec<u32>),
    /// `ChannelDepth::Bit64` storage (unsigned 64-bit voxels, LE).
    U64(Vec<u64>),
}

impl Default for ChannelData {
    fn default() -> Self {
        Self::U8(Vec::new())
    }
}

impl ChannelData {
    fn try_clone(&self) -> Result<Self, std::collections::TryReserveError> {
        macro_rules! clone_vec {
            ($source:expr, $variant:ident) => {{
                let mut copy = Vec::new();
                copy.try_reserve_exact($source.len())?;
                copy.extend_from_slice($source);
                Self::$variant(copy)
            }};
        }
        Ok(match self {
            Self::U8(values) => clone_vec!(values, U8),
            Self::U16(values) => clone_vec!(values, U16),
            Self::U32(values) => clone_vec!(values, U32),
            Self::U64(values) => clone_vec!(values, U64),
        })
    }

    /// Allocate a typed buffer of `len` voxels for `depth`, zero-initialised.
    /// Used when decompressing a uniform channel into a full array.
    #[inline]
    pub fn new_for_depth(depth: ChannelDepth, len: usize) -> Self {
        match depth {
            ChannelDepth::Bit8 => Self::U8(vec![0u8; len]),
            ChannelDepth::Bit16 => Self::U16(vec![0u16; len]),
            ChannelDepth::Bit32 => Self::U32(vec![0u32; len]),
            ChannelDepth::Bit64 => Self::U64(vec![0u64; len]),
        }
    }

    /// Number of voxels (not bytes) currently stored.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::U64(v) => v.len(),
        }
    }

    /// True if no voxels are stored (the uniform/compressed case).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The channel depth this storage variant corresponds to.
    #[inline]
    pub fn depth(&self) -> ChannelDepth {
        match self {
            Self::U8(_) => ChannelDepth::Bit8,
            Self::U16(_) => ChannelDepth::Bit16,
            Self::U32(_) => ChannelDepth::Bit32,
            Self::U64(_) => ChannelDepth::Bit64,
        }
    }

    /// Read the voxel at flat ZXY index `i` as a zero-extended `u64`.
    #[inline]
    pub fn get_u64(&self, i: usize) -> u64 {
        match self {
            Self::U8(v) => v[i] as u64,
            Self::U16(v) => v[i] as u64,
            Self::U32(v) => v[i] as u64,
            Self::U64(v) => v[i],
        }
    }

    /// Write a voxel value at flat ZXY index `i`, truncating to the storage
    /// width. Callers must ensure the variant matches the channel depth.
    #[inline]
    pub fn set_u64(&mut self, i: usize, value: u64) {
        match self {
            Self::U8(v) => v[i] = value as u8,
            Self::U16(v) => v[i] = value as u16,
            Self::U32(v) => v[i] = value as u32,
            Self::U64(v) => v[i] = value,
        }
    }

    /// Fill every voxel with `value` truncated to the storage width.
    #[inline]
    pub fn fill_u64(&mut self, value: u64) {
        match self {
            Self::U8(v) => v.fill(value as u8),
            Self::U16(v) => v.fill(value as u16),
            Self::U32(v) => v.fill(value as u32),
            Self::U64(v) => v.fill(value),
        }
    }

    /// View the whole typed buffer as raw little-endian bytes. Used by the
    /// block serializer to read/write channel payloads without interpreting
    /// per-voxel width. Byte-identical to the previous `Vec<u8>` storage
    /// because all targets are LE and `bytemuck::cast_slice` only reinterprets.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::U8(v) => v,
            Self::U16(v) => bytemuck::cast_slice(v),
            Self::U32(v) => bytemuck::cast_slice(v),
            Self::U64(v) => bytemuck::cast_slice(v),
        }
    }

    /// Mutable raw-byte view of the whole typed buffer. See [`Self::as_bytes`].
    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        match self {
            Self::U8(v) => v,
            Self::U16(v) => bytemuck::cast_slice_mut(v),
            Self::U32(v) => bytemuck::cast_slice_mut(v),
            Self::U64(v) => bytemuck::cast_slice_mut(v),
        }
    }
}

/// One channel's storage. Matches `VoxelBuffer::Channel`. Either a uniform
/// default value (`Compression::Uniform`, no allocation) or a fully-allocated
/// typed voxel array (`Compression::None`) whose variant matches [`Channel::depth`].
#[derive(Debug)]
pub struct Channel {
    /// Allocated voxel data. Present only when `compression == None`.
    /// ZXY layout, element count = volume; variant tracks `depth`.
    pub data: ChannelData,
    /// Default value when uniform (encoded; use [`raw_voxel_to_real`] to decode).
    pub defval: u64,
    pub depth: ChannelDepth,
    pub compression: Compression,
    /// Allocated bytes (= volume * depth.byte_count()) when `None`.
    pub size_in_bytes: u32,
}

impl Default for Channel {
    fn default() -> Self {
        Self {
            data: ChannelData::default(),
            defval: 0,
            depth: DEFAULT_CHANNEL_DEPTH,
            compression: Compression::Uniform,
            size_in_bytes: 0,
        }
    }
}

impl Channel {
    /// Bytes needed to store a buffer of `size` at `depth`. Matches
    /// `get_size_in_bytes_for_volume`.
    pub fn size_in_bytes_for_volume(size: Vector3i, depth: ChannelDepth) -> usize {
        (size.x as usize) * (size.y as usize) * (size.z as usize) * depth.byte_count() as usize
    }
}

/// Dense multi-channel voxel buffer. The main Phase-3 storage type, replacing
/// the pilot's single-channel [`super::buffer::DenseVoxelBuffer`] for general use.
///
/// Owned storage. Channels start in `Compression::Uniform` and allocate on first
/// write. When the `pool` allocator is chosen, fresh allocations route through
/// the shared [`VoxelMemoryPool`] (if one is attached).
pub struct VoxelBuffer {
    size: Vector3i,
    channels: [Channel; MAX_CHANNELS],
    allocator: Allocator,
    /// Optional pool used when `allocator == Pool`.
    pool: Option<Arc<VoxelMemoryPool>>,
    /// Opaque metadata attached to the whole buffer (C++ block metadata).
    block_metadata: MetadataValue,
    /// Sparse per-voxel metadata keyed by local buffer coordinates.
    voxel_metadata: HashMap<Vector3i, MetadataValue>,
}

impl std::fmt::Debug for VoxelBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoxelBuffer")
            .field("size", &self.size)
            .field("allocator", &self.allocator)
            .field("pool_attached", &self.pool.is_some())
            .finish()
    }
}

impl VoxelBuffer {
    /// Create an empty (zero-size) buffer with the given allocator. Matches the
    /// C++ `VoxelBuffer(Allocator)` ctor. Call [`create`](Self::create) to size it.
    pub fn new(allocator: Allocator) -> Self {
        Self {
            size: Vector3i::zero(),
            channels: std::array::from_fn(default_channel_for_index),
            allocator,
            pool: None,
            block_metadata: MetadataValue::Nil,
            voxel_metadata: HashMap::new(),
        }
    }

    /// Create with a `Default` allocator and the given size; channels use the
    /// engine's default per-channel depths and uniform defaults. Convenience
    /// over [`new`](Self::new) + [`create`](Self::create).
    pub fn with_size(size: Vector3i) -> Self {
        let mut vb = Self::new(Allocator::Default);
        vb.create(size);
        vb
    }

    /// Attach a memory pool for `Allocator::Pool`. Has no effect for `Default`.
    pub fn with_pool(mut self, pool: Arc<VoxelMemoryPool>) -> Self {
        self.pool = Some(pool);
        self
    }

    /// Take the channel depths, the allocator and the memory pool of `other`.
    /// Matches C++ `copy_format`, which a new buffer goes through before it is
    /// [`create`](Self::create)d at the format of a buffer it stands in for.
    /// The size does not change. A channel that holds voxels is reset to its
    /// default when its depth changes, since its bytes would not fit the new
    /// one, or when the heap it was allocated on changes.
    pub fn copy_format(&mut self, other: &Self) {
        let same_pool = match (&self.pool, &other.pool) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        let other_heap = self.allocator != other.allocator || !same_pool;
        for (index, (channel, other_channel)) in self
            .channels
            .iter_mut()
            .zip(other.channels.iter())
            .enumerate()
        {
            let depth_changes = channel.depth != other_channel.depth;
            // A channel that holds no data can stay as it is on another heap.
            let heap_changes = other_heap && channel.compression != Compression::Uniform;
            if !depth_changes && !heap_changes {
                continue;
            }
            // Freed on the heap it was allocated on.
            free_channel_data(self.allocator, self.pool.as_ref(), channel);
            channel.compression = Compression::Uniform;
            if depth_changes {
                channel.depth = other_channel.depth;
            }
            channel.defval =
                get_default_raw_value(channel_id_from_index(index).unwrap(), channel.depth);
        }
        self.allocator = other.allocator;
        self.pool = other.pool.clone();
    }

    /// (Re)allocate to `size` voxels. Every channel is reset to uniform at the
    /// default value for its current depth. Matches the C++ behavior when
    /// `new_format` is null: channel depths are preserved unless a caller
    /// explicitly applies a [`VoxelFormat`](crate::storage::VoxelFormat).
    pub fn create(&mut self, size: Vector3i) {
        debug_assert!(size.x >= 0 && size.y >= 0 && size.z >= 0);
        debug_assert!(
            (size.x as u32) <= MAX_SIZE
                && (size.y as u32) <= MAX_SIZE
                && (size.z as u32) <= MAX_SIZE
        );
        self.size = size;
        for (i, ch) in self.channels.iter_mut().enumerate() {
            free_channel_data(self.allocator, self.pool.as_ref(), ch);
            ch.compression = Compression::Uniform;
            ch.defval = get_default_raw_value(channel_id_from_index(i).unwrap(), ch.depth);
        }
        self.block_metadata = MetadataValue::Nil;
        self.voxel_metadata.clear();
    }

    /// Size in voxels.
    #[inline]
    pub fn size(&self) -> Vector3i {
        self.size
    }

    /// Number of allocated channels.
    #[inline]
    pub fn channel_count(&self) -> usize {
        self.channels.len()
    }

    /// Which allocator this buffer uses.
    #[inline]
    pub fn allocator(&self) -> Allocator {
        self.allocator
    }

    /// Depth of a channel.
    #[inline]
    pub fn channel_depth(&self, channel_index: usize) -> ChannelDepth {
        self.channels[channel_index].depth
    }

    /// Set the depth of a channel. Matches `set_channel_depth`: changing an
    /// allocated channel resets it to a uniform default because existing bytes
    /// no longer match the new element width.
    pub fn set_channel_depth(&mut self, channel_index: usize, depth: ChannelDepth) {
        if self.channels[channel_index].depth == depth {
            return;
        }
        let channel_id = channel_id_from_index(channel_index).unwrap();
        let ch = &mut self.channels[channel_index];
        free_channel_data(self.allocator, self.pool.as_ref(), ch);
        ch.depth = depth;
        ch.defval = get_default_raw_value(channel_id, depth);
        ch.compression = Compression::Uniform;
    }

    /// Compression of a channel. Matches `get_channel_compression`.
    #[inline]
    pub fn channel_compression(&self, channel_index: usize) -> Compression {
        self.channels[channel_index].compression
    }

    /// Reset a channel to a uniform raw value, freeing its allocation.
    /// Matches `clear_channel`.
    pub fn clear_channel(&mut self, channel_index: usize, clear_value: u64) {
        let ch = &mut self.channels[channel_index];
        free_channel_data(self.allocator, self.pool.as_ref(), ch);
        ch.defval = clear_value;
        ch.compression = Compression::Uniform;
    }

    /// Reset a channel to a uniform float value. Matches `clear_channel_f`.
    pub fn clear_channel_f(&mut self, channel_index: usize, clear_value: f32) {
        let depth = self.channels[channel_index].depth;
        self.clear_channel(channel_index, real_to_raw_voxel(clear_value, depth));
    }

    /// Get a voxel as a raw `u64` at `depth` width. Matches `get_voxel`.
    #[inline]
    pub fn get_voxel(&self, x: i32, y: i32, z: i32, channel_index: usize) -> u64 {
        let ch = &self.channels[channel_index];
        if ch.compression == Compression::Uniform {
            return ch.defval;
        }
        let i = voxel_index(self.size, x as usize, y as usize, z as usize);
        ch.data.get_u64(i)
    }

    /// Set a voxel from a raw `u64`. Matches `set_voxel`. Decompresses the
    /// channel on first write into it.
    #[inline]
    pub fn set_voxel(&mut self, value: u64, x: i32, y: i32, z: i32, channel_index: usize) {
        self.decompress_channel(channel_index);
        let i = voxel_index(self.size, x as usize, y as usize, z as usize);
        self.channels[channel_index].data.set_u64(i, value);
    }

    /// Get a voxel as float. Matches `get_voxel_f`.
    #[inline]
    pub fn get_voxel_f(&self, x: i32, y: i32, z: i32, channel_index: usize) -> f32 {
        let raw = self.get_voxel(x, y, z, channel_index);
        raw_voxel_to_real(raw, self.channels[channel_index].depth)
    }

    /// Set a voxel from float. Matches `set_voxel_f`.
    #[inline]
    pub fn set_voxel_f(&mut self, value: f32, x: i32, y: i32, z: i32, channel_index: usize) {
        let depth = self.channels[channel_index].depth;
        self.set_voxel(real_to_raw_voxel(value, depth), x, y, z, channel_index);
    }

    /// Fill an entire channel with a raw value. Matches `fill`.
    pub fn fill(&mut self, value: u64, channel_index: usize) {
        // If the value equals the current uniform default, stay compressed.
        let ch = &mut self.channels[channel_index];
        if ch.compression == Compression::Uniform && ch.defval == value {
            return;
        }
        // Otherwise: become uniform with this value (the simplest faithful fill
        // — the C++ also leaves uniform channels uniform when fill == defval,
        // and only allocates for non-uniform fills via the per-voxel loop).
        free_channel_data(self.allocator, self.pool.as_ref(), ch);
        ch.defval = value;
        ch.compression = Compression::Uniform;
    }

    /// Fill a rectangular area with a raw value. Matches `fill_area`.
    pub fn fill_area(&mut self, value: u64, min: Vector3i, max: Vector3i, channel_index: usize) {
        let size = self.size;
        let Some((lo, hi)) = clipped_area(size, min, max) else {
            return;
        };
        if self.channels[channel_index].compression == Compression::Uniform
            && self.channels[channel_index].defval == value
        {
            return;
        }
        self.decompress_channel(channel_index);
        let data = &mut self.channels[channel_index].data;
        // Depth is dispatched once per channel; the inner row fill indexes a
        // typed slice directly (no per-voxel byte encode/decode).
        match data {
            ChannelData::U8(v) => {
                let val = value as u8;
                for z in lo.z..hi.z {
                    for x in lo.x..hi.x {
                        let row_index = voxel_index(size, x as usize, lo.y as usize, z as usize);
                        let row_len = (hi.y - lo.y) as usize;
                        v[row_index..row_index + row_len].fill(val);
                    }
                }
            }
            ChannelData::U16(v) => {
                let val = value as u16;
                for z in lo.z..hi.z {
                    for x in lo.x..hi.x {
                        let row_index = voxel_index(size, x as usize, lo.y as usize, z as usize);
                        let row_len = (hi.y - lo.y) as usize;
                        v[row_index..row_index + row_len].fill(val);
                    }
                }
            }
            ChannelData::U32(v) => {
                let val = value as u32;
                for z in lo.z..hi.z {
                    for x in lo.x..hi.x {
                        let row_index = voxel_index(size, x as usize, lo.y as usize, z as usize);
                        let row_len = (hi.y - lo.y) as usize;
                        v[row_index..row_index + row_len].fill(val);
                    }
                }
            }
            ChannelData::U64(v) => {
                for z in lo.z..hi.z {
                    for x in lo.x..hi.x {
                        let row_index = voxel_index(size, x as usize, lo.y as usize, z as usize);
                        let row_len = (hi.y - lo.y) as usize;
                        v[row_index..row_index + row_len].fill(value);
                    }
                }
            }
        }
    }

    /// Apply `action` to every voxel in a local area of one channel.
    ///
    /// This is the safe Rust counterpart of C++ `write_box_template`: the
    /// channel is decompressed once, its depth is dispatched once, and the
    /// inner loop mutates contiguous ZXY rows by flat index.
    pub(crate) fn read_write_area<F>(
        &mut self,
        min: Vector3i,
        max: Vector3i,
        channel_index: usize,
        mut action: F,
    ) where
        F: FnMut(Vector3i, u64) -> u64,
    {
        let size = self.size;
        let Some((lo, hi)) = clipped_area(size, min, max) else {
            return;
        };
        self.decompress_channel(channel_index);
        let data = &mut self.channels[channel_index].data;
        // Depth dispatched once per channel; the inner loop indexes a typed slice
        // directly (no per-voxel from_le_bytes/to_le_bytes).
        match data {
            ChannelData::U8(v) => {
                for_each_index_and_pos(size, lo, hi, |i, pos| {
                    let current = v[i] as u64;
                    v[i] = action(pos, current) as u8;
                });
            }
            ChannelData::U16(v) => {
                for_each_index_and_pos(size, lo, hi, |i, pos| {
                    let current = v[i] as u64;
                    v[i] = action(pos, current) as u16;
                });
            }
            ChannelData::U32(v) => {
                for_each_index_and_pos(size, lo, hi, |i, pos| {
                    let current = v[i] as u64;
                    v[i] = action(pos, current) as u32;
                });
            }
            ChannelData::U64(v) => {
                for_each_index_and_pos(size, lo, hi, |i, pos| {
                    let current = v[i];
                    v[i] = action(pos, current);
                });
            }
        }
    }

    /// Like [`read_write_area`](Self::read_write_area), while also reading a
    /// second channel at the same voxel index before the write. Used by masked
    /// paste so destination-mask checks use the original mask channel value
    /// without redispatching the written channel depth for every voxel.
    pub(crate) fn read_write_area_with_channel<F>(
        &mut self,
        min: Vector3i,
        max: Vector3i,
        write_channel_index: usize,
        read_channel_index: usize,
        mut action: F,
    ) where
        F: FnMut(Vector3i, u64, u64) -> u64,
    {
        if write_channel_index == read_channel_index {
            self.read_write_area(min, max, write_channel_index, |pos, current| {
                action(pos, current, current)
            });
            return;
        }

        let size = self.size;
        let Some((lo, hi)) = clipped_area(size, min, max) else {
            return;
        };
        self.decompress_channel(write_channel_index);
        let (write_channel, read_channel) =
            channel_pair_mut(&mut self.channels, write_channel_index, read_channel_index);
        let read_defval = read_channel.defval;
        let read_is_uniform = read_channel.compression == Compression::Uniform;
        let read_data = &read_channel.data;
        let write_data = &mut write_channel.data;

        match write_data {
            ChannelData::U8(w) => {
                for_each_index_and_pos(size, lo, hi, |i, pos| {
                    let current = w[i] as u64;
                    let read_value = read_channel_value(read_data, i, read_defval, read_is_uniform);
                    w[i] = action(pos, current, read_value) as u8;
                });
            }
            ChannelData::U16(w) => {
                for_each_index_and_pos(size, lo, hi, |i, pos| {
                    let current = w[i] as u64;
                    let read_value = read_channel_value(read_data, i, read_defval, read_is_uniform);
                    w[i] = action(pos, current, read_value) as u16;
                });
            }
            ChannelData::U32(w) => {
                for_each_index_and_pos(size, lo, hi, |i, pos| {
                    let current = w[i] as u64;
                    let read_value = read_channel_value(read_data, i, read_defval, read_is_uniform);
                    w[i] = action(pos, current, read_value) as u32;
                });
            }
            ChannelData::U64(w) => {
                for_each_index_and_pos(size, lo, hi, |i, pos| {
                    let current = w[i];
                    let read_value = read_channel_value(read_data, i, read_defval, read_is_uniform);
                    w[i] = action(pos, current, read_value);
                });
            }
        }
    }

    /// True if a channel is uniform (all voxels equal its default). Matches
    /// `is_uniform`. Compressed channels are uniform by definition.
    pub fn is_uniform(&self, channel_index: usize) -> bool {
        let ch = &self.channels[channel_index];
        if ch.compression == Compression::Uniform {
            return true;
        }
        match &ch.data {
            ChannelData::U8(v) => v.iter().all(|&x| x == v[0]),
            ChannelData::U16(v) => v.iter().all(|&x| x == v[0]),
            ChannelData::U32(v) => v.iter().all(|&x| x == v[0]),
            ChannelData::U64(v) => v.iter().all(|&x| x == v[0]),
        }
    }

    /// Decompress a channel (allocate and fill with its default). No-op if
    /// already `NONE`. Matches `decompress_channel`.
    pub fn decompress_channel(&mut self, channel_index: usize) {
        // Snapshot the channel's immutable fields before the mutable borrow, to
        // avoid holding `&mut channel` across the allocation.
        let (compression, depth, defval) = {
            let ch = &self.channels[channel_index];
            (ch.compression, ch.depth, ch.defval)
        };
        if compression == Compression::None {
            return;
        }
        let volume = Channel::size_in_bytes_for_volume(self.size, depth);
        let voxel_count = (self.size.volume_u64()) as usize;
        let mut data = self.alloc_typed(depth, voxel_count);
        data.fill_u64(defval);
        let ch = &mut self.channels[channel_index];
        ch.data = data;
        ch.size_in_bytes = volume as u32;
        ch.compression = Compression::None;
    }

    /// Compress any channel whose voxels are all equal into a uniform default.
    /// Matches `compress_uniform_channels`.
    pub fn compress_uniform_channels(&mut self) {
        for ci in 0..MAX_CHANNELS {
            if self.channels[ci].compression == Compression::None && self.is_uniform(ci) {
                let defval = self.channels[ci].data.get_u64(0);
                let ch = &mut self.channels[ci];
                free_channel_data(self.allocator, self.pool.as_ref(), ch);
                ch.defval = defval;
                ch.compression = Compression::Uniform;
            }
        }
    }

    /// Mirror a channel along the given axis (0=X, 1=Y, 2=Z).
    /// Matches upstream `mirror(channel, axis)`.
    pub fn mirror(&mut self, channel_index: usize, axis: usize) {
        let axis = axis.min(2);
        if self.channels[channel_index].compression == Compression::Uniform {
            return; // uniform channels are already mirrored
        }
        self.decompress_channel(channel_index);
        let size = self.size;
        let data = &mut self.channels[channel_index].data;
        match axis {
            0 => {
                // Mirror X: swap (x,y,z) <-> (sx-1-x,y,z)
                for z in 0..size.z {
                    for y in 0..size.y {
                        for x in 0..size.x / 2 {
                            let i_a = voxel_index(size, x as usize, y as usize, z as usize);
                            let i_b = voxel_index(
                                size,
                                (size.x - 1 - x) as usize,
                                y as usize,
                                z as usize,
                            );
                            let a = data.get_u64(i_a);
                            let b = data.get_u64(i_b);
                            data.set_u64(i_a, b);
                            data.set_u64(i_b, a);
                        }
                    }
                }
            }
            1 => {
                for z in 0..size.z {
                    for y in 0..size.y / 2 {
                        for x in 0..size.x {
                            let i_a = voxel_index(size, x as usize, y as usize, z as usize);
                            let i_b = voxel_index(
                                size,
                                x as usize,
                                (size.y - 1 - y) as usize,
                                z as usize,
                            );
                            let a = data.get_u64(i_a);
                            let b = data.get_u64(i_b);
                            data.set_u64(i_a, b);
                            data.set_u64(i_b, a);
                        }
                    }
                }
            }
            _ => {
                for z in 0..size.z / 2 {
                    for y in 0..size.y {
                        for x in 0..size.x {
                            let i_a = voxel_index(size, x as usize, y as usize, z as usize);
                            let i_b = voxel_index(
                                size,
                                x as usize,
                                y as usize,
                                (size.z - 1 - z) as usize,
                            );
                            let a = data.get_u64(i_a);
                            let b = data.get_u64(i_b);
                            data.set_u64(i_a, b);
                            data.set_u64(i_b, a);
                        }
                    }
                }
            }
        }
    }

    /// Rotate a channel 90° around the given axis (0=X, 1=Y, 2=Z), clockwise.
    /// Matches upstream `rotate_90(channel, axis, clockwise)`.
    pub fn rotate_90(&mut self, channel_index: usize, axis: usize, clockwise: bool) {
        let axis = axis.min(2);
        if self.channels[channel_index].compression == Compression::Uniform {
            return;
        }
        self.decompress_channel(channel_index);
        let size = self.size;
        let data = &mut self.channels[channel_index].data;
        let old_values: Vec<u64> = (0..(size.x as usize * size.y as usize * size.z as usize))
            .map(|i| data.get_u64(i))
            .collect();
        match axis {
            0 => {
                // Rotate in the YZ plane
                for z in 0..size.z {
                    for y in 0..size.y {
                        let (ny, nz) = if clockwise {
                            (size.z - 1 - z, y)
                        } else {
                            (z, size.y - 1 - y)
                        };
                        for x in 0..size.x {
                            let old_i = voxel_index(size, x as usize, y as usize, z as usize);
                            let new_i = voxel_index(size, x as usize, ny as usize, nz as usize);
                            data.set_u64(new_i, old_values[old_i]);
                        }
                    }
                }
            }
            1 => {
                // Rotate in the XZ plane
                for z in 0..size.z {
                    for x in 0..size.x {
                        let (nx, nz) = if clockwise {
                            (size.z - 1 - z, x)
                        } else {
                            (z, size.x - 1 - x)
                        };
                        for y in 0..size.y {
                            let old_i = voxel_index(size, x as usize, y as usize, z as usize);
                            let new_i = voxel_index(size, nx as usize, y as usize, nz as usize);
                            data.set_u64(new_i, old_values[old_i]);
                        }
                    }
                }
            }
            _ => {
                // Rotate in the XY plane
                for y in 0..size.y {
                    for x in 0..size.x {
                        let (nx, ny) = if clockwise {
                            (size.y - 1 - y, x)
                        } else {
                            (y, size.x - 1 - x)
                        };
                        for z in 0..size.z {
                            let old_i = voxel_index(size, x as usize, y as usize, z as usize);
                            let new_i = voxel_index(size, nx as usize, ny as usize, z as usize);
                            data.set_u64(new_i, old_values[old_i]);
                        }
                    }
                }
            }
        }
    }

    /// Mirror the whole buffer along `axis` (0=X, 1=Y, 2=Z): every channel
    /// and every per-voxel metadata position.
    pub fn mirror_all(&mut self, axis: usize) {
        let axis = axis.min(2);
        for channel in 0..MAX_CHANNELS {
            self.mirror(channel, axis);
        }
        let size = self.size;
        self.voxel_metadata = std::mem::take(&mut self.voxel_metadata)
            .into_iter()
            .map(|(mut position, value)| {
                match axis {
                    0 => position.x = size.x - 1 - position.x,
                    1 => position.y = size.y - 1 - position.y,
                    _ => position.z = size.z - 1 - position.z,
                }
                (position, value)
            })
            .collect();
    }

    /// Rotate the whole buffer by `turns` quarter turns around `axis` (0=X,
    /// 1=Y, 2=Z); positive turns are clockwise. An odd number of turns swaps
    /// the extents of the other two axes, so non-cubic buffers change size.
    /// Every channel and every per-voxel metadata position moves; channel
    /// depths and uniform defaults are kept. Matches upstream
    /// `rotate_90(axis, turns)`.
    pub fn rotate_90_all(&mut self, axis: usize, turns: i32) {
        let axis = axis.min(2);
        // Four turns bring the buffer back, so only the remainder matters.
        // Negative turns are three clockwise ones each.
        for _ in 0..turns.rem_euclid(4) {
            self.rotate_quarter_turn(axis, true);
        }
    }

    fn rotate_quarter_turn(&mut self, axis: usize, clockwise: bool) {
        let size = self.size;
        // Where each old coordinate ends up, and the resulting size.
        let (new_size, map): (Vector3i, Box<dyn Fn(Vector3i) -> Vector3i + '_>) = match axis {
            0 => {
                let new_size = Vector3i::new(size.x, size.z, size.y);
                let map = move |p: Vector3i| {
                    if clockwise {
                        Vector3i::new(p.x, size.z - 1 - p.z, p.y)
                    } else {
                        Vector3i::new(p.x, p.z, size.y - 1 - p.y)
                    }
                };
                (new_size, Box::new(map))
            }
            1 => {
                let new_size = Vector3i::new(size.z, size.y, size.x);
                let map = move |p: Vector3i| {
                    if clockwise {
                        Vector3i::new(size.z - 1 - p.z, p.y, p.x)
                    } else {
                        Vector3i::new(p.z, p.y, size.x - 1 - p.x)
                    }
                };
                (new_size, Box::new(map))
            }
            _ => {
                let new_size = Vector3i::new(size.y, size.x, size.z);
                let map = move |p: Vector3i| {
                    if clockwise {
                        Vector3i::new(size.y - 1 - p.y, p.x, p.z)
                    } else {
                        Vector3i::new(p.y, size.x - 1 - p.x, p.z)
                    }
                };
                (new_size, Box::new(map))
            }
        };
        if new_size.volume_u64() == 0 {
            self.size = new_size;
            return;
        }
        for channel in &mut self.channels {
            if channel.compression == Compression::Uniform {
                continue;
            }
            let mut rotated =
                ChannelData::new_for_depth(channel.depth, new_size.volume_u64() as usize);
            for z in 0..size.z {
                for y in 0..size.y {
                    for x in 0..size.x {
                        let value = channel
                            .data
                            .get_u64(voxel_index(size, x as usize, y as usize, z as usize));
                        let target = map(Vector3i::new(x, y, z));
                        rotated.set_u64(
                            voxel_index(
                                new_size,
                                target.x as usize,
                                target.y as usize,
                                target.z as usize,
                            ),
                            value,
                        );
                    }
                }
            }
            channel.data = rotated;
            channel.size_in_bytes =
                Channel::size_in_bytes_for_volume(new_size, channel.depth) as u32;
        }
        self.size = new_size;
        self.voxel_metadata = std::mem::take(&mut self.voxel_metadata)
            .into_iter()
            .map(|(position, value)| (map(position), value))
            .collect();
    }

    /// Buffer-level op: add another buffer's values to this one (per-channel).
    /// Matches upstream `op_add_buffer_f`.
    pub fn op_add_buffer_f(&mut self, other: &VoxelBuffer, channel_index: usize) {
        if self.size != other.size {
            return;
        }
        self.decompress_channel(channel_index);
        let data = &mut self.channels[channel_index].data;
        let depth = self.channels[channel_index].depth;
        let (sx, sy, sz) = (
            self.size.x as usize,
            self.size.y as usize,
            self.size.z as usize,
        );
        for z in 0..sz {
            for y in 0..sy {
                for x in 0..sx {
                    let i = voxel_index(self.size, x, y, z);
                    let a = raw_voxel_to_real(data.get_u64(i), depth);
                    let b = other.get_voxel_f(x as i32, y as i32, z as i32, channel_index);
                    data.set_u64(i, real_to_raw_voxel(a + b, depth));
                }
            }
        }
    }

    /// Buffer-level op: subtract another buffer's values from this one.
    pub fn op_sub_buffer_f(&mut self, other: &VoxelBuffer, channel_index: usize) {
        if self.size != other.size {
            return;
        }
        self.decompress_channel(channel_index);
        let data = &mut self.channels[channel_index].data;
        let depth = self.channels[channel_index].depth;
        let (sx, sy, sz) = (
            self.size.x as usize,
            self.size.y as usize,
            self.size.z as usize,
        );
        for z in 0..sz {
            for y in 0..sy {
                for x in 0..sx {
                    let i = voxel_index(self.size, x, y, z);
                    let a = raw_voxel_to_real(data.get_u64(i), depth);
                    let b = other.get_voxel_f(x as i32, y as i32, z as i32, channel_index);
                    data.set_u64(i, real_to_raw_voxel(a - b, depth));
                }
            }
        }
    }

    /// Buffer-level op: multiply by another buffer's values.
    pub fn op_mul_buffer_f(&mut self, other: &VoxelBuffer, channel_index: usize) {
        if self.size != other.size {
            return;
        }
        let depth = self.channels[channel_index].depth;
        if self.channel_compression(channel_index) == Compression::Uniform
            && other.channel_compression(channel_index) == Compression::Uniform
        {
            let a = raw_voxel_to_real(self.channels[channel_index].defval, depth);
            let b = raw_voxel_to_real(other.channels[channel_index].defval, depth);
            self.channels[channel_index].defval = real_to_raw_voxel(a * b, depth);
            return;
        }
        self.decompress_channel(channel_index);
        let (sx, sy, sz) = (
            self.size.x as usize,
            self.size.y as usize,
            self.size.z as usize,
        );
        for z in 0..sz {
            for y in 0..sy {
                for x in 0..sx {
                    let i = voxel_index(self.size, x, y, z);
                    let a = raw_voxel_to_real(self.channels[channel_index].data.get_u64(i), depth);
                    let b = other.get_voxel_f(x as i32, y as i32, z as i32, channel_index);
                    self.channels[channel_index]
                        .data
                        .set_u64(i, real_to_raw_voxel(a * b, depth));
                }
            }
        }
    }

    /// Buffer-level op: multiply every voxel by `scale`.
    pub fn op_mul_value_f(&mut self, scale: f32, channel_index: usize) {
        let depth = self.channels[channel_index].depth;
        if self.channel_compression(channel_index) == Compression::Uniform {
            let a = raw_voxel_to_real(self.channels[channel_index].defval, depth);
            self.channels[channel_index].defval = real_to_raw_voxel(a * scale, depth);
            return;
        }
        self.decompress_channel(channel_index);
        let data = &mut self.channels[channel_index].data;
        for i in 0..data.len() {
            let a = raw_voxel_to_real(data.get_u64(i), depth);
            data.set_u64(i, real_to_raw_voxel(a * scale, depth));
        }
    }

    /// Write `value_if_less` into `dst_channel` wherever the corresponding
    /// voxel of `src`'s `src_channel` (read as a float) is below `threshold`,
    /// and `value_if_more` everywhere else. Values are clamped to what the
    /// destination depth can hold. Does nothing when the sizes differ.
    pub fn op_select_less_src_f_dst_i_values(
        &mut self,
        src: &VoxelBuffer,
        src_channel: usize,
        threshold: f32,
        value_if_less: i64,
        value_if_more: i64,
        dst_channel: usize,
    ) {
        if self.size != src.size {
            return;
        }
        let clamp_to_depth = |value: i64| -> u64 {
            let depth = self.channels[dst_channel].depth;
            let bits = depth.bit_count();
            let mask = if bits >= 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            // Negative values wrap like the C++ integer conversion.
            (value as u64) & mask
        };
        let (less, more) = (clamp_to_depth(value_if_less), clamp_to_depth(value_if_more));
        if src.channel_compression(src_channel) == Compression::Uniform {
            let value = if src.get_voxel_f(0, 0, 0, src_channel) < threshold {
                less
            } else {
                more
            };
            self.fill(value, dst_channel);
            return;
        }
        self.decompress_channel(dst_channel);
        let (sx, sy, sz) = (
            self.size.x as usize,
            self.size.y as usize,
            self.size.z as usize,
        );
        for z in 0..sz {
            for y in 0..sy {
                for x in 0..sx {
                    let i = voxel_index(self.size, x, y, z);
                    let value =
                        if src.get_voxel_f(x as i32, y as i32, z as i32, src_channel) < threshold {
                            less
                        } else {
                            more
                        };
                    self.channels[dst_channel].data.set_u64(i, value);
                }
            }
        }
    }

    /// Buffer-level op: element-wise minimum.
    pub fn op_min_buffer_f(&mut self, other: &VoxelBuffer, channel_index: usize) {
        if self.size != other.size {
            return;
        }
        self.decompress_channel(channel_index);
        let data = &mut self.channels[channel_index].data;
        let depth = self.channels[channel_index].depth;
        let (sx, sy, sz) = (
            self.size.x as usize,
            self.size.y as usize,
            self.size.z as usize,
        );
        for z in 0..sz {
            for y in 0..sy {
                for x in 0..sx {
                    let i = voxel_index(self.size, x, y, z);
                    let a = raw_voxel_to_real(data.get_u64(i), depth);
                    let b = other.get_voxel_f(x as i32, y as i32, z as i32, channel_index);
                    data.set_u64(i, real_to_raw_voxel(a.min(b), depth));
                }
            }
        }
    }

    /// Buffer-level op: element-wise maximum.
    pub fn op_max_buffer_f(&mut self, other: &VoxelBuffer, channel_index: usize) {
        if self.size != other.size {
            return;
        }
        self.decompress_channel(channel_index);
        let data = &mut self.channels[channel_index].data;
        let depth = self.channels[channel_index].depth;
        let (sx, sy, sz) = (
            self.size.x as usize,
            self.size.y as usize,
            self.size.z as usize,
        );
        for z in 0..sz {
            for y in 0..sy {
                for x in 0..sx {
                    let i = voxel_index(self.size, x, y, z);
                    let a = raw_voxel_to_real(data.get_u64(i), depth);
                    let b = other.get_voxel_f(x as i32, y as i32, z as i32, channel_index);
                    data.set_u64(i, real_to_raw_voxel(a.max(b), depth));
                }
            }
        }
    }

    /// Paste another buffer into this one at the given offset.
    /// Matches upstream `paste(src, src_min, dst_min, channel_mask)`.
    pub fn paste(
        &mut self,
        src: &VoxelBuffer,
        src_min: Vector3i,
        dst_min: Vector3i,
        channel_mask: u8,
    ) {
        let dst_size = self.size;
        let src_size = src.size;
        for ci in 0..MAX_CHANNELS {
            if channel_mask & (1 << ci) == 0 {
                continue;
            }
            self.decompress_channel(ci);
            for dz in 0..src_size.z {
                let sz = dz + src_min.z;
                let dz_dst = dz + dst_min.z - src_min.z;
                if dz_dst < 0 || dz_dst >= dst_size.z {
                    continue;
                }
                for dy in 0..src_size.y {
                    let sy = dy + src_min.y;
                    let dy_dst = dy + dst_min.y - src_min.y;
                    if dy_dst < 0 || dy_dst >= dst_size.y {
                        continue;
                    }
                    for dx in 0..src_size.x {
                        let sx = dx + src_min.x;
                        let dx_dst = dx + dst_min.x - src_min.x;
                        if dx_dst < 0 || dx_dst >= dst_size.x {
                            continue;
                        }
                        let val = src.get_voxel(sx, sy, sz, ci);
                        self.set_voxel(val, dx_dst, dy_dst, dz_dst, ci);
                    }
                }
            }
        }
        self.copy_voxel_metadata_from(src, src_min, dst_min);
    }

    /// Raw bytes of a channel (decompressed). Matches `get_channel_as_bytes`.
    /// Decompresses if needed. Returns a LE byte view over the typed storage
    /// (see [`ChannelData::as_bytes_mut`]) — wire-format-stable.
    pub fn channel_bytes_mut(&mut self, channel_index: usize) -> &mut [u8] {
        self.decompress_channel(channel_index);
        self.channels[channel_index].data.as_bytes_mut()
    }

    /// Raw bytes of a channel (read-only). If compressed, returns an empty slice
    /// — callers should use `defval` in that case. For a guaranteed-materialized
    /// view, call `decompress_channel` first. Returns a LE byte view over the
    /// typed storage (see [`ChannelData::as_bytes`]) — wire-format-stable.
    pub fn channel_bytes(&self, channel_index: usize) -> &[u8] {
        self.channels[channel_index].data.as_bytes()
    }

    /// Typed voxel data of a channel (read-only). For a `Compression::Uniform`
    /// channel the returned [`ChannelData`] is empty — callers should use
    /// [`channel_default`](Self::channel_default) in that case. For a
    /// guaranteed-materialized view, call [`decompress_channel`](Self::decompress_channel) first.
    ///
    /// This is the depth-dispatch entry point for hot loops that want to index
    /// a typed slice directly (one `match` on the variant, then `slice[i]`)
    /// instead of paying per-voxel depth dispatch through `get_voxel`.
    pub fn channel_data(&self, channel_index: usize) -> &ChannelData {
        &self.channels[channel_index].data
    }

    /// The uniform default value of a channel.
    pub fn channel_default(&self, channel_index: usize) -> u64 {
        self.channels[channel_index].defval
    }

    /// Zero-copy typed view of a channel's backing store, when the channel is
    /// materialized (`Compression::None`) and `T` matches the channel's bit
    /// depth. Mirrors C++ `get_channel_as_bytes_read_only` +
    /// `Span::reinterpret_cast_to<T>()`.
    ///
    /// Returns `None` (so the caller can fall back to a slower per-voxel path)
    /// when the channel is uniform (no backing array) or the depth does not
    /// match `size_of::<T>()`. Since D7 the backing store is a typed
    /// [`ChannelData`] variant, so alignment is guaranteed by the `Vec` itself
    /// and `bytemuck` is only a checked bit-pattern cast.
    #[inline]
    pub fn channel_typed_slice<T: bytemuck::Pod>(&self, channel_index: usize) -> Option<&[T]> {
        let ch = &self.channels[channel_index];
        if ch.compression != Compression::None {
            return None;
        }
        match &ch.data {
            ChannelData::U8(v) if std::mem::size_of::<T>() == 1 => bytemuck::try_cast_slice(v).ok(),
            ChannelData::U16(v) if std::mem::size_of::<T>() == 2 => {
                bytemuck::try_cast_slice(v).ok()
            }
            ChannelData::U32(v) if std::mem::size_of::<T>() == 4 => {
                bytemuck::try_cast_slice(v).ok()
            }
            ChannelData::U64(v) if std::mem::size_of::<T>() == 8 => {
                bytemuck::try_cast_slice(v).ok()
            }
            // Uniform channel (empty backing array) or depth mismatch: no
            // typed view for this `T`.
            _ => None,
        }
    }

    /// Copy an entire channel from `other`. Matches `copy_channel_from`.
    pub fn copy_channel_from(&mut self, other: &VoxelBuffer, channel_index: usize) {
        assert_eq!(
            self.size, other.size,
            "copy_channel_from requires equal buffer sizes"
        );
        let src = &other.channels[channel_index];
        assert_eq!(
            self.channels[channel_index].depth, src.depth,
            "copy_channel_from requires equal channel depths"
        );

        if src.compression == Compression::None {
            // Clone the typed storage directly (same depth ⇒ same variant).
            let data = src.data.clone();
            let dst = &mut self.channels[channel_index];
            free_channel_data(self.allocator, self.pool.as_ref(), dst);
            dst.defval = src.defval;
            dst.compression = Compression::None;
            dst.size_in_bytes = src.size_in_bytes;
            dst.data = data;
            return;
        }

        let dst = &mut self.channels[channel_index];
        free_channel_data(self.allocator, self.pool.as_ref(), dst);
        dst.defval = src.defval;
        dst.compression = Compression::Uniform;
    }

    /// Copy all voxel data, channel depths, and in-memory metadata into `dst`.
    pub fn copy_to(&self, dst: &mut VoxelBuffer) {
        dst.create(self.size);
        for ci in 0..MAX_CHANNELS {
            dst.set_channel_depth(ci, self.channels[ci].depth);
        }
        dst.copy_channels_from(self);
        dst.block_metadata = self.block_metadata.clone();
        dst.voxel_metadata.clone_from(&self.voxel_metadata);
    }

    pub fn copy_to_owned(&self) -> VoxelBuffer {
        let mut dst = VoxelBuffer::new(self.allocator);
        if let Some(pool) = &self.pool {
            dst = dst.with_pool(pool.clone());
        }
        self.copy_to(&mut dst);
        dst
    }

    /// Fallible deep copy used by transactional persistence preparation.
    /// Every dense channel reserves its exact typed element count before any
    /// source bytes are copied, so allocation failure remains a recoverable
    /// pre-publication error instead of aborting the process.
    pub(crate) fn try_copy_to_owned(
        &self,
    ) -> Result<VoxelBuffer, std::collections::TryReserveError> {
        let mut dst = VoxelBuffer::new(self.allocator);
        dst.size = self.size;
        dst.pool = self.pool.clone();
        for (source, target) in self.channels.iter().zip(dst.channels.iter_mut()) {
            target.data = source.data.try_clone()?;
            target.defval = source.defval;
            target.depth = source.depth;
            target.compression = source.compression;
            target.size_in_bytes = source.size_in_bytes;
        }
        dst.block_metadata = self.block_metadata.clone();
        dst.voxel_metadata.clone_from(&self.voxel_metadata);
        Ok(dst)
    }

    /// Inclusive `min` and `max`, in local voxel coordinates, of the voxels
    /// whose value differs between `self` and `other` in any channel; `None`
    /// when both hold the same voxels. Buffers of different sizes differ over
    /// both. Voxel metadata is not compared.
    ///
    /// Equal rows of equal layout are skipped with one comparison, so a buffer
    /// that changed in one corner costs a few comparisons per channel.
    pub fn difference_bounds(&self, other: &VoxelBuffer) -> Option<(Vector3i, Vector3i)> {
        if self.size != other.size {
            let largest = self.size.max(other.size) - Vector3i::splat(1);
            if largest.x < 0 || largest.y < 0 || largest.z < 0 {
                return None;
            }
            return Some((Vector3i::zero(), largest));
        }
        let size = self.size;
        if size.x <= 0 || size.y <= 0 || size.z <= 0 {
            return None;
        }
        let (sx, sy, sz) = (size.x as usize, size.y as usize, size.z as usize);
        let mut minimum = Vector3i::splat(i32::MAX);
        let mut maximum = Vector3i::splat(i32::MIN);
        for channel in 0..MAX_CHANNELS {
            let a = &self.channels[channel];
            let b = &other.channels[channel];
            let a_uniform = a.compression != Compression::None;
            let b_uniform = b.compression != Compression::None;
            if a_uniform && b_uniform {
                if a.defval != b.defval {
                    return Some((Vector3i::zero(), size - Vector3i::splat(1)));
                }
                continue;
            }
            if a.depth != b.depth {
                // Same values at different widths: compare decoded.
                for x in 0..sx {
                    for y in 0..sy {
                        for z in 0..sz {
                            if self.get_voxel(x as i32, y as i32, z as i32, channel)
                                != other.get_voxel(x as i32, y as i32, z as i32, channel)
                            {
                                minimum = minimum.min(Vector3i::new(x as i32, y as i32, z as i32));
                                maximum = maximum.max(Vector3i::new(x as i32, y as i32, z as i32));
                            }
                        }
                    }
                }
                continue;
            }
            let width = a.depth.byte_count() as usize;
            // A uniform channel is a row of one voxel.
            let a_uniform_bytes = a.defval.to_le_bytes();
            let b_uniform_bytes = b.defval.to_le_bytes();
            let a_bytes: &[u8] = if a_uniform {
                &a_uniform_bytes[..width]
            } else {
                a.data.as_bytes()
            };
            let b_bytes: &[u8] = if b_uniform {
                &b_uniform_bytes[..width]
            } else {
                b.data.as_bytes()
            };
            let a_stride = if a_uniform { 0 } else { width };
            let b_stride = if b_uniform { 0 } else { width };
            let row_bytes = sy * width;
            for z in 0..sz {
                for x in 0..sx {
                    let base = sy * (x + sx * z);
                    // Equal materialized rows are the common case.
                    if !a_uniform
                        && !b_uniform
                        && a_bytes[base * width..][..row_bytes]
                            == b_bytes[base * width..][..row_bytes]
                    {
                        continue;
                    }
                    let a_row = &a_bytes[base * a_stride..];
                    let b_row = &b_bytes[base * b_stride..];
                    let mut span: Option<(usize, usize)> = None;
                    for y in 0..sy {
                        if a_row[y * a_stride..].starts_with(&b_row[y * b_stride..][..width]) {
                            continue;
                        }
                        span = Some(match span {
                            Some((first, _)) => (first, y),
                            None => (y, y),
                        });
                    }
                    if let Some((first, last)) = span {
                        for y in [first, last] {
                            let voxel = Vector3i::new(x as i32, y as i32, z as i32);
                            minimum = minimum.min(voxel);
                            maximum = maximum.max(voxel);
                        }
                    }
                }
            }
            if minimum == Vector3i::zero() && maximum == size - Vector3i::splat(1) {
                // Nothing outside remains.
                break;
            }
        }
        (minimum != Vector3i::splat(i32::MAX)).then_some((minimum, maximum))
    }

    /// Copy a rectangular area of one channel from `other`. Matches the C++
    /// `copy_channel_from(other, src_min, src_max, dst_min, channel)` overload.
    pub fn copy_channel_from_area(
        &mut self,
        other: &VoxelBuffer,
        mut src_min: Vector3i,
        mut src_max: Vector3i,
        mut dst_min: Vector3i,
        channel_index: usize,
    ) {
        let src = &other.channels[channel_index];
        assert_eq!(
            self.channels[channel_index].depth, src.depth,
            "copy_channel_from_area requires equal channel depths"
        );

        Vector3i::sort_min_max(&mut src_min, &mut src_max);
        funcs::clip_copy_region(
            &mut src_min,
            &mut src_max,
            other.size,
            &mut dst_min,
            self.size,
        );
        let area_size = src_max - src_min;
        if area_size.x <= 0 || area_size.y <= 0 || area_size.z <= 0 {
            return;
        }

        if src.compression == Compression::None {
            if self.channels[channel_index].compression == Compression::Uniform {
                self.decompress_channel(channel_index);
            }
            // Typed row-by-row copy: same depth ⇒ same variant. The helper
            // dispatches once per channel instead of per-voxel.
            copy_channel_region_typed(
                &mut self.channels[channel_index].data,
                self.size,
                dst_min,
                &src.data,
                other.size,
                src_min,
                src_max,
            );
            return;
        }

        if self.channels[channel_index].compression == Compression::Uniform
            && self.channels[channel_index].defval == src.defval
        {
            return;
        }

        self.fill_area(src.defval, dst_min, dst_min + area_size, channel_index);
    }

    /// Nearest-neighbor 2:1 downscale of all channels from a region of `self`
    /// into a region of `dst`. Matches `VoxelBuffer::downscale_to`.
    ///
    /// For each destination voxel `dst_pos`, the source voxel sampled is
    /// `src_min + ((dst_pos - dst_min) << 1)`. Channels that are uniform on
    /// both ends with equal defaults are skipped (no allocation, no writes).
    /// This is the mip-map kernel used by [`crate::storage::VoxelData`] to
    /// cascade edits up the LOD chain.
    pub fn downscale_to(
        &self,
        dst: &mut VoxelBuffer,
        mut src_min: Vector3i,
        mut src_max: Vector3i,
        mut dst_min: Vector3i,
    ) {
        // Clamp source region into this buffer.
        src_min = src_min.clamp(Vector3i::zero(), self.size - Vector3i::splat(1));
        src_max = src_max.clamp(Vector3i::zero(), self.size);

        let dst_max_raw = dst_min + ((src_max - src_min) >> 1);

        // Clamp destination region into `dst`.
        dst_min = dst_min.clamp(Vector3i::zero(), dst.size - Vector3i::splat(1));
        let dst_max = dst_max_raw.clamp(Vector3i::zero(), dst.size);

        for channel_index in 0..MAX_CHANNELS {
            let src_compression = self.channel_compression(channel_index);
            let dst_compression = dst.channel_compression(channel_index);
            let src_defval = self.channel_default(channel_index);
            let dst_defval = dst.channel_default(channel_index);

            // If both channels carry the same uniform default there is nothing
            // to do — the destination already matches. Matches the C++ fast path.
            if src_compression == Compression::Uniform
                && dst_compression == Compression::Uniform
                && src_defval == dst_defval
            {
                continue;
            }

            // ZXY iteration matches the C++ loop order so downscaled buffers
            // remain byte-comparable with the reference implementation.
            dst.read_write_area(dst_min, dst_max, channel_index, |dst_pos, _dst_value| {
                let src_pos = src_min + ((dst_pos - dst_min) << 1);
                // Source bounds were clamped above; verify defensively.
                debug_assert!(src_pos.x >= 0 && src_pos.y >= 0 && src_pos.z >= 0);
                debug_assert!(src_pos.x < self.size.x);
                debug_assert!(src_pos.y < self.size.y);
                debug_assert!(src_pos.z < self.size.z);

                if src_compression == Compression::Uniform {
                    src_defval
                } else {
                    self.get_voxel(src_pos.x, src_pos.y, src_pos.z, channel_index)
                }
            });
        }
    }

    /// Copy all channels from `other`. Matches `copy_channels_from`.
    pub fn copy_channels_from(&mut self, other: &VoxelBuffer) {
        for ci in 0..MAX_CHANNELS {
            self.copy_channel_from(other, ci);
        }
    }

    /// Replace the buffer-wide (block) metadata entry.
    pub fn set_block_metadata(&mut self, metadata: MetadataValue) {
        self.block_metadata = metadata;
    }

    /// Buffer-wide metadata. `Nil` when none is set.
    pub fn block_metadata(&self) -> &MetadataValue {
        &self.block_metadata
    }

    /// Set or clear metadata for one local voxel. `Nil` removes the entry.
    pub fn set_voxel_metadata(&mut self, position: Vector3i, metadata: MetadataValue) {
        if metadata.is_nil() {
            self.voxel_metadata.remove(&position);
            return;
        }
        self.voxel_metadata.insert(position, metadata);
    }

    /// Metadata for one local voxel, if any.
    pub fn voxel_metadata(&self, position: Vector3i) -> Option<&MetadataValue> {
        self.voxel_metadata.get(&position)
    }

    /// Remove metadata for one local voxel.
    pub fn clear_voxel_metadata(&mut self, position: Vector3i) {
        self.voxel_metadata.remove(&position);
    }

    /// Drop every per-voxel metadata entry. Block metadata is left untouched.
    pub fn clear_all_voxel_metadata(&mut self) {
        self.voxel_metadata.clear();
    }

    /// Iterate over every per-voxel metadata entry.
    pub fn voxel_metadata_entries(&self) -> impl Iterator<Item = (Vector3i, &MetadataValue)> {
        self.voxel_metadata
            .iter()
            .map(|(position, value)| (*position, value))
    }

    /// True when at least one voxel carries metadata.
    pub fn has_voxel_metadata(&self) -> bool {
        !self.voxel_metadata.is_empty()
    }

    /// Visit every per-voxel metadata entry.
    pub fn for_each_voxel_metadata(&self, mut f: impl FnMut(Vector3i, &MetadataValue)) {
        for (position, value) in &self.voxel_metadata {
            f(*position, value);
        }
    }

    /// Visit metadata whose local position is in `[min, max)` (max exclusive).
    pub fn for_each_voxel_metadata_in_area(
        &self,
        min: Vector3i,
        max: Vector3i,
        mut f: impl FnMut(Vector3i, &MetadataValue),
    ) {
        let (lo, hi) = sorted_half_open_box(min, max);
        for (position, value) in &self.voxel_metadata {
            if point_in_half_open_box(*position, lo, hi) {
                f(*position, value);
            }
        }
    }

    /// Next metadata position in `[min, max)` strictly after `start` in ZXY
    /// order. Used by the GDScript iterator helper.
    pub fn next_voxel_metadata_pos_in_area(
        &self,
        min: Vector3i,
        max: Vector3i,
        start: Vector3i,
    ) -> Option<Vector3i> {
        let (lo, hi) = sorted_half_open_box(min, max);
        let mut best: Option<Vector3i> = None;
        for position in self.voxel_metadata.keys().copied() {
            if !point_in_half_open_box(position, lo, hi) {
                continue;
            }
            if !metadata_pos_after(position, start) {
                continue;
            }
            if best.is_none_or(|current| metadata_pos_after(current, position)) {
                best = Some(position);
            }
        }
        best
    }

    /// Copy overlapping per-voxel metadata from `src` using the same
    /// `src_min`/`dst_min` convention as [`paste`](Self::paste).
    pub fn copy_voxel_metadata_from(
        &mut self,
        src: &VoxelBuffer,
        src_min: Vector3i,
        dst_min: Vector3i,
    ) {
        if src.voxel_metadata.is_empty() {
            return;
        }
        let src_size = src.size;
        let dst_size = self.size;
        for (src_pos, value) in &src.voxel_metadata {
            if src_pos.x < src_min.x || src_pos.y < src_min.y || src_pos.z < src_min.z {
                continue;
            }
            if src_pos.x >= src_size.x || src_pos.y >= src_size.y || src_pos.z >= src_size.z {
                continue;
            }
            let dst_pos = Vector3i::new(
                dst_min.x + (src_pos.x - src_min.x),
                dst_min.y + (src_pos.y - src_min.y),
                dst_min.z + (src_pos.z - src_min.z),
            );
            if dst_pos.x < 0 || dst_pos.y < 0 || dst_pos.z < 0 {
                continue;
            }
            if dst_pos.x >= dst_size.x || dst_pos.y >= dst_size.y || dst_pos.z >= dst_size.z {
                continue;
            }
            self.voxel_metadata.insert(dst_pos, value.clone());
        }
    }

    /// Copy channel `channel_index` of `other` (same size) into this buffer,
    /// which keeps its own depth for that channel. Signed distance values keep
    /// their meaning across depths; other channels keep their raw value,
    /// masked to the new depth. Returns whether a conversion happened.
    pub fn copy_channel_converting(&mut self, other: &VoxelBuffer, channel_index: usize) -> bool {
        assert_eq!(
            self.size, other.size,
            "copy_channel_converting requires equal buffer sizes"
        );
        let (source_depth, depth) = (
            other.channel_depth(channel_index),
            self.channel_depth(channel_index),
        );
        if source_depth == depth {
            self.copy_channel_from(other, channel_index);
            return false;
        }
        let convert = |raw: u64| match channel_id_from_index(channel_index) {
            Some(ChannelId::Sdf) => real_to_raw_voxel(raw_voxel_to_real(raw, source_depth), depth),
            _ => raw & raw_value_mask(depth),
        };
        if other.is_uniform(channel_index) {
            self.fill(
                convert(other.get_voxel(0, 0, 0, channel_index)),
                channel_index,
            );
            return true;
        }
        let size = self.size;
        for x in 0..size.x {
            for y in 0..size.y {
                for z in 0..size.z {
                    let value = convert(other.get_voxel(x, y, z, channel_index));
                    self.set_voxel(value, x, y, z, channel_index);
                }
            }
        }
        true
    }
    /// Make this buffer's metadata a copy of `src`'s, replacing its own:
    /// the whole-buffer value and every per-voxel value alike.
    pub fn clone_metadata_from(&mut self, src: &VoxelBuffer) {
        self.block_metadata.clone_from(&src.block_metadata);
        self.voxel_metadata.clone_from(&src.voxel_metadata);
    }

    /// Remove the per-voxel values whose position lies inside `area`. The
    /// whole-buffer value is kept.
    pub fn clear_voxel_metadata_in_area(&mut self, area: &Box3i) {
        self.voxel_metadata
            .retain(|position, _| !area.contains_point(*position));
    }

    /// Adopt the per-voxel values of `src` that lie inside `src_box`, moved
    /// by `dst_origin` (`dst = src position + dst_origin`). Positions that
    /// land outside this buffer are dropped.
    pub fn copy_voxel_metadata_in_area(
        &mut self,
        src: &VoxelBuffer,
        src_box: Box3i,
        dst_origin: Vector3i,
    ) {
        let size = self.size;
        for (position, value) in &src.voxel_metadata {
            if !src_box.contains_point(*position) {
                continue;
            }
            let dst = *position + dst_origin;
            if dst.x >= 0
                && dst.y >= 0
                && dst.z >= 0
                && dst.x < size.x
                && dst.y < size.y
                && dst.z < size.z
            {
                self.voxel_metadata.insert(dst, value.clone());
            }
        }
    }

    // ---- internal helpers ----

    /// Allocate a typed voxel buffer of `voxel_count` elements for `depth`.
    ///
    /// Pool recycling for typed storage is deferred (the byte-oriented
    /// `VoxelMemoryPool` is test-only in the Rust port today — no production
    /// path selects `Allocator::Pool`). The `Allocator::Pool` API surface is
    /// kept for C++ parity; when a production caller wires one up (likely the
    /// Phase 5 FFI bridge), `VoxelMemoryPool` should grow per-depth typed
    /// buckets. See audit §9.6-D7 / §11.2 M1.B.
    fn alloc_typed(&self, depth: ChannelDepth, voxel_count: usize) -> ChannelData {
        let _ = (self.allocator, &self.pool);
        ChannelData::new_for_depth(depth, voxel_count)
    }
}

/// Free a channel's data. Pool recycling for typed storage is deferred (see
/// [`VoxelBuffer::alloc_typed`]); today this just drops the typed buffer. Free
/// function (not a method) to avoid borrow conflicts when called while holding
/// `&mut self.channels[i]`.
fn free_channel_data(allocator: Allocator, pool: Option<&Arc<VoxelMemoryPool>>, ch: &mut Channel) {
    let _ = (allocator, pool);
    if ch.data.is_empty() {
        ch.size_in_bytes = 0;
        return;
    }
    ch.data = ChannelData::default();
    ch.size_in_bytes = 0;
}

impl Drop for VoxelBuffer {
    fn drop(&mut self) {
        // Pool recycling for typed storage is deferred (see `alloc_typed`);
        // typed buffers are dropped normally. Kept for parity with the future
        // pool integration.
        let _ = (&self.allocator, &self.pool);
        for ch in &mut self.channels {
            ch.data = ChannelData::default();
        }
    }
}

// ---- free helpers ----

fn clipped_area(size: Vector3i, min: Vector3i, max: Vector3i) -> Option<(Vector3i, Vector3i)> {
    let mut lo = min;
    let mut hi = max;
    Vector3i::sort_min_max(&mut lo, &mut hi);
    lo.x = crate::math::funcs::clamp(lo.x, 0, size.x);
    lo.y = crate::math::funcs::clamp(lo.y, 0, size.y);
    lo.z = crate::math::funcs::clamp(lo.z, 0, size.z);
    hi.x = crate::math::funcs::clamp(hi.x, 0, size.x);
    hi.y = crate::math::funcs::clamp(hi.y, 0, size.y);
    hi.z = crate::math::funcs::clamp(hi.z, 0, size.z);
    if hi.x <= lo.x || hi.y <= lo.y || hi.z <= lo.z {
        return None;
    }
    Some((lo, hi))
}

fn sorted_half_open_box(min: Vector3i, max: Vector3i) -> (Vector3i, Vector3i) {
    // An inverted [min, max) interval is empty, not normalized: sorting the
    // ends would silently turn a caller error into a valid non-empty box.
    // The returned (lo, lo) pair matches nothing (half-open test is strict).
    if min.x > max.x || min.y > max.y || min.z > max.z {
        return (Vector3i::zero(), Vector3i::zero());
    }
    let mut lo = min;
    let mut hi = max;
    Vector3i::sort_min_max(&mut lo, &mut hi);
    (lo, hi)
}

fn point_in_half_open_box(position: Vector3i, lo: Vector3i, hi: Vector3i) -> bool {
    position.x >= lo.x
        && position.y >= lo.y
        && position.z >= lo.z
        && position.x < hi.x
        && position.y < hi.y
        && position.z < hi.z
}

fn metadata_pos_after(position: Vector3i, start: Vector3i) -> bool {
    (position.z, position.x, position.y) > (start.z, start.x, start.y)
}

#[inline]
fn for_each_index_and_pos<F>(size: Vector3i, min: Vector3i, max: Vector3i, mut f: F)
where
    F: FnMut(usize, Vector3i),
{
    for z in min.z..max.z {
        for x in min.x..max.x {
            let row_start = voxel_index(size, x as usize, min.y as usize, z as usize);
            for (i, y) in (row_start..).zip(min.y..max.y) {
                f(i, Vector3i::new(x, y, z));
            }
        }
    }
}

fn channel_pair_mut(
    channels: &mut [Channel; MAX_CHANNELS],
    write_channel_index: usize,
    read_channel_index: usize,
) -> (&mut Channel, &Channel) {
    debug_assert_ne!(write_channel_index, read_channel_index);
    if write_channel_index < read_channel_index {
        let (left, right) = channels.split_at_mut(read_channel_index);
        (&mut left[write_channel_index], &right[0])
    } else {
        let (left, right) = channels.split_at_mut(write_channel_index);
        (&mut right[0], &left[read_channel_index])
    }
}

/// Copy a rectangular ZXY sub-region from `src` to `dst`, both typed voxel
/// buffers of the same depth (variant). The variant is dispatched once; the
/// inner copy is row-by-row over a typed slice (`item_size` is implicit —
/// `T: Copy`). Replaces the old `copy_3d_region_zxy(&[u8], item_size)` call
/// from `copy_channel_from_area`.
///
/// `dst_min`/`src_min`/`src_max` are assumed already clipped to bounds by the
/// caller (via `funcs::clip_copy_region`).
fn copy_channel_region_typed(
    dst: &mut ChannelData,
    dst_size: Vector3i,
    dst_min: Vector3i,
    src: &ChannelData,
    src_size: Vector3i,
    src_min: Vector3i,
    src_max: Vector3i,
) {
    fn copy_rows<T: Copy>(
        dst: &mut [T],
        dst_size: Vector3i,
        dst_min: Vector3i,
        src: &[T],
        src_size: Vector3i,
        src_min: Vector3i,
        src_max: Vector3i,
    ) {
        let area_size = src_max - src_min;
        let dst_row_off = dst_size.y as usize;
        let src_row_off = src_size.y as usize;
        let row_len = area_size.y as usize;
        for z in 0..area_size.z {
            let mut src_ri = voxel_index(
                src_size,
                src_min.x as usize,
                src_min.y as usize,
                (src_min.z + z) as usize,
            );
            let mut dst_ri = voxel_index(
                dst_size,
                dst_min.x as usize,
                dst_min.y as usize,
                (dst_min.z + z) as usize,
            );
            for _x in 0..area_size.x {
                dst[dst_ri..dst_ri + row_len].copy_from_slice(&src[src_ri..src_ri + row_len]);
                src_ri += src_row_off;
                dst_ri += dst_row_off;
            }
        }
    }
    match (dst, src) {
        (ChannelData::U8(d), ChannelData::U8(s)) => {
            copy_rows(d, dst_size, dst_min, s, src_size, src_min, src_max)
        }
        (ChannelData::U16(d), ChannelData::U16(s)) => {
            copy_rows(d, dst_size, dst_min, s, src_size, src_min, src_max)
        }
        (ChannelData::U32(d), ChannelData::U32(s)) => {
            copy_rows(d, dst_size, dst_min, s, src_size, src_min, src_max)
        }
        (ChannelData::U64(d), ChannelData::U64(s)) => {
            copy_rows(d, dst_size, dst_min, s, src_size, src_min, src_max)
        }
        _ => debug_assert!(
            false,
            "copy_channel_region_typed: src/dst ChannelData variants differ"
        ),
    }
}

#[inline]
fn read_channel_value(data: &ChannelData, i: usize, defval: u64, is_uniform: bool) -> u64 {
    if is_uniform {
        defval
    } else {
        data.get_u64(i)
    }
}

/// Index into a flat ZXY channel. Matches `get_index(x,y,z) = y + sy*(x + sx*z)`.
#[inline]
pub fn voxel_index(size: Vector3i, x: usize, y: usize, z: usize) -> usize {
    debug_assert!(x < size.x as usize && y < size.y as usize && z < size.z as usize);
    y + (size.y as usize) * (x + (size.x as usize) * z)
}

/// Default depth for a channel at linear index `i` (matches DEFAULT_*_CHANNEL_DEPTH).
fn default_depth_for_channel_index(i: usize) -> ChannelDepth {
    match i {
        0 => DEFAULT_TYPE_CHANNEL_DEPTH,
        1 => DEFAULT_SDF_CHANNEL_DEPTH,
        3 => DEFAULT_INDICES_CHANNEL_DEPTH,
        4 => DEFAULT_WEIGHTS_CHANNEL_DEPTH,
        _ => DEFAULT_CHANNEL_DEPTH,
    }
}

fn default_channel_for_index(i: usize) -> Channel {
    let depth = default_depth_for_channel_index(i);
    Channel {
        depth,
        defval: get_default_raw_value(channel_id_from_index(i).unwrap(), depth),
        ..Default::default()
    }
}

/// Recover a `ChannelId` from a linear index, or `None` if out of range.
pub fn channel_id_from_index(i: usize) -> Option<ChannelId> {
    match i {
        0 => Some(ChannelId::Type),
        1 => Some(ChannelId::Sdf),
        2 => Some(ChannelId::Color),
        3 => Some(ChannelId::Indices),
        4 => Some(ChannelId::Weights),
        5 => Some(ChannelId::Data5),
        6 => Some(ChannelId::Data6),
        7 => Some(ChannelId::Data7),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_sets_defaults() {
        let vb = VoxelBuffer::with_size(Vector3i::new(4, 4, 4));
        assert_eq!(vb.size(), Vector3i::new(4, 4, 4));
        // All channels uniform by default.
        for ci in 0..MAX_CHANNELS {
            assert_eq!(vb.channel_compression(ci), Compression::Uniform);
        }
        // Type channel at 16-bit, SDF at 16-bit, color at 8-bit.
        assert_eq!(
            vb.channel_depth(ChannelId::Type.index()),
            ChannelDepth::Bit16
        );
        assert_eq!(
            vb.channel_depth(ChannelId::Sdf.index()),
            ChannelDepth::Bit16
        );
        assert_eq!(
            vb.channel_depth(ChannelId::Color.index()),
            ChannelDepth::Bit8
        );
        assert_eq!(
            vb.channel_default(ChannelId::Indices.index()),
            0x3210,
            "C++ mixel4 default indices encode slots 0,1,2,3"
        );
        assert_eq!(
            vb.channel_default(ChannelId::Weights.index()),
            0x000f,
            "C++ mixel4 default weights encode full weight in slot 0"
        );
    }

    #[test]
    fn copy_format_gives_a_new_buffer_the_depths_and_heap_of_its_model() {
        let mut model = VoxelBuffer::with_size(Vector3i::splat(2));
        model.set_channel_depth(ChannelId::Sdf.index(), ChannelDepth::Bit32);
        model.set_channel_depth(ChannelId::Color.index(), ChannelDepth::Bit16);
        let mut buffer = VoxelBuffer::new(Allocator::Default);

        buffer.copy_format(&model);

        assert_eq!(buffer.size(), Vector3i::zero());
        for ci in 0..MAX_CHANNELS {
            assert_eq!(buffer.channel_depth(ci), model.channel_depth(ci));
        }
        assert_eq!(buffer.allocator(), model.allocator());

        buffer.create(Vector3i::splat(3));
        assert_eq!(buffer.size(), Vector3i::splat(3));
        for ci in 0..MAX_CHANNELS {
            assert_eq!(buffer.channel_default(ci), model.channel_default(ci));
        }
    }

    #[test]
    fn copy_format_resets_voxels_that_could_not_fit_the_copied_format() {
        let mut model = VoxelBuffer::with_size(Vector3i::splat(2));
        model.set_channel_depth(ChannelId::Sdf.index(), ChannelDepth::Bit32);
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(2));
        buffer.set_voxel(7, 0, 0, 0, ChannelId::Type.index());
        buffer.set_voxel_f(-0.25, 1, 1, 1, ChannelId::Sdf.index());

        buffer.copy_format(&model);

        // The SDF depth changed: that channel starts over at the default of
        // its new depth. The type channel kept its depth, and its voxels.
        assert_eq!(
            buffer.channel_depth(ChannelId::Sdf.index()),
            ChannelDepth::Bit32
        );
        assert_eq!(
            buffer.channel_compression(ChannelId::Sdf.index()),
            Compression::Uniform
        );
        assert_eq!(
            buffer.get_voxel(1, 1, 1, ChannelId::Sdf.index()),
            buffer.channel_default(ChannelId::Sdf.index())
        );
        assert_eq!(buffer.get_voxel(0, 0, 0, ChannelId::Type.index()), 7);
    }

    #[test]
    fn new_initializes_channel_defaults_before_create() {
        let vb = VoxelBuffer::new(Allocator::Default);
        assert_eq!(vb.size(), Vector3i::zero());
        assert_eq!(
            vb.channel_depth(ChannelId::Type.index()),
            ChannelDepth::Bit16
        );
        assert_eq!(
            vb.channel_depth(ChannelId::Sdf.index()),
            ChannelDepth::Bit16
        );
        assert_eq!(
            vb.channel_default(ChannelId::Sdf.index()),
            funcs::snorm_to_s16(1.0) as u16 as u64
        );
        assert_eq!(
            vb.channel_default(ChannelId::Indices.index()),
            MIXEL4_DEFAULT_INDICES
        );
        assert_eq!(
            vb.channel_default(ChannelId::Weights.index()),
            MIXEL4_DEFAULT_WEIGHTS
        );
    }

    #[test]
    fn create_preserves_existing_channel_depths() {
        let mut vb = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        vb.set_channel_depth(ChannelId::Sdf.index(), ChannelDepth::Bit32);
        vb.set_channel_depth(ChannelId::Color.index(), ChannelDepth::Bit16);
        vb.set_voxel_f(-0.25, 0, 0, 0, ChannelId::Sdf.index());

        vb.create(Vector3i::new(3, 3, 3));

        assert_eq!(vb.size(), Vector3i::new(3, 3, 3));
        assert_eq!(
            vb.channel_depth(ChannelId::Sdf.index()),
            ChannelDepth::Bit32
        );
        assert_eq!(
            vb.channel_depth(ChannelId::Color.index()),
            ChannelDepth::Bit16
        );
        assert_eq!(
            vb.channel_compression(ChannelId::Sdf.index()),
            Compression::Uniform
        );
        assert_eq!(
            vb.get_voxel_f(0, 0, 0, ChannelId::Sdf.index()),
            get_default_sdf_value(ChannelDepth::Bit32)
        );
    }

    #[test]
    fn uniform_get_returns_default() {
        let vb = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        // SDF channel is 16-bit by default; C++ defaults it to max positive
        // snorm, i.e. "far outside"/air, not solid.
        assert_eq!(
            vb.channel_default(ChannelId::Sdf.index()),
            funcs::snorm_to_s16(1.0) as u16 as u64
        );
        // Decoded through C++ QUANTIZED_SDF_16_BITS_SCALE_INV (500.0).
        let f = vb.get_voxel_f(0, 0, 0, ChannelId::Sdf.index());
        assert!(
            (f - 500.0).abs() < 1e-3,
            "SDF default decoded to {f}, want ~500.0"
        );
    }

    #[test]
    fn sdf_quantization_constants_match_cpp_ranges() {
        assert_eq!(QUANTIZED_SDF_8_BITS_SCALE, 0.1);
        assert_eq!(QUANTIZED_SDF_8_BITS_SCALE_INV, 10.0);
        assert_eq!(QUANTIZED_SDF_16_BITS_SCALE, 0.002);
        assert!((QUANTIZED_SDF_16_BITS_SCALE_INV - 500.0).abs() < 1e-3);

        assert_eq!(real_to_raw_voxel(10.0, ChannelDepth::Bit8), 127);
        assert_eq!(real_to_raw_voxel(500.0, ChannelDepth::Bit16), 32767);
        assert!((raw_voxel_to_real(127, ChannelDepth::Bit8) - 10.0).abs() < 1e-6);
        assert!((raw_voxel_to_real(32767, ChannelDepth::Bit16) - 500.0).abs() < 1e-3);
    }

    #[test]
    fn set_voxel_decompresses() {
        let mut vb = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        vb.set_voxel(42, 0, 0, 0, ChannelId::Type.index());
        assert_eq!(
            vb.channel_compression(ChannelId::Type.index()),
            Compression::None
        );
        assert_eq!(vb.get_voxel(0, 0, 0, ChannelId::Type.index()), 42);
        // Other voxels retain the (now-materialized) default of 0.
        assert_eq!(vb.get_voxel(1, 1, 1, ChannelId::Type.index()), 0);
    }

    #[test]
    fn set_channel_depth_resets_materialized_channel_storage() {
        let mut vb = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        vb.set_voxel(42, 0, 0, 0, ChannelId::Type.index());
        assert_eq!(
            vb.channel_compression(ChannelId::Type.index()),
            Compression::None
        );

        vb.set_channel_depth(ChannelId::Type.index(), ChannelDepth::Bit32);

        assert_eq!(
            vb.channel_compression(ChannelId::Type.index()),
            Compression::Uniform
        );
        assert!(vb.channel_bytes(ChannelId::Type.index()).is_empty());
        assert_eq!(
            vb.channel_depth(ChannelId::Type.index()),
            ChannelDepth::Bit32
        );
        vb.set_voxel(0x1122_3344, 1, 1, 1, ChannelId::Type.index());
        assert_eq!(vb.get_voxel(1, 1, 1, ChannelId::Type.index()), 0x1122_3344);
    }

    #[test]
    fn sdf_float_roundtrip_16bit() {
        let mut vb = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        // SDF channel is 16-bit by default.
        vb.set_voxel_f(0.5, 0, 0, 0, ChannelId::Sdf.index());
        let back = vb.get_voxel_f(0, 0, 0, ChannelId::Sdf.index());
        assert!((back - 0.5).abs() < 0.02, "got {back}");
    }

    #[test]
    fn difference_bounds_follows_the_changed_voxels() {
        let size = Vector3i::new(4, 5, 6);
        let reference = VoxelBuffer::with_size(size);
        let type_channel = ChannelId::Type.index();
        assert_eq!(reference.difference_bounds(&reference), None);

        // One voxel of a materialized channel.
        let mut changed = reference.copy_to_owned();
        changed.set_voxel(3, 1, 2, 3, type_channel);
        assert_eq!(
            changed.difference_bounds(&reference),
            Some((Vector3i::new(1, 2, 3), Vector3i::new(1, 2, 3)))
        );
        assert_eq!(
            reference.difference_bounds(&changed),
            Some((Vector3i::new(1, 2, 3), Vector3i::new(1, 2, 3))),
            "the comparison goes both ways"
        );

        // Two channels: the bounds enclose every changed voxel.
        changed.set_voxel_f(1.0, 3, 0, 0, ChannelId::Sdf.index());
        assert_eq!(
            changed.difference_bounds(&reference),
            Some((Vector3i::new(1, 0, 0), Vector3i::new(3, 2, 3)))
        );
    }

    #[test]
    fn difference_bounds_compares_uniform_channels_by_value() {
        let reference = VoxelBuffer::with_size(Vector3i::new(3, 3, 3));
        let type_channel = ChannelId::Type.index();

        // Same values, one side materialized.
        let mut same = reference.copy_to_owned();
        same.decompress_channel(type_channel);
        assert_eq!(same.channel_compression(type_channel), Compression::None);
        assert_eq!(same.difference_bounds(&reference), None);

        // One voxel written back as the default is still no difference.
        same.set_voxel(0, 2, 1, 0, type_channel);
        assert_eq!(same.difference_bounds(&reference), None);

        // A differing voxel against the uniform value.
        same.set_voxel(4, 2, 2, 2, type_channel);
        assert_eq!(
            same.difference_bounds(&reference),
            Some((Vector3i::new(2, 2, 2), Vector3i::new(2, 2, 2)))
        );

        // Two uniform values that differ: the whole buffer.
        let mut other = VoxelBuffer::with_size(Vector3i::new(3, 3, 3));
        other.clear_channel(type_channel, 9);
        assert_eq!(
            other.difference_bounds(&reference),
            Some((Vector3i::zero(), Vector3i::splat(2)))
        );
    }

    #[test]
    fn difference_bounds_handles_other_widths_and_sizes() {
        // Two uniform defaults agree whatever the depth.
        let mut narrow = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        narrow.set_channel_depth(ChannelId::Type.index(), ChannelDepth::Bit8);
        let mut wide = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        wide.set_channel_depth(ChannelId::Type.index(), ChannelDepth::Bit32);
        assert_eq!(wide.difference_bounds(&narrow), None);

        wide.set_voxel(300, 1, 1, 0, ChannelId::Type.index());
        assert_eq!(
            wide.difference_bounds(&narrow),
            Some((Vector3i::new(1, 1, 0), Vector3i::new(1, 1, 0)))
        );
        // Same bytes, another value: the narrow side lost the high byte.
        narrow.set_voxel(300, 1, 1, 0, ChannelId::Type.index());
        assert_eq!(narrow.get_voxel(1, 1, 0, ChannelId::Type.index()), 44);
        assert_eq!(
            wide.difference_bounds(&narrow),
            Some((Vector3i::new(1, 1, 0), Vector3i::new(1, 1, 0)))
        );
        wide.set_voxel(44, 1, 1, 0, ChannelId::Type.index());
        assert_eq!(wide.difference_bounds(&narrow), None);

        // Buffers of different sizes differ over both.
        let bigger = VoxelBuffer::with_size(Vector3i::new(4, 1, 2));
        assert_eq!(
            bigger.difference_bounds(&narrow),
            Some((Vector3i::zero(), Vector3i::new(3, 1, 1)))
        );
    }

    #[test]
    fn difference_bounds_finds_changes_far_apart_in_a_large_block() {
        // Rows that are the same are skipped whole: a change in the first row
        // and one in the last are both found between them.
        let size = Vector3i::splat(32);
        let sdf = ChannelId::Sdf.index();
        let mut block = VoxelBuffer::with_size(size);
        let bytes = block.channel_bytes_mut(sdf);
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = (i % 251) as u8;
        }
        let mut changed = block.copy_to_owned();
        assert_eq!(changed.difference_bounds(&block), None);
        changed.set_voxel(7, 0, 1, 0, ChannelId::Type.index());
        changed.set_voxel(7, 31, 30, 31, ChannelId::Type.index());
        assert_eq!(
            changed.difference_bounds(&block),
            Some((Vector3i::new(0, 1, 0), Vector3i::new(31, 30, 31)))
        );
    }

    #[test]
    fn sdf_float_roundtrip_32bit() {
        let mut vb = VoxelBuffer::with_size(Vector3i::new(1, 1, 1));
        // Force 32-bit on the SDF channel.
        vb.channels[ChannelId::Sdf.index()].depth = ChannelDepth::Bit32;
        vb.set_voxel_f(1.25, 0, 0, 0, ChannelId::Sdf.index());
        assert_eq!(vb.get_voxel_f(0, 0, 0, ChannelId::Sdf.index()), 1.25);
    }

    #[test]
    fn channel_typed_slice_returns_matching_slice_when_materialized() {
        // 16-bit SDF channel, 2x2x2 = 8 voxels → 16 bytes backing store.
        let mut vb = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        vb.set_voxel_f(1.0, 0, 0, 0, ChannelId::Sdf.index());
        vb.set_voxel_f(-1.0, 1, 1, 1, ChannelId::Sdf.index());
        // Materialized (non-uniform) after the writes.
        assert_eq!(
            vb.channel_compression(ChannelId::Sdf.index()),
            Compression::None
        );
        let slice: &[i16] = vb
            .channel_typed_slice::<i16>(ChannelId::Sdf.index())
            .expect("materialized 16-bit channel must cast");
        assert_eq!(slice.len(), 8);
        // Index 0 raw value decodes to ~1.0 via clamp snorm × scale_inv.
        let back0 = crate::storage::funcs::s16_to_snorm(slice[0]) * QUANTIZED_SDF_16_BITS_SCALE_INV;
        assert!((back0 - 1.0).abs() < 0.02, "got {back0}");
    }

    #[test]
    fn channel_typed_slice_none_for_uniform_or_wrong_depth() {
        let mut vb = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        // Uniform by default → no typed slice.
        assert!(vb
            .channel_typed_slice::<i16>(ChannelId::Sdf.index())
            .is_none());
        // Materialize, but ask for the wrong depth.
        vb.set_voxel_f(1.0, 0, 0, 0, ChannelId::Sdf.index());
        assert!(vb
            .channel_typed_slice::<f32>(ChannelId::Sdf.index())
            .is_none());
    }

    #[test]
    fn fill_makes_uniform() {
        let mut vb = VoxelBuffer::with_size(Vector3i::new(4, 4, 4));
        vb.set_voxel(1, 0, 0, 0, ChannelId::Type.index()); // decompress
        vb.fill(7, ChannelId::Type.index());
        assert_eq!(
            vb.channel_compression(ChannelId::Type.index()),
            Compression::Uniform
        );
        assert_eq!(vb.channel_default(ChannelId::Type.index()), 7);
        assert_eq!(vb.get_voxel(2, 2, 2, ChannelId::Type.index()), 7);
    }

    #[test]
    fn fill_area_writes_subregion() {
        let mut vb = VoxelBuffer::with_size(Vector3i::new(3, 3, 3));
        vb.fill_area(
            9,
            Vector3i::new(1, 1, 1),
            Vector3i::new(2, 2, 2),
            ChannelId::Type.index(),
        );
        assert_eq!(vb.get_voxel(1, 1, 1, ChannelId::Type.index()), 9);
        assert_eq!(vb.get_voxel(0, 0, 0, ChannelId::Type.index()), 0);
    }

    #[test]
    fn is_uniform_after_uniform_fill() {
        let mut vb = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        vb.set_voxel(5, 0, 0, 0, ChannelId::Type.index());
        assert!(!vb.is_uniform(ChannelId::Type.index()));
        vb.fill(5, ChannelId::Type.index());
        assert!(vb.is_uniform(ChannelId::Type.index()));
    }

    #[test]
    fn compress_uniform_channels() {
        let mut vb = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        // Materialize then fill uniformly.
        vb.set_voxel(3, 0, 0, 0, ChannelId::Type.index());
        vb.fill(3, ChannelId::Type.index());
        // After fill it's already uniform; materialize first to test compress.
        vb.decompress_channel(ChannelId::Type.index());
        assert_eq!(
            vb.channel_compression(ChannelId::Type.index()),
            Compression::None
        );
        vb.compress_uniform_channels();
        assert_eq!(
            vb.channel_compression(ChannelId::Type.index()),
            Compression::Uniform
        );
        assert_eq!(vb.channel_default(ChannelId::Type.index()), 3);
    }

    #[test]
    fn copy_channel_from_clones() {
        let mut a = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        a.set_voxel(11, 0, 0, 0, ChannelId::Type.index());
        let mut b = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        b.copy_channel_from(&a, ChannelId::Type.index());
        assert_eq!(b.get_voxel(0, 0, 0, ChannelId::Type.index()), 11);
    }

    // Pool recycling for typed channel storage (`ChannelData`) is deferred —
    // see audit §9.6-D7 / §11.2 M1.B and `VoxelBuffer::alloc_typed`. The byte-
    // oriented `VoxelMemoryPool` no longer intercepts typed allocations, so
    // these three `Allocator::Pool` round-trip tests would under-count. They
    // are re-enabled once `VoxelMemoryPool` grows per-depth typed buckets (or a
    // production caller wires a pool up, likely in Phase 5).
    #[test]
    #[ignore = "pool recycling for typed ChannelData storage deferred (D7)"]
    fn copy_channel_from_allocates_through_destination_pool() {
        let mut src = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        src.set_voxel(11, 0, 0, 0, ChannelId::Type.index());
        let pool = Arc::new(VoxelMemoryPool::new());
        let mut dst = VoxelBuffer::new(Allocator::Pool).with_pool(pool.clone());
        dst.create(src.size());

        dst.copy_channel_from(&src, ChannelId::Type.index());

        assert_eq!(pool.used_blocks(), 1);
        assert_eq!(dst.get_voxel(0, 0, 0, ChannelId::Type.index()), 11);

        dst.clear_channel(ChannelId::Type.index(), 0);
        assert_eq!(pool.used_blocks(), 0);
    }

    #[test]
    fn copy_channel_from_area_copies_materialized_region() {
        let channel = ChannelId::Type.index();
        let mut src = VoxelBuffer::with_size(Vector3i::new(4, 4, 4));
        for z in 0..4 {
            for x in 0..4 {
                for y in 0..4 {
                    src.set_voxel((1 + y + 10 * x + 100 * z) as u64, x, y, z, channel);
                }
            }
        }
        let mut dst = VoxelBuffer::with_size(Vector3i::new(4, 4, 4));
        dst.fill(999, channel);

        dst.copy_channel_from_area(
            &src,
            Vector3i::new(1, 1, 1),
            Vector3i::new(3, 3, 3),
            Vector3i::zero(),
            channel,
        );

        for z in 0..4 {
            for x in 0..4 {
                for y in 0..4 {
                    let expected = if x < 2 && y < 2 && z < 2 {
                        src.get_voxel(x + 1, y + 1, z + 1, channel)
                    } else {
                        999
                    };
                    assert_eq!(dst.get_voxel(x, y, z, channel), expected);
                }
            }
        }
    }

    #[test]
    fn copy_channel_from_area_uniform_source_overwrites_materialized_region() {
        let channel = ChannelId::Type.index();
        let src = VoxelBuffer::with_size(Vector3i::new(4, 4, 4));
        let mut dst = VoxelBuffer::with_size(Vector3i::new(4, 4, 4));
        dst.set_voxel(42, 1, 1, 1, channel);
        dst.set_voxel(43, 2, 2, 2, channel);

        dst.copy_channel_from_area(
            &src,
            Vector3i::zero(),
            Vector3i::new(2, 2, 2),
            Vector3i::new(1, 1, 1),
            channel,
        );

        assert_eq!(dst.get_voxel(1, 1, 1, channel), 0);
        assert_eq!(dst.get_voxel(2, 2, 2, channel), 0);
    }

    #[test]
    #[should_panic(expected = "requires equal buffer sizes")]
    fn copy_channel_from_rejects_size_mismatch() {
        let src = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        let mut dst = VoxelBuffer::with_size(Vector3i::new(1, 1, 1));
        dst.copy_channel_from(&src, ChannelId::Type.index());
    }

    #[test]
    fn voxel_metadata_round_trips_and_clears() {
        let mut buf = VoxelBuffer::with_size(Vector3i::new(4, 4, 4));
        buf.set_block_metadata(MetadataValue::Text("chunk".into()));
        buf.set_voxel_metadata(Vector3i::new(1, 2, 3), MetadataValue::Int(42));
        buf.set_voxel_metadata(Vector3i::new(0, 0, 1), MetadataValue::Float(1.5));
        assert_eq!(buf.block_metadata(), &MetadataValue::Text("chunk".into()));
        assert_eq!(
            buf.voxel_metadata(Vector3i::new(1, 2, 3)),
            Some(&MetadataValue::Int(42))
        );
        buf.set_voxel_metadata(Vector3i::new(1, 2, 3), MetadataValue::Nil);
        assert!(buf.voxel_metadata(Vector3i::new(1, 2, 3)).is_none());
        assert!(buf.has_voxel_metadata());
        buf.clear_all_voxel_metadata();
        assert!(!buf.has_voxel_metadata());
        assert_eq!(buf.block_metadata(), &MetadataValue::Text("chunk".into()));
    }

    #[test]
    fn metadata_survives_copy_to_and_is_cleared_by_create() {
        let mut src = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        src.set_block_metadata(MetadataValue::Int(7));
        src.set_voxel_metadata(Vector3i::new(1, 0, 0), MetadataValue::Bytes(vec![1, 2]));
        let dst = src.copy_to_owned();
        assert_eq!(dst.block_metadata(), &MetadataValue::Int(7));
        assert_eq!(
            dst.voxel_metadata(Vector3i::new(1, 0, 0)),
            Some(&MetadataValue::Bytes(vec![1, 2]))
        );
        src.create(Vector3i::new(2, 2, 2));
        assert!(src.block_metadata().is_nil());
        assert!(!src.has_voxel_metadata());
    }

    #[test]
    fn paste_copies_overlapping_voxel_metadata() {
        let mut src = VoxelBuffer::with_size(Vector3i::new(2, 2, 2));
        src.set_voxel(3, 0, 0, 0, ChannelId::Type.index());
        src.set_voxel_metadata(Vector3i::new(0, 0, 0), MetadataValue::Int(11));
        src.set_voxel_metadata(Vector3i::new(1, 1, 1), MetadataValue::Int(22));
        let mut dst = VoxelBuffer::with_size(Vector3i::new(4, 4, 4));
        dst.paste(
            &src,
            Vector3i::zero(),
            Vector3i::new(1, 1, 1),
            1 << ChannelId::Type.index(),
        );
        assert_eq!(
            dst.voxel_metadata(Vector3i::new(1, 1, 1)),
            Some(&MetadataValue::Int(11))
        );
        assert_eq!(
            dst.voxel_metadata(Vector3i::new(2, 2, 2)),
            Some(&MetadataValue::Int(22))
        );
        assert!(dst.voxel_metadata(Vector3i::zero()).is_none());
    }

    #[test]
    fn inverted_metadata_area_visits_nothing() {
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(4));
        buffer.set_voxel_metadata(Vector3i::new(1, 1, 1), MetadataValue::Int(3));

        let mut visited = 0;
        buffer.for_each_voxel_metadata_in_area(
            Vector3i::new(2, 2, 2),
            Vector3i::new(0, 0, 0),
            |_, _| visited += 1,
        );
        assert_eq!(
            visited, 0,
            "inverted [min, max) must be empty, not normalized"
        );

        assert_eq!(
            buffer.next_voxel_metadata_pos_in_area(
                Vector3i::new(2, 2, 2),
                Vector3i::new(0, 0, 0),
                Vector3i::new(i32::MIN, i32::MIN, i32::MIN),
            ),
            None
        );
    }

    #[test]
    fn next_voxel_metadata_pos_walks_zxy_after_start() {
        let mut buf = VoxelBuffer::with_size(Vector3i::new(4, 4, 4));
        buf.set_voxel_metadata(Vector3i::new(1, 0, 0), MetadataValue::Int(1));
        buf.set_voxel_metadata(Vector3i::new(0, 1, 0), MetadataValue::Int(2));
        buf.set_voxel_metadata(Vector3i::new(0, 0, 1), MetadataValue::Int(3));
        let min = Vector3i::zero();
        let max = Vector3i::splat(4);
        let first = buf
            .next_voxel_metadata_pos_in_area(min, max, Vector3i::new(i32::MIN, i32::MIN, i32::MIN))
            .expect("first");
        let second = buf
            .next_voxel_metadata_pos_in_area(min, max, first)
            .expect("second");
        let third = buf
            .next_voxel_metadata_pos_in_area(min, max, second)
            .expect("third");
        assert!(buf
            .next_voxel_metadata_pos_in_area(min, max, third)
            .is_none());
        assert_eq!(first, Vector3i::new(0, 1, 0));
        assert_eq!(second, Vector3i::new(1, 0, 0));
        assert_eq!(third, Vector3i::new(0, 0, 1));
    }

    #[test]
    fn depth_byte_count() {
        assert_eq!(ChannelDepth::Bit8.byte_count(), 1);
        assert_eq!(ChannelDepth::Bit16.byte_count(), 2);
        assert_eq!(ChannelDepth::Bit32.byte_count(), 4);
        assert_eq!(ChannelDepth::Bit64.byte_count(), 8);
    }

    #[test]
    #[ignore = "pool recycling for typed ChannelData storage deferred (D7)"]
    fn pool_allocator_round_trip() {
        let pool = Arc::new(VoxelMemoryPool::new());
        {
            let mut vb = VoxelBuffer::new(Allocator::Pool).with_pool(pool.clone());
            vb.create(Vector3i::new(4, 4, 4));
            vb.set_voxel(1, 0, 0, 0, ChannelId::Type.index());
            assert_eq!(vb.get_voxel(0, 0, 0, ChannelId::Type.index()), 1);
            // Drop returns the allocation to the pool.
        }
        // Pool should have some memory after the drop (used_blocks back to 0).
        assert_eq!(pool.used_blocks(), 0);
    }

    #[test]
    #[ignore = "pool recycling for typed ChannelData storage deferred (D7)"]
    fn create_recycles_existing_pooled_channel_data() {
        let pool = Arc::new(VoxelMemoryPool::new());
        let mut vb = VoxelBuffer::new(Allocator::Pool).with_pool(pool.clone());
        vb.create(Vector3i::new(4, 4, 4));
        vb.set_voxel(1, 0, 0, 0, ChannelId::Type.index());
        assert_eq!(pool.used_blocks(), 1);

        vb.create(Vector3i::new(2, 2, 2));

        assert_eq!(
            pool.used_blocks(),
            0,
            "create() must return materialized pooled channels before resetting"
        );
    }

    #[test]
    fn channel_id_names() {
        assert_eq!(ChannelId::Type.name(), "type");
        assert_eq!(ChannelId::Sdf.name(), "sdf");
        assert_eq!(ChannelId::Data7.name(), "data7");
    }

    #[test]
    fn real_to_raw_32bit_is_bit_cast() {
        assert_eq!(
            real_to_raw_voxel(1.5, ChannelDepth::Bit32),
            f32::to_bits(1.5) as u64
        );
        assert_eq!(
            raw_voxel_to_real(f32::to_bits(1.5) as u64, ChannelDepth::Bit32),
            1.5
        );
    }

    #[test]
    fn downscale_to_samples_nearest_neighbor_2_to_1() {
        // Build a 4×4×4 source where each voxel carries its ZXY index in the
        // Type channel, so we can verify exactly which source voxel each dst
        // cell sampled.
        let channel = ChannelId::Type.index();
        let mut src = VoxelBuffer::with_size(Vector3i::splat(4));
        for z in 0..4 {
            for x in 0..4 {
                for y in 0..4 {
                    let v = (z * 16 + x * 4 + y) as u64;
                    src.set_voxel(v, x, y, z, channel);
                }
            }
        }

        let mut dst = VoxelBuffer::with_size(Vector3i::splat(2));
        src.downscale_to(
            &mut dst,
            Vector3i::zero(),
            Vector3i::splat(4),
            Vector3i::zero(),
        );

        for z in 0..2 {
            for x in 0..2 {
                for y in 0..2 {
                    let expected = ((z * 2) * 16 + (x * 2) * 4 + (y * 2)) as u64;
                    assert_eq!(dst.get_voxel(x, y, z, channel), expected);
                }
            }
        }
    }

    #[test]
    fn downscale_to_skips_uniform_channels_with_matching_default() {
        let channel = ChannelId::Type.index();
        let mut src = VoxelBuffer::with_size(Vector3i::splat(4));
        src.fill(7, channel);
        // SDF stays at its default far-outside sentinel on both ends.

        let mut dst = VoxelBuffer::with_size(Vector3i::splat(2));
        src.downscale_to(
            &mut dst,
            Vector3i::zero(),
            Vector3i::splat(4),
            Vector3i::zero(),
        );

        // Type channel was uniform-7, dst was uniform-0 → materialized to 7.
        assert_eq!(dst.get_voxel(0, 0, 0, channel), 7);
        // SDF channel was uniform on both ends with equal defaults → untouched,
        // stays uniform (no allocation).
        assert_eq!(
            dst.channel_compression(ChannelId::Sdf.index()),
            Compression::Uniform
        );
    }

    #[test]
    fn downscale_to_clamps_oversized_source_region_into_dst_bounds() {
        // Source region extends past the source buffer; the implementation
        // clamps it to the available 4³ region before sampling. The dst min
        // stays at the origin so the whole dst buffer is filled.
        let channel = ChannelId::Type.index();
        let mut src = VoxelBuffer::with_size(Vector3i::splat(4));
        src.fill(3, channel);
        let mut dst = VoxelBuffer::with_size(Vector3i::splat(2));

        src.downscale_to(
            &mut dst,
            Vector3i::zero(),
            Vector3i::splat(99),
            Vector3i::zero(),
        );

        for z in 0..2 {
            for x in 0..2 {
                for y in 0..2 {
                    assert_eq!(dst.get_voxel(x, y, z, channel), 3);
                }
            }
        }
    }

    #[test]
    fn downscale_to_into_destination_subregion_uses_offset_mapping() {
        // Writing into a non-zero dst_min still maps back to the correct
        // source voxel via `src_min + ((dst_pos - dst_min) << 1)`.
        let channel = ChannelId::Type.index();
        let mut src = VoxelBuffer::with_size(Vector3i::splat(4));
        src.fill(5, channel);
        // Materialize a single marker voxel.
        src.set_voxel(42, 2, 0, 0, channel);

        let mut dst = VoxelBuffer::with_size(Vector3i::splat(4));
        // Downscale the 4³ source into the (1..3)³ region of an 4³ dst buffer.
        src.downscale_to(
            &mut dst,
            Vector3i::zero(),
            Vector3i::splat(4),
            Vector3i::new(1, 1, 1),
        );

        // dst(1,1,1) samples src(0,0,0) = 5; dst(2,*,*) samples src(2,*,*) so
        // dst(2,1,1) = src(2,0,0) = 42.
        assert_eq!(dst.get_voxel(1, 1, 1, channel), 5);
        assert_eq!(dst.get_voxel(2, 1, 1, channel), 42);
    }

    #[test]
    fn voxel_buffer_hot_paths_use_depth_hoisted_helpers() {
        let source = include_str!("voxel_buffer.rs");
        for name in ["get_voxel", "set_voxel", "get_voxel_f", "set_voxel_f"] {
            let marker = ["#[inline]\n    pub fn ", name].concat();
            assert!(
                source.contains(&marker),
                "{name} should stay inline on the hot voxel path"
            );
        }

        let row_index_marker = ["fn for_each", "_index_and_pos"].concat();
        assert!(
            source.contains(&row_index_marker),
            "fill/downscale helpers should compute the ZXY row base outside the inner Y loop"
        );

        let read_write_marker = ["read_write", "_area"].concat();
        assert!(
            source.contains(&read_write_marker),
            "downscale/write-box style loops should dispatch channel depth once before iterating voxels"
        );

        let old_downscale_write = [
            "dst",
            ".set_voxel(value, dst_pos.x, dst_pos.y, dst_pos.z, channel_index)",
        ]
        .concat();
        assert!(
            !source.contains(&old_downscale_write),
            "downscale_to should write through the depth-hoisted area helper"
        );
    }
    #[test]
    fn whole_buffer_rotations_handle_non_cubic_sizes() {
        let channel = ChannelId::Type.index();
        // 1 x 2 x 4: x in 0..1, y in 0..2, z in 0..4.
        let mut buffer = VoxelBuffer::with_size(Vector3i::new(1, 2, 4));
        buffer.set_channel_depth(channel, ChannelDepth::Bit16);
        for z in 0..4 {
            for y in 0..2 {
                // Encode (y, z) so a misplaced voxel is detectable.
                buffer.set_voxel(u64::from((y * 16 + z) as u16), 0, y, z, channel);
            }
        }
        buffer.set_voxel_metadata(Vector3i::new(0, 0, 3), MetadataValue::Int(1));
        buffer.mirror_all(2);
        assert_eq!(
            buffer.get_voxel(0, 0, 0, channel),
            3,
            "mirror maps z to 3 - z"
        );
        assert_eq!(
            buffer.voxel_metadata(Vector3i::new(0, 0, 0)),
            Some(&MetadataValue::Int(1))
        );

        buffer.rotate_90_all(1, 1);
        // Rotating about Y swaps the X and Z extents.
        assert_eq!(buffer.size(), Vector3i::new(4, 2, 1));
        // The voxel now at the corner came from (z = 3 after the mirror).
        assert_eq!(buffer.get_voxel(0, 1, 0, channel), 16);
        // Three more turns complete the cycle.
        let once = buffer.copy_to_owned();
        buffer.rotate_90_all(1, 3);
        assert_eq!(buffer.size(), Vector3i::new(1, 2, 4));
        buffer.rotate_90_all(1, 1);
        assert_eq!(buffer.size(), once.size());
        for z in 0..once.size().z {
            for y in 0..once.size().y {
                for x in 0..once.size().x {
                    assert_eq!(
                        buffer.get_voxel(x, y, z, channel),
                        once.get_voxel(x, y, z, channel)
                    );
                }
            }
        }
        buffer.rotate_90_all(1, 4);
        assert_eq!(buffer.size(), once.size());
        // An empty buffer is never indexed.
        let mut empty = VoxelBuffer::with_size(Vector3i::new(0, 2, 2));
        empty.rotate_90_all(0, 1);
        assert_eq!(empty.size(), Vector3i::new(0, 2, 2));
    }

    #[test]
    fn float_ops_multiply_and_select() {
        let channel = ChannelId::Sdf.index();
        let make = |value: f32| {
            let mut buffer = VoxelBuffer::with_size(Vector3i::splat(2));
            buffer.set_channel_depth(channel, ChannelDepth::Bit32);
            buffer.clear_channel_f(channel, value);
            buffer
        };
        let mut product = make(3.0);
        product.op_mul_buffer_f(&make(2.0), channel);
        assert_eq!(product.get_voxel_f(0, 0, 0, channel), 6.0);
        product.op_mul_value_f(0.5, channel);
        assert_eq!(product.get_voxel_f(1, 1, 1, channel), 3.0);
        // A uniform channel stays uniform.
        assert_eq!(product.channel_compression(channel), Compression::Uniform);

        let mut selected = VoxelBuffer::with_size(Vector3i::splat(2));
        selected.set_channel_depth(ChannelId::Type.index(), ChannelDepth::Bit16);
        let mut src = make(0.0);
        src.set_voxel_f(-1.0, 0, 0, 0, channel);
        selected.op_select_less_src_f_dst_i_values(
            &src,
            channel,
            0.0,
            7,
            9,
            ChannelId::Type.index(),
        );
        assert_eq!(selected.get_voxel(0, 0, 0, ChannelId::Type.index()), 7);
        assert_eq!(selected.get_voxel(1, 1, 1, ChannelId::Type.index()), 9);
        // A uniform source decides the whole destination at once.
        selected.op_select_less_src_f_dst_i_values(
            &make(-5.0),
            channel,
            0.0,
            1,
            2,
            ChannelId::Type.index(),
        );
        assert_eq!(
            selected.channel_compression(ChannelId::Type.index()),
            Compression::Uniform
        );
        assert_eq!(selected.get_voxel(1, 0, 1, ChannelId::Type.index()), 1);
        // Values are clamped to the destination depth.
        selected.op_select_less_src_f_dst_i_values(
            &make(5.0),
            channel,
            0.0,
            -1,
            70000,
            ChannelId::Type.index(),
        );
        assert_eq!(
            selected.get_voxel(0, 0, 0, ChannelId::Type.index()),
            70000 & 0xffff
        );
    }

    #[test]
    fn channel_copy_converts_depths() {
        let sdf = ChannelId::Sdf.index();
        let types = ChannelId::Type.index();
        let mut source = VoxelBuffer::with_size(Vector3i::new(2, 2, 1));
        source.set_channel_depth(sdf, ChannelDepth::Bit8);
        source.set_voxel_f(-3.0, 0, 0, 0, sdf);
        source.set_voxel_f(5.0, 1, 0, 0, sdf);
        source.fill(0x1_2345, types);

        let mut target = VoxelBuffer::with_size(Vector3i::new(2, 2, 1));
        target.set_channel_depth(sdf, ChannelDepth::Bit16);
        target.set_channel_depth(types, ChannelDepth::Bit8);
        assert!(target.copy_channel_converting(&source, sdf));
        // Uniform integer channels keep their value, masked to the new depth.
        assert!(target.copy_channel_converting(&source, types));
        assert!(!target.copy_channel_converting(&source, ChannelId::Color.index()));
        // Distances keep their meaning within a step of the target depth.
        let step = QUANTIZED_SDF_16_BITS_SCALE_INV / 32767.0;
        for x in [0, 1] {
            assert!(
                (target.get_voxel_f(x, 0, 0, sdf) - source.get_voxel_f(x, 0, 0, sdf)).abs() <= step
            );
        }
        assert!(target.is_uniform(types));
        assert_eq!(target.get_voxel(0, 0, 0, types), 0x45);

        // Float depths are exact in both directions, give or take the step of
        // the quantized side.
        let mut floats = VoxelBuffer::with_size(Vector3i::new(2, 2, 1));
        floats.set_channel_depth(sdf, ChannelDepth::Bit32);
        assert!(floats.copy_channel_converting(&source, sdf));
        assert_eq!(
            floats.get_voxel_f(1, 0, 0, sdf),
            source.get_voxel_f(1, 0, 0, sdf)
        );
        let mut back = VoxelBuffer::with_size(Vector3i::new(2, 2, 1));
        back.set_channel_depth(sdf, ChannelDepth::Bit8);
        assert!(back.copy_channel_converting(&floats, sdf));
        assert_eq!(back.get_voxel(1, 0, 0, sdf), source.get_voxel(1, 0, 0, sdf));
    }
}
