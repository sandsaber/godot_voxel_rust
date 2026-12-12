//! Additional Godot classes for voxel-core types.
//!
//! `VoxelBufferGD` exposes a VoxelBuffer as a Godot RefCounted.
//! `VoxelInstancerGD` is a Node3D for scatter-based instance placement.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use crate::graph_function::sample_sdf;
use crate::instancer_body::{Attachment, VoxelInstancerRigidBodyGD};
use crate::resources3::MAX_MESH_LODS;
use godot::builtin::StringName;
use godot::classes::image::Format as ImageFormat;
use godot::classes::multi_mesh::TransformFormat;
use godot::classes::{
    BoxMesh, CollisionShape3D, Image, Material, Mesh, MeshInstance3D, MultiMesh,
    MultiMeshInstance3D, Node, Node3D, Shape3D,
};
use godot::prelude::*;
use voxel_core::edition::voxel_tool::SdfRayHit;
use voxel_core::generators::graph::function::FunctionError;
use voxel_core::generators::graph::function::GraphFunction;
use voxel_core::generators::graph::{CompiledGraph, Graph, GraphPort, NodeKind};
use voxel_core::instancing::collision::{
    collider_range, colliders_wanted, distance_squared_to_block, ColliderRange,
};
use voxel_core::instancing::scatter::{InstanceGenerator, RandomScatterGenerator, UpMode};
use voxel_core::instancing::{BlockInstanceData, InstanceLibrary, InstanceMeshType, ScatterConfig};
use voxel_core::math::vector3::math as v3;
use voxel_core::math::{Box3i, Vector3f, Vector3i};
use voxel_core::storage::{ChannelDepth, ChannelId, MetadataValue, VoxelBuffer, VoxelFormat};

pub(crate) const MAX_SCRIPT_ITEMS: usize = 65_536;
pub(crate) const MAX_SCRIPT_VOXELS: u64 = 2_097_152;

pub(crate) fn validate_channel(channel: i32) -> Result<usize, &'static str> {
    let channel = usize::try_from(channel).map_err(|_| "channel must be non-negative")?;
    if channel >= voxel_core::storage::voxel_buffer::MAX_CHANNELS {
        return Err("channel is outside the supported range");
    }
    Ok(channel)
}

pub(crate) fn validate_buffer_size(
    size_x: i32,
    size_y: i32,
    size_z: i32,
) -> Result<Vector3i, &'static str> {
    let maximum = i32::try_from(voxel_core::storage::voxel_buffer::MAX_SIZE)
        .map_err(|_| "core maximum buffer size does not fit i32")?;
    if !(0..=maximum).contains(&size_x)
        || !(0..=maximum).contains(&size_y)
        || !(0..=maximum).contains(&size_z)
    {
        return Err("buffer dimensions must be between zero and MAX_SIZE");
    }
    let width = u64::try_from(size_x).map_err(|_| "buffer width must be non-negative")?;
    let height = u64::try_from(size_y).map_err(|_| "buffer height must be non-negative")?;
    let depth = u64::try_from(size_z).map_err(|_| "buffer depth must be non-negative")?;
    let volume = width
        .checked_mul(height)
        .and_then(|volume| volume.checked_mul(depth))
        .ok_or("buffer volume overflowed")?;
    if volume > MAX_SCRIPT_VOXELS {
        return Err("buffer volume exceeds the script allocation limit");
    }
    Ok(Vector3i::new(size_x, size_y, size_z))
}

pub(crate) fn validate_position(
    position: Vector3i,
    size: Vector3i,
) -> Result<Vector3i, &'static str> {
    if position.x < 0
        || position.y < 0
        || position.z < 0
        || position.x >= size.x
        || position.y >= size.y
        || position.z >= size.z
    {
        return Err("voxel position is outside the buffer");
    }
    Ok(position)
}

pub(crate) fn validate_voxel_value(value: i64) -> Result<u64, &'static str> {
    u64::try_from(value).map_err(|_| "voxel value must be non-negative")
}

/// The script values a metadata entry may hold.
const METADATA_TYPES_MESSAGE: &str = "metadata must be nil, int, float, String, PackedByteArray, bool, Vector2/3/4, Rect2, Plane, Quaternion, AABB, Color, Dictionary, Array, or a packed array";

/// Convert a script value into stored metadata. The mapping follows the
/// value's held type exactly: Godot's Variant conversions are permissive (a
/// Dictionary or Array converts to a byte array, a bool to an int), so a
/// value must never be read through a narrower type.
pub(crate) fn metadata_from_variant(value: &Variant) -> Result<MetadataValue, &'static str> {
    use godot::builtin::VariantType as T;
    match value.get_type() {
        T::NIL => Ok(MetadataValue::Nil),
        T::INT => Ok(MetadataValue::Int(value.to::<i64>())),
        T::FLOAT => Ok(MetadataValue::Float(value.to::<f64>())),
        T::STRING => Ok(MetadataValue::Text(value.to::<GString>().to_string())),
        T::STRING_NAME => Ok(MetadataValue::Text(
            StringName::from_variant(value).to_string(),
        )),
        T::PACKED_BYTE_ARRAY => Ok(MetadataValue::Bytes(
            value.to::<PackedByteArray>().as_slice().to_vec(),
        )),
        // Wide (R7) types: bool, vectors, rect/plane/quaternion/AABB/color,
        // Dictionary, Array, and packed arrays map onto the Variant arm.
        T::BOOL
        | T::VECTOR2
        | T::VECTOR2I
        | T::RECT2
        | T::RECT2I
        | T::VECTOR3
        | T::VECTOR3I
        | T::VECTOR4
        | T::VECTOR4I
        | T::PLANE
        | T::QUATERNION
        | T::AABB
        | T::COLOR
        | T::DICTIONARY
        | T::ARRAY
        | T::PACKED_INT32_ARRAY
        | T::PACKED_INT64_ARRAY
        | T::PACKED_FLOAT32_ARRAY
        | T::PACKED_FLOAT64_ARRAY
        | T::PACKED_STRING_ARRAY
        | T::PACKED_VECTOR2_ARRAY
        | T::PACKED_VECTOR3_ARRAY
        | T::PACKED_COLOR_ARRAY => variant_wire_from_godot(value)
            .map(MetadataValue::Variant)
            .ok_or(METADATA_TYPES_MESSAGE),
        _ => Err(METADATA_TYPES_MESSAGE),
    }
}

pub(crate) fn metadata_to_variant(value: &MetadataValue) -> Variant {
    match value {
        MetadataValue::Nil => Variant::nil(),
        MetadataValue::Int(v) => v.to_variant(),
        MetadataValue::Float(v) => v.to_variant(),
        MetadataValue::Text(v) => GString::from(v.as_str()).to_variant(),
        MetadataValue::Bytes(v) => PackedByteArray::from(v.as_slice()).to_variant(),
        MetadataValue::Variant(v) => variant_wire_to_godot(v),
    }
}

fn variant_wire_to_godot(value: &voxel_core::streams::variant_wire::VariantWireValue) -> Variant {
    use godot::builtin::{Aabb as GAabb, Plane as GPlane, Rect2};
    use voxel_core::streams::variant_wire::VariantWireValue as V;
    match value {
        V::Nil => Variant::nil(),
        V::Bool(b) => b.to_variant(),
        V::Int(i) => i.to_variant(),
        V::Float(f) => f.to_variant(),
        V::Text(s) => GString::from(s.as_str()).to_variant(),
        V::Vector2(v) => godot::builtin::Vector2::new(v[0] as f32, v[1] as f32).to_variant(),
        V::Vector2i(v) => godot::builtin::Vector2i::new(v[0], v[1]).to_variant(),
        V::Rect2(v) => {
            Rect2::from_components(v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32).to_variant()
        }
        V::Rect2i(v) => {
            godot::builtin::Rect2i::from_components(v[0], v[1], v[2], v[3]).to_variant()
        }
        V::Vector3(v) => {
            godot::builtin::Vector3::new(v[0] as f32, v[1] as f32, v[2] as f32).to_variant()
        }
        V::Vector3i(v) => godot::builtin::Vector3i::new(v[0], v[1], v[2]).to_variant(),
        V::Vector4(v) => {
            godot::builtin::Vector4::new(v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32)
                .to_variant()
        }
        V::Vector4i(v) => godot::builtin::Vector4i::new(v[0], v[1], v[2], v[3]).to_variant(),
        V::Plane(v) => GPlane::new(
            godot::builtin::Vector3::new(v[0] as f32, v[1] as f32, v[2] as f32),
            v[3] as f32,
        )
        .to_variant(),
        V::Quaternion(v) => {
            godot::builtin::Quaternion::new(v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32)
                .to_variant()
        }
        V::Aabb(v) => GAabb::new(
            godot::builtin::Vector3::new(v[0] as f32, v[1] as f32, v[2] as f32),
            godot::builtin::Vector3::new(v[3] as f32, v[4] as f32, v[5] as f32),
        )
        .to_variant(),
        V::Color(v) => godot::builtin::Color::from_rgba(v[0], v[1], v[2], v[3]).to_variant(),
        V::Array(items) => {
            let mut arr = VarArray::new();
            for item in items {
                arr.push(&variant_wire_to_godot(item));
            }
            arr.to_variant()
        }
        V::Dictionary(pairs) => {
            let mut dict = VarDictionary::new();
            for (key, value) in pairs {
                let key = variant_wire_to_godot(key);
                let value = variant_wire_to_godot(value);
                dict.set(&key, &value);
            }
            dict.to_variant()
        }
        V::ByteArray(bytes) => PackedByteArray::from(bytes.as_slice()).to_variant(),
        V::Int32Array(items) => PackedInt32Array::from(items.as_slice()).to_variant(),
        V::Int64Array(items) => PackedInt64Array::from(items.as_slice()).to_variant(),
        V::Float32Array(items) => PackedFloat32Array::from(items.as_slice()).to_variant(),
        V::Float64Array(items) => PackedFloat64Array::from(items.as_slice()).to_variant(),
        V::StringArray(items) => {
            PackedStringArray::from_iter(items.iter().map(|s| GString::from(s.as_str())))
                .to_variant()
        }
        V::Vector2Array(items) => PackedVector2Array::from_iter(
            items
                .iter()
                .map(|v| godot::builtin::Vector2::new(v[0] as f32, v[1] as f32)),
        )
        .to_variant(),
        V::Vector3Array(items) => PackedVector3Array::from_iter(
            items
                .iter()
                .map(|v| godot::builtin::Vector3::new(v[0] as f32, v[1] as f32, v[2] as f32)),
        )
        .to_variant(),
        V::ColorArray(items) => PackedColorArray::from_iter(
            items
                .iter()
                .map(|c| godot::builtin::Color::from_rgba(c[0], c[1], c[2], c[3])),
        )
        .to_variant(),
    }
}

/// Convert a Godot Variant into the wide wire representation. Returns `None`
/// for types outside the supported metadata subset.
fn variant_wire_from_godot(
    value: &Variant,
) -> Option<voxel_core::streams::variant_wire::VariantWireValue> {
    variant_wire_from_godot_depth(value, 0)
}

/// Max nesting accepted from GDScript — matches the wire decoder's
/// `DecodeLimits::max_variant_depth` default.
const VARIANT_CONVERSION_MAX_DEPTH: u32 = 64;

fn variant_wire_from_godot_depth(
    value: &Variant,
    depth: u32,
) -> Option<voxel_core::streams::variant_wire::VariantWireValue> {
    use godot::builtin::VariantType as T;
    use voxel_core::streams::variant_wire::VariantWireValue as V;
    if depth > VARIANT_CONVERSION_MAX_DEPTH {
        return None; // cyclic or absurdly nested — reject whole-value
    }
    // Dispatch on the held type: `try_to` alone also accepts Godot's lossy
    // cross-type conversions (bool to int, packed bytes to String...).
    match value.get_type() {
        T::NIL => Some(V::Nil),
        T::BOOL => value.try_to::<bool>().ok().map(V::Bool),
        T::INT => value.try_to::<i64>().ok().map(V::Int),
        T::FLOAT => value.try_to::<f64>().ok().map(V::Float),
        T::STRING => value
            .try_to::<GString>()
            .ok()
            .map(|v| V::Text(v.to_string())),
        T::STRING_NAME => value
            .try_to::<StringName>()
            .ok()
            .map(|v| V::Text(v.to_string())),
        T::VECTOR2 => value
            .try_to::<godot::builtin::Vector2>()
            .ok()
            .map(|v| V::Vector2([v.x as f64, v.y as f64])),
        T::VECTOR2I => value
            .try_to::<godot::builtin::Vector2i>()
            .ok()
            .map(|v| V::Vector2i([v.x, v.y])),
        T::RECT2 => value.try_to::<godot::builtin::Rect2>().ok().map(|v| {
            V::Rect2([
                v.position.x as f64,
                v.position.y as f64,
                v.size.x as f64,
                v.size.y as f64,
            ])
        }),
        T::RECT2I => value
            .try_to::<godot::builtin::Rect2i>()
            .ok()
            .map(|v| V::Rect2i([v.position.x, v.position.y, v.size.x, v.size.y])),
        T::VECTOR3 => value
            .try_to::<godot::builtin::Vector3>()
            .ok()
            .map(|v| V::Vector3([v.x as f64, v.y as f64, v.z as f64])),
        T::VECTOR3I => value
            .try_to::<godot::builtin::Vector3i>()
            .ok()
            .map(|v| V::Vector3i([v.x, v.y, v.z])),
        T::VECTOR4 => value
            .try_to::<godot::builtin::Vector4>()
            .ok()
            .map(|v| V::Vector4([v.x as f64, v.y as f64, v.z as f64, v.w as f64])),
        T::VECTOR4I => value
            .try_to::<godot::builtin::Vector4i>()
            .ok()
            .map(|v| V::Vector4i([v.x, v.y, v.z, v.w])),
        T::PLANE => value.try_to::<godot::builtin::Plane>().ok().map(|v| {
            V::Plane([
                v.normal.x as f64,
                v.normal.y as f64,
                v.normal.z as f64,
                v.d as f64,
            ])
        }),
        T::QUATERNION => value
            .try_to::<godot::builtin::Quaternion>()
            .ok()
            .map(|v| V::Quaternion([v.x as f64, v.y as f64, v.z as f64, v.w as f64])),
        T::AABB => value.try_to::<godot::builtin::Aabb>().ok().map(|v| {
            V::Aabb([
                v.position.x as f64,
                v.position.y as f64,
                v.position.z as f64,
                v.size.x as f64,
                v.size.y as f64,
                v.size.z as f64,
            ])
        }),
        T::COLOR => value
            .try_to::<godot::builtin::Color>()
            .ok()
            .map(|v| V::Color([v.r, v.g, v.b, v.a])),
        T::DICTIONARY => value.try_to::<VarDictionary>().ok().and_then(|dict| {
            let mut pairs = Vec::new();
            for (key, item) in dict.iter_shared() {
                // Unsupported or over-deep contents reject the whole value
                // rather than half-converting it.
                let key = variant_wire_from_godot_depth(&key, depth + 1)?;
                let item = variant_wire_from_godot_depth(&item, depth + 1)?;
                pairs.push((key, item));
            }
            Some(V::Dictionary(pairs))
        }),
        T::ARRAY => value.try_to::<VarArray>().ok().and_then(|array| {
            let mut items = Vec::new();
            for item in array.iter_shared() {
                items.push(variant_wire_from_godot_depth(&item, depth + 1)?);
            }
            Some(V::Array(items))
        }),
        T::PACKED_BYTE_ARRAY => value
            .try_to::<PackedByteArray>()
            .ok()
            .map(|v| V::ByteArray(v.as_slice().to_vec())),
        T::PACKED_INT32_ARRAY => value
            .try_to::<PackedInt32Array>()
            .ok()
            .map(|v| V::Int32Array(v.as_slice().to_vec())),
        T::PACKED_INT64_ARRAY => value
            .try_to::<PackedInt64Array>()
            .ok()
            .map(|v| V::Int64Array(v.as_slice().to_vec())),
        T::PACKED_FLOAT32_ARRAY => value
            .try_to::<PackedFloat32Array>()
            .ok()
            .map(|v| V::Float32Array(v.as_slice().to_vec())),
        T::PACKED_FLOAT64_ARRAY => value
            .try_to::<PackedFloat64Array>()
            .ok()
            .map(|v| V::Float64Array(v.as_slice().to_vec())),
        T::PACKED_STRING_ARRAY => value
            .try_to::<PackedStringArray>()
            .ok()
            .map(|v| V::StringArray(v.as_slice().iter().map(|s| s.to_string()).collect())),
        T::PACKED_VECTOR2_ARRAY => value.try_to::<PackedVector2Array>().ok().map(|v| {
            V::Vector2Array(
                v.as_slice()
                    .iter()
                    .map(|v| [v.x as f64, v.y as f64])
                    .collect(),
            )
        }),
        T::PACKED_VECTOR3_ARRAY => value.try_to::<PackedVector3Array>().ok().map(|v| {
            V::Vector3Array(
                v.as_slice()
                    .iter()
                    .map(|v| [v.x as f64, v.y as f64, v.z as f64])
                    .collect(),
            )
        }),
        T::PACKED_COLOR_ARRAY => value
            .try_to::<PackedColorArray>()
            .ok()
            .map(|v| V::ColorArray(v.as_slice().iter().map(|c| [c.r, c.g, c.b, c.a]).collect())),
        _ => None,
    }
}

pub(crate) fn validate_finite_f64(value: f64) -> Result<f32, &'static str> {
    if !value.is_finite() || value < f64::from(-f32::MAX) || value > f64::from(f32::MAX) {
        return Err("value must be finite and representable as f32");
    }
    Ok(value as f32)
}

fn validate_script_item_count(count: i32) -> Result<usize, &'static str> {
    let count = crate::resources2::validate_nonnegative_count(count)?;
    if count > MAX_SCRIPT_ITEMS {
        return Err("count exceeds the script allocation limit");
    }
    Ok(count)
}

/// Convert a GDScript depth constant (DEPTH_8_BIT etc.) back to a
/// `ChannelDepth`. Returns `None` for out-of-range values. Mirrors the
/// `DEPTH_*` constants exposed to GDScript on `VoxelBufferGD`.
fn channel_depth_from_i64(value: i64) -> Option<voxel_core::storage::ChannelDepth> {
    use voxel_core::storage::ChannelDepth;
    match value {
        x if x == VoxelBufferGD::DEPTH_8_BIT => Some(ChannelDepth::Bit8),
        x if x == VoxelBufferGD::DEPTH_16_BIT => Some(ChannelDepth::Bit16),
        x if x == VoxelBufferGD::DEPTH_32_BIT => Some(ChannelDepth::Bit32),
        x if x == VoxelBufferGD::DEPTH_64_BIT => Some(ChannelDepth::Bit64),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// VoxelBufferGD — RefCounted wrapper around VoxelBuffer
// ---------------------------------------------------------------------------

/// A Godot `RefCounted` wrapping a [`VoxelBuffer`]. Exposes basic voxel
/// read/write to GDScript for testing and procedural generation.
#[derive(GodotClass)]
#[class(base = RefCounted, tool, rename = VoxelBuffer)]
pub struct VoxelBufferGD {
    base: Base<RefCounted>,
    buffer: VoxelBuffer,
}

#[godot_api]
impl IRefCounted for VoxelBufferGD {
    fn init(base: Base<RefCounted>) -> Self {
        // Empty until `create`, like upstream: a stream can then load a block
        // into it and give it the stored size.
        let mut buffer = VoxelBuffer::new(voxel_core::storage::Allocator::Default);
        VoxelFormat::new().configure_buffer(&mut buffer);
        Self { base, buffer }
    }
}

#[godot_api]
impl VoxelBufferGD {
    // ChannelId enum

    /// Channel used to store voxel types. Used by VoxelMesherBlocky.
    #[constant]
    const CHANNEL_TYPE: i64 = 0;

    /// Channel used to store SDF data (signed distance field). Used by
    /// VoxelMesherTransvoxel and other smooth meshers. Values should preferably
    /// be accessed as floats. Negative values are below the isosurface (inside
    /// matter), and positive values are above the surface (outside matter).
    #[constant]
    const CHANNEL_SDF: i64 = 1;

    /// Channel used to store color data. Used by VoxelMesherCubes.
    #[constant]
    const CHANNEL_COLOR: i64 = 2;

    /// Channel used to store material indices. Used with smooth voxels.
    #[constant]
    const CHANNEL_INDICES: i64 = 3;

    /// Channel used to store material weights, when more than one index can be
    /// stored per voxel. Used with smooth voxels.
    #[constant]
    const CHANNEL_WEIGHTS: i64 = 4;

    /// Free channel. Not used by the engine yet.
    #[constant]
    const CHANNEL_DATA5: i64 = 5;

    /// Free channel. Not used by the engine yet.
    #[constant]
    const CHANNEL_DATA6: i64 = 6;

    /// Free channel. Not used by the engine yet.
    #[constant]
    const CHANNEL_DATA7: i64 = 7;

    /// Maximum number of channels a VoxelBuffer can have.
    #[constant]
    const MAX_CHANNELS: i64 = 8;

    // ChannelMask enum

    /// Bitmask with one bit set at the position corresponding to CHANNEL_TYPE.
    #[constant]
    const CHANNEL_TYPE_BIT: i64 = 1;

    /// Bitmask with one bit set at the position corresponding to CHANNEL_SDF.
    #[constant]
    const CHANNEL_SDF_BIT: i64 = 2;

    /// Bitmask with one bit set at the position corresponding to CHANNEL_COLOR.
    #[constant]
    const CHANNEL_COLOR_BIT: i64 = 4;

    /// Bitmask with one bit set at the position corresponding to CHANNEL_INDICES.
    #[constant]
    const CHANNEL_INDICES_BIT: i64 = 8;

    /// Bitmask with one bit set at the position corresponding to CHANNEL_WEIGHTS.
    #[constant]
    const CHANNEL_WEIGHTS_BIT: i64 = 16;

    /// Bitmask with one bit set at the position corresponding to CHANNEL_DATA5.
    #[constant]
    const CHANNEL_DATA5_BIT: i64 = 32;

    /// Bitmask with one bit set at the position corresponding to CHANNEL_DATA6.
    #[constant]
    const CHANNEL_DATA6_BIT: i64 = 64;

    /// Bitmask with one bit set at the position corresponding to CHANNEL_DATA7.
    #[constant]
    const CHANNEL_DATA7_BIT: i64 = 128;

    /// Bitmask with all channel bits set.
    #[constant]
    const ALL_CHANNELS_MASK: i64 = 255;

    // Depth enum

    /// Voxels will be stored with 8 bits. Raw values will range from 0 to 255.
    /// Float values can take 255 values distributed from -10.0 to 10.0. Values
    /// outside the range will be clamped.
    #[constant]
    const DEPTH_8_BIT: i64 = 0;

    /// Voxels will be stored with 16 bits. Raw values will range from 0 to
    /// 65,535. Float values can take 65,535 values distributed from -500.0 to
    /// 500.0. Values outside the range will be clamped.
    #[constant]
    const DEPTH_16_BIT: i64 = 1;

    /// Voxels will be stored with 32 bits. Raw values will range from 0 to
    /// 4,294,967,295, and float values will use regular IEEE 754 representation
    /// (float).
    #[constant]
    const DEPTH_32_BIT: i64 = 2;

    /// Voxels will be stored with 64 bits. Raw values will range from 0 to
    /// 18,446,744,073,709,551,615, and float values will use regular IEEE 754
    /// representation (double).
    #[constant]
    const DEPTH_64_BIT: i64 = 3;

    /// How many depth configuration there are.
    #[constant]
    const DEPTH_COUNT: i64 = 4;

    // Compression enum

    /// The channel is not compressed. Every value is stored individually inside
    /// an array in memory.
    #[constant]
    const COMPRESSION_NONE: i64 = 0;

    /// All voxels of the channel have the same value, so they are stored as one
    /// single value, to save space.
    #[constant]
    const COMPRESSION_UNIFORM: i64 = 1;

    /// How many compression modes there are.
    #[constant]
    const COMPRESSION_COUNT: i64 = 2;

    // Allocator enum

    /// Uses Godot's default memory allocator (at time of writing, it is malloc).
    /// Preferred for occasional buffers with uncommon size, or very large size.
    #[constant]
    const ALLOCATOR_DEFAULT: i64 = 0;

    /// Uses a pool allocator. Can be faster than the default allocator buffers
    /// are created very frequently with similar size. This memory will remain
    /// allocated after use, under the assumption that other buffers will need it
    /// soon after. Does not support very large buffers (greater than 2
    /// megabytes).
    #[constant]
    const ALLOCATOR_POOL: i64 = 1;

    /// How many allocator modes there are.
    #[constant]
    const ALLOCATOR_COUNT: i64 = 2;

    // Uncategorized

    /// Maximum size a buffer can have when serialized. Buffers that contain
    /// uniform-compressed voxels can reach it, but in practice, the limit is
    /// much lower and depends on available memory.
    #[constant]
    const MAX_SIZE: i64 = 65535;

    #[func]
    fn create(&mut self, sx: i32, sy: i32, sz: i32) {
        let Ok(size) = validate_buffer_size(sx, sy, sz) else {
            godot_error!("VoxelBuffer.create: invalid buffer size");
            return;
        };
        self.buffer = VoxelBuffer::with_size(size);
        VoxelFormat::new().configure_buffer(&mut self.buffer);
    }

    #[func]
    fn set_voxel(&mut self, value: i64, x: i32, y: i32, z: i32, #[opt(default = 0)] channel: i32) {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.set_voxel: invalid channel");
            return;
        };
        let Ok(position) = validate_position(Vector3i::new(x, y, z), self.buffer.size()) else {
            godot_error!("VoxelBuffer.set_voxel: position is outside the buffer");
            return;
        };
        let Ok(value) = validate_voxel_value(value) else {
            godot_error!("VoxelBuffer.set_voxel: invalid voxel value");
            return;
        };
        self.buffer
            .set_voxel(value, position.x, position.y, position.z, channel);
    }

    #[func]
    fn get_voxel(&self, x: i32, y: i32, z: i32, #[opt(default = 0)] channel: i32) -> i64 {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.get_voxel: invalid channel");
            return 0;
        };
        let Ok(position) = validate_position(Vector3i::new(x, y, z), self.buffer.size()) else {
            godot_error!("VoxelBuffer.get_voxel: position is outside the buffer");
            return 0;
        };
        match i64::try_from(
            self.buffer
                .get_voxel(position.x, position.y, position.z, channel),
        ) {
            Ok(value) => value,
            Err(_) => {
                godot_error!("VoxelBuffer.get_voxel: voxel value exceeds GDScript integer range");
                0
            }
        }
    }

    #[func]
    fn get_size_x(&self) -> i32 {
        self.buffer.size().x
    }

    #[func]
    fn get_size_y(&self) -> i32 {
        self.buffer.size().y
    }

    #[func]
    fn get_size_z(&self) -> i32 {
        self.buffer.size().z
    }

    #[func]
    fn fill_channel(&mut self, channel: i32, value: i64) {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.fill_channel: invalid channel");
            return;
        };
        let Ok(value) = validate_voxel_value(value) else {
            godot_error!("VoxelBuffer.fill_channel: invalid voxel value");
            return;
        };
        self.buffer.fill(value, channel);
    }

    #[func]
    fn clear_channel(&mut self, channel: i32, value: i64) {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.clear_channel: invalid channel");
            return;
        };
        let Ok(value) = validate_voxel_value(value) else {
            godot_error!("VoxelBuffer.clear_channel: invalid voxel value");
            return;
        };
        self.buffer.clear_channel(channel, value);
    }

    // -----------------------------------------------------------------
    // Canonical pinned VoxelBuffer methods (upstream 5828cbeb).
    // These expose the same names + parameter order as the C++ binding.
    // Voxel-buffer-facing wrappers delegate to voxel-core's VoxelBuffer
    // wherever a native implementation exists, and stub the rest.
    // -----------------------------------------------------------------

    /// Returns the size of the buffer as a `Vector3i`.
    #[func]
    fn get_size(&self) -> godot::builtin::Vector3i {
        let s = self.buffer.size();
        godot::builtin::Vector3i::new(s.x, s.y, s.z)
    }

    /// Returns the raw integer voxel at `position` from the given channel.
    /// Matches the C++ `get_voxel_v(Vector3i, channel)` overload.
    #[func]
    fn get_voxel_v(&self, pos: godot::builtin::Vector3i, #[opt(default = 0)] channel: i32) -> i64 {
        self.get_voxel(pos.x, pos.y, pos.z, channel)
    }

    /// Sets the raw integer voxel at `position` in the given channel.
    /// Matches the C++ `set_voxel_v(value, Vector3i, channel)` overload.
    #[func]
    fn set_voxel_v(
        &mut self,
        value: i64,
        pos: godot::builtin::Vector3i,
        #[opt(default = 0)] channel: i32,
    ) {
        self.set_voxel(value, pos.x, pos.y, pos.z, channel);
    }

    /// Returns the float-interpreted voxel value at the given position.
    #[func]
    fn get_voxel_f(&self, x: i32, y: i32, z: i32, #[opt(default = 0)] channel: i32) -> f32 {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.get_voxel_f: invalid channel");
            return 0.0;
        };
        let Ok(position) = validate_position(Vector3i::new(x, y, z), self.buffer.size()) else {
            godot_error!("VoxelBuffer.get_voxel_f: position is outside the buffer");
            return 0.0;
        };
        self.buffer
            .get_voxel_f(position.x, position.y, position.z, channel)
    }

    /// Sets the voxel value at the given position from a float.
    #[func]
    fn set_voxel_f(
        &mut self,
        value: f32,
        x: i32,
        y: i32,
        z: i32,
        #[opt(default = 0)] channel: i32,
    ) {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.set_voxel_f: invalid channel");
            return;
        };
        let Ok(position) = validate_position(Vector3i::new(x, y, z), self.buffer.size()) else {
            godot_error!("VoxelBuffer.set_voxel_f: position is outside the buffer");
            return;
        };
        if !value.is_finite() {
            godot_error!("VoxelBuffer.set_voxel_f: value must be finite");
            return;
        }
        self.buffer
            .set_voxel_f(value, position.x, position.y, position.z, channel);
    }

    /// Fill an entire channel with a raw integer value.
    /// Matches the C++ `fill(value, channel=0)` overload. The `channel`
    /// argument defaults to `0` (CHANNEL_TYPE) when omitted by GDScript.
    #[func]
    fn fill(&mut self, value: i64, #[opt(default = 0)] channel: i32) {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.fill: invalid channel");
            return;
        };
        let Ok(value) = validate_voxel_value(value) else {
            godot_error!("VoxelBuffer.fill: invalid voxel value");
            return;
        };
        self.buffer.fill(value, channel);
    }

    /// Fill a rectangular area with a raw integer value.
    /// Matches the C++ `fill_area(value, min, max, channel=0)` overload.
    #[func]
    fn fill_area(
        &mut self,
        value: i64,
        min: godot::builtin::Vector3i,
        max: godot::builtin::Vector3i,
        #[opt(default = 0)] channel: i32,
    ) {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.fill_area: invalid channel");
            return;
        };
        let Ok(value) = validate_voxel_value(value) else {
            godot_error!("VoxelBuffer.fill_area: invalid voxel value");
            return;
        };
        self.buffer.fill_area(
            value,
            Vector3i::new(min.x, min.y, min.z),
            Vector3i::new(max.x, max.y, max.z),
            channel,
        );
    }

    /// Fill an entire channel with a float value.
    /// Matches the C++ `fill_f(value, channel=0)` overload.
    #[func]
    fn fill_f(&mut self, value: f32, #[opt(default = 0)] channel: i32) {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.fill_f: invalid channel");
            return;
        };
        if !value.is_finite() {
            godot_error!("VoxelBuffer.fill_f: value must be finite");
            return;
        }
        self.buffer.clear_channel_f(channel, value);
    }

    /// Fill a rectangular area with a float value.
    /// Matches the C++ `fill_area_f(value, min, max, channel=0)` overload.
    #[func]
    fn fill_area_f(
        &mut self,
        value: f32,
        min: godot::builtin::Vector3i,
        max: godot::builtin::Vector3i,
        #[opt(default = 0)] channel: i32,
    ) {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.fill_area_f: invalid channel");
            return;
        };
        if !value.is_finite() {
            godot_error!("VoxelBuffer.fill_area_f: value must be finite");
            return;
        }
        // voxel-core's VoxelBuffer does not expose a native fill_area_f, so we
        // translate the float to a raw value through the channel's depth, then
        // delegate to fill_area. This matches the C++ behavior (which also
        // quantizes per-channel depth before writing).
        let depth = self.buffer.channel_depth(channel);
        let raw = voxel_core::storage::voxel_buffer::real_to_raw_voxel(value, depth);
        self.buffer.fill_area(
            raw,
            Vector3i::new(min.x, min.y, min.z),
            Vector3i::new(max.x, max.y, max.z),
            channel,
        );
    }

    /// Reset every channel to its uniform default and free all allocations.
    /// Matches the C++ `clear()` overload that takes no arguments.
    #[func]
    fn clear(&mut self) {
        let size = self.buffer.size();
        // Re-creating the buffer at the same size resets every channel to its
        // uniform default value and drops existing allocations, matching the
        // C++ behavior of `clear()` (which iterates channels and clears them).
        self.buffer.create(size);
    }

    /// Returns true if every voxel in the channel is equal.
    #[func]
    fn is_uniform(&self, channel: i32) -> bool {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.is_uniform: invalid channel");
            return true;
        };
        self.buffer.is_uniform(channel)
    }

    /// Compress any channel whose voxels are all equal to a uniform default.
    #[func]
    fn compress_uniform_channels(&mut self) {
        self.buffer.compress_uniform_channels();
    }

    /// Allocate a uniform channel into a full voxel array.
    #[func]
    fn decompress_channel(&mut self, channel: i32) {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.decompress_channel: invalid channel");
            return;
        };
        self.buffer.decompress_channel(channel);
    }

    /// Returns the depth of a channel as one of the `DEPTH_*` constants.
    #[func]
    fn get_channel_depth(&self, channel: i32) -> i64 {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.get_channel_depth: invalid channel");
            return Self::DEPTH_8_BIT;
        };
        self.buffer.channel_depth(channel) as i64
    }

    /// Sets the depth of a channel. Resets the channel to a uniform default.
    #[func]
    fn set_channel_depth(&mut self, channel: i32, depth: i64) {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.set_channel_depth: invalid channel");
            return;
        };
        let Some(depth) = channel_depth_from_i64(depth) else {
            godot_error!("VoxelBuffer.set_channel_depth: invalid depth");
            return;
        };
        self.buffer.set_channel_depth(channel, depth);
    }

    /// Returns the compression mode of a channel.
    #[func]
    fn get_channel_compression(&self, channel: i32) -> i64 {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.get_channel_compression: invalid channel");
            return Self::COMPRESSION_NONE;
        };
        self.buffer.channel_compression(channel) as i64
    }

    /// Returns the allocator this buffer uses (one of the `ALLOCATOR_*` constants).
    #[func]
    fn get_allocator(&self) -> i64 {
        self.buffer.allocator() as i64
    }

    /// Copy an entire channel from another `VoxelBuffer`. Both buffers must
    /// share the same size and the channel must use the same depth on both
    /// ends. Matches the C++ `copy_channel_from(other, channel)` overload.
    #[func]
    fn copy_channel_from(&mut self, other: Gd<Self>, channel: i32) {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.copy_channel_from: invalid channel");
            return;
        };
        let bound = other.bind();
        if bound.buffer.size() != self.buffer.size() {
            godot_error!("VoxelBuffer.copy_channel_from: buffer sizes must match");
            return;
        }
        if bound.buffer.channel_depth(channel) != self.buffer.channel_depth(channel) {
            godot_error!("VoxelBuffer.copy_channel_from: channel depths must match");
            return;
        }
        self.buffer.copy_channel_from(&bound.buffer, channel);
    }

    /// Copy a rectangular area of one channel from another `VoxelBuffer`.
    /// Matches the C++ `copy_channel_from(other, src_min, src_max, dst_min, channel)` overload.
    #[func]
    fn copy_channel_from_area(
        &mut self,
        other: Gd<Self>,
        src_min: godot::builtin::Vector3i,
        src_max: godot::builtin::Vector3i,
        dst_min: godot::builtin::Vector3i,
        channel: i32,
    ) {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.copy_channel_from_area: invalid channel");
            return;
        };
        let bound = other.bind();
        if bound.buffer.channel_depth(channel) != self.buffer.channel_depth(channel) {
            godot_error!("VoxelBuffer.copy_channel_from_area: channel depths must match");
            return;
        }
        self.buffer.copy_channel_from_area(
            &bound.buffer,
            Vector3i::new(src_min.x, src_min.y, src_min.z),
            Vector3i::new(src_max.x, src_max.y, src_max.z),
            Vector3i::new(dst_min.x, dst_min.y, dst_min.z),
            channel,
        );
    }

    /// Nearest-neighbor 2:1 downscale of all channels from a region of `self`
    /// into a region of `dst`. Matches the C++ `downscale_to(dst, src_min, src_max, dst_min)` overload.
    #[func]
    fn downscale_to(
        &self,
        dst: Gd<Self>,
        src_min: godot::builtin::Vector3i,
        src_max: godot::builtin::Vector3i,
        dst_min: godot::builtin::Vector3i,
    ) {
        let mut dst_gd = dst;
        let mut bound = dst_gd.bind_mut();
        self.buffer.downscale_to(
            &mut bound.buffer,
            Vector3i::new(src_min.x, src_min.y, src_min.z),
            Vector3i::new(src_max.x, src_max.y, src_max.z),
            Vector3i::new(dst_min.x, dst_min.y, dst_min.z),
        );
    }

    /// Returns the raw bytes of a channel (decompressed) as a `PackedByteArray`.
    /// Matches the C++ `get_channel_as_byte_array(channel)` overload.
    #[func]
    fn get_channel_as_byte_array(&mut self, channel_index: i32) -> PackedByteArray {
        let Ok(channel_index) = validate_channel(channel_index) else {
            godot_error!("VoxelBuffer.get_channel_as_byte_array: invalid channel_index");
            return PackedByteArray::new();
        };
        // Materialize the channel_index first so uniform channels return their full
        // volume of bytes rather than an empty compressed view.
        self.buffer.decompress_channel(channel_index);
        let bytes: &[u8] = self.buffer.channel_bytes(channel_index);
        PackedByteArray::from(bytes)
    }

    /// Replaces the raw bytes of a channel from a `PackedByteArray`. The
    /// channel is decompressed first; the byte slice must contain at least
    /// `volume * depth.byte_count()` bytes. Returns `false` on a size
    /// mismatch or invalid channel. Matches the C++
    /// `set_channel_from_byte_array(channel, source)` overload.
    #[func]
    fn set_channel_from_byte_array(&mut self, channel_index: i32, data: PackedByteArray) -> bool {
        let Ok(channel) = validate_channel(channel_index) else {
            godot_error!("VoxelBuffer.set_channel_from_byte_array: invalid channel");
            return false;
        };
        let size = self.buffer.size();
        let volume = (size.x as usize) * (size.y as usize) * (size.z as usize);
        let depth = self.buffer.channel_depth(channel);
        let needed = volume * depth.byte_size();
        let src = data.as_slice();
        if src.len() < needed {
            godot_error!(
                "VoxelBuffer.set_channel_from_byte_array: source is too small ({} < {})",
                src.len(),
                needed
            );
            return false;
        }
        self.buffer.decompress_channel(channel);
        let dst = self.buffer.channel_bytes_mut(channel);
        dst[..needed].copy_from_slice(&src[..needed]);
        true
    }

    /// Returns a `VoxelToolBuffer` editing this buffer resource in place.
    #[func]
    fn get_voxel_tool(&self) -> Gd<crate::voxel_tool::VoxelToolBufferGD> {
        crate::voxel_tool::VoxelToolBufferGD::new_for_buffer(self.to_gd())
    }

    // ---- Metadata (upstream `VoxelBuffer::set_block_metadata` family) ----
    //
    // Values are Variants the binding converts into `MetadataValue`. Objects,
    // callables and signals cannot be metadata. The values persist through
    // v4 block files.

    /// Value describing the whole buffer. `null` removes it. Non-data values
    /// (objects, callables) are rejected.
    #[func]
    fn set_block_metadata(&mut self, meta: Variant) {
        match metadata_from_variant(&meta) {
            Ok(value) => self.buffer.set_block_metadata(value),
            Err(error) => {
                godot_error!("VoxelBuffer.set_block_metadata: {error}");
            }
        }
    }

    /// Value describing the whole buffer, or `null`.
    #[func]
    fn get_block_metadata(&self) -> Variant {
        metadata_to_variant(self.buffer.block_metadata())
    }

    /// Attach `value` to the voxel at `pos`; `null` removes it.
    #[func]
    fn set_voxel_metadata(&mut self, pos: godot::builtin::Vector3i, value: Variant) {
        let position = Vector3i::new(pos.x, pos.y, pos.z);
        if validate_position(position, self.buffer.size()).is_err() {
            godot_error!("VoxelBuffer.set_voxel_metadata: position is outside the buffer");
            return;
        }
        match metadata_from_variant(&value) {
            Ok(value) => self.buffer.set_voxel_metadata(position, value),
            Err(error) => {
                godot_error!("VoxelBuffer.set_voxel_metadata: {error}");
            }
        }
    }

    /// Value of the voxel at `pos`, or `null`.
    #[func]
    fn get_voxel_metadata(&self, pos: godot::builtin::Vector3i) -> Variant {
        match self
            .buffer
            .voxel_metadata(Vector3i::new(pos.x, pos.y, pos.z))
        {
            Some(value) => metadata_to_variant(value),
            None => Variant::nil(),
        }
    }

    /// Remove the value attached to every voxel. The block value is kept; to
    /// remove one voxel's value pass `null` to `set_voxel_metadata`.
    #[func]
    fn clear_voxel_metadata(&mut self) {
        self.buffer.clear_all_voxel_metadata();
    }

    /// Remove the values attached to every voxel within `min_pos..max_pos`
    /// (inclusive).
    #[func]
    fn clear_voxel_metadata_in_area(
        &mut self,
        min_pos: godot::builtin::Vector3i,
        max_pos: godot::builtin::Vector3i,
    ) {
        let (mut min, mut max) = (
            Vector3i::new(min_pos.x, min_pos.y, min_pos.z),
            Vector3i::new(max_pos.x, max_pos.y, max_pos.z),
        );
        Vector3i::sort_min_max(&mut min, &mut max);
        self.buffer
            .clear_voxel_metadata_in_area(&Box3i::from_min_max(min, max + Vector3i::splat(1)));
    }

    /// Adopt the values of `src_buffer` within `src_min_pos..src_max_pos`
    /// (inclusive), moved so `src_min_pos` lands on `dst_min_pos`.
    #[func]
    fn copy_voxel_metadata_in_area(
        &mut self,
        src_buffer: Gd<VoxelBufferGD>,
        src_min_pos: godot::builtin::Vector3i,
        src_max_pos: godot::builtin::Vector3i,
        dst_min_pos: godot::builtin::Vector3i,
    ) {
        let (mut min, mut max) = (
            Vector3i::new(src_min_pos.x, src_min_pos.y, src_min_pos.z),
            Vector3i::new(src_max_pos.x, src_max_pos.y, src_max_pos.z),
        );
        Vector3i::sort_min_max(&mut min, &mut max);
        let dst_origin = Vector3i::new(dst_min_pos.x, dst_min_pos.y, dst_min_pos.z) - min;
        let src_buffer = src_buffer.bind().core_buffer().copy_to_owned();
        self.buffer.copy_voxel_metadata_in_area(
            &src_buffer,
            Box3i::from_min_max(min, max + Vector3i::splat(1)),
            dst_origin,
        );
    }

    /// Call `callback(position: Vector3i, metadata: Variant)` for every voxel
    /// carrying metadata within `min_pos..max_pos` (inclusive), in position
    /// order. Editing metadata from the callback is not allowed.
    #[func]
    fn for_each_voxel_metadata_in_area(
        &mut self,
        callback: Callable,
        min_pos: godot::builtin::Vector3i,
        max_pos: godot::builtin::Vector3i,
    ) {
        let (mut min, mut max) = (
            Vector3i::new(min_pos.x, min_pos.y, min_pos.z),
            Vector3i::new(max_pos.x, max_pos.y, max_pos.z),
        );
        Vector3i::sort_min_max(&mut min, &mut max);
        let area = Box3i::from_min_max(min, max + Vector3i::splat(1));
        let mut entries: Vec<(Vector3i, MetadataValue)> = self
            .buffer
            .voxel_metadata_entries()
            .filter(|(position, _)| area.contains_point(*position))
            .map(|(position, value)| (position, value.clone()))
            .collect();
        entries.sort_by_key(|(position, _)| (position.x, position.y, position.z));
        Self::invoke_metadata_callback(&callback, entries);
    }

    /// Call `callback(position: Vector3i, metadata: Variant)` for every voxel
    /// carrying metadata, in position order.
    #[func]
    fn for_each_voxel_metadata(&mut self, callback: Callable) {
        let mut entries: Vec<(Vector3i, MetadataValue)> = self
            .buffer
            .voxel_metadata_entries()
            .map(|(position, value)| (position, value.clone()))
            .collect();
        entries.sort_by_key(|(position, _)| (position.x, position.y, position.z));
        Self::invoke_metadata_callback(&callback, entries);
    }

    // ---- 3D texture helpers (C++ SDF-ZXY texture bridge) ----

    /// Build a `ImageTexture3D` from the SDF channel, one Z slice per layer in
    /// ZXY layout. Only a 16-bit SDF channel in `FORMAT_R8` or `FORMAT_L8` is
    /// supported (as upstream). Returns `null` otherwise.
    #[func]
    fn create_3d_texture_from_sdf_zxy(
        &mut self,
        output_format: i32,
    ) -> Option<Gd<godot::classes::ImageTexture3D>> {
        let format = Self::texture_format(output_format)?;
        let layers = self.sdf_texture_layers(format)?;
        let size = self.buffer.size();
        let mut texture = godot::classes::ImageTexture3D::new_gd();
        let result = texture.create(format, size.y, size.x, size.z, false, &layers);
        if result != godot::global::Error::OK {
            godot_error!(
                "VoxelBuffer.create_3d_texture_from_sdf_zxy: texture creation failed ({result:?})"
            );
            return None;
        }
        Some(texture)
    }

    /// Replace the layers of `texture` with the current SDF channel. The
    /// texture must have been created by [`Self::create_3d_texture_from_sdf_zxy`]
    /// with the same buffer size and format.
    #[func]
    fn update_3d_texture_from_sdf_zxy(
        &mut self,
        mut existing_texture: Gd<godot::classes::ImageTexture3D>,
    ) {
        let format = existing_texture.get_format();
        let Some(layers) = self.sdf_texture_layers(format) else {
            return;
        };
        existing_texture.update(&layers);
    }

    /// One RGB image per height `y`, showing the SDF channel as blue
    /// (negative) to orange (positive) shades. `scale` multiplies the SDF
    /// before shading. Matches upstream `debug_print_sdf_y_slices`.
    #[func]
    fn debug_print_sdf_y_slices(&self, #[opt(default = 1.0)] scale: f32) -> Array<Gd<Image>> {
        if !scale.is_finite() {
            godot_error!("VoxelBuffer.debug_print_sdf_y_slices: scale must be finite");
            return Array::new();
        }
        let size = self.buffer.size();
        Array::from_iter((0..size.y).filter_map(|y| {
            let pixels =
                voxel_core::storage::image_export::sdf_y_slice_rgb8(&self.buffer, scale, y);
            Image::create_from_data(
                size.x,
                size.z,
                false,
                ImageFormat::RGB8,
                &PackedByteArray::from(pixels.as_slice()),
            )
        }))
    }

    // ---- Geometric transforms ----

    /// Mirror a channel along an axis (0=X, 1=Y, 2=Z).
    #[func]
    fn mirror(&mut self, axis: i32) {
        if !(0..3).contains(&axis) {
            godot_error!("VoxelBuffer.mirror: axis must be 0, 1 or 2");
            return;
        }
        self.buffer.mirror_all(axis as usize);
    }

    /// Rotate a channel 90° clockwise around an axis.
    #[func]
    fn rotate_90(&mut self, axis: i32, turns: i32) {
        if !(0..3).contains(&axis) {
            godot_error!("VoxelBuffer.rotate_90: axis must be 0, 1 or 2");
            return;
        }
        self.buffer.rotate_90_all(axis as usize, turns);
    }

    /// Re-encode channel values via a lookup table.
    #[func]
    fn remap_values(&mut self, channel: i32, map: PackedInt32Array) {
        let ch = channel as usize;
        if ch >= voxel_core::storage::voxel_buffer::MAX_CHANNELS {
            godot_error!("VoxelBuffer.remap_values: invalid channel");
            return;
        }
        self.buffer.decompress_channel(ch);
        let data = &mut self.buffer;
        let size = data.size();
        let sz = size.x as usize * size.y as usize * size.z as usize;
        for i in 0..sz {
            let val = data.get_voxel(
                (i % size.x as usize) as i32,
                ((i / size.x as usize) % size.y as usize) as i32,
                (i / (size.x as usize * size.y as usize)) as i32,
                ch,
            );
            let idx = val.min(map.len() as u64 - 1) as usize;
            let mapped = map.get(idx).unwrap_or(0).max(0) as u64;
            data.set_voxel(
                mapped,
                (i % size.x as usize) as i32,
                ((i / size.x as usize) % size.y as usize) as i32,
                (i / (size.x as usize * size.y as usize)) as i32,
                ch,
            );
        }
    }

    // ---- op_* family (channel-wide set operations) ----

    /// Set-difference: this = min(this, other) (SDF convention).
    #[func]
    fn op_difference(&mut self, other: Gd<Self>, channel: i32, _other_channel: i32) {
        let bound = other.bind();
        self.buffer.op_min_buffer_f(&bound.buffer, channel as usize);
    }

    /// Set-intersection: this = max(this, other) (SDF convention).
    #[func]
    fn op_intersection(&mut self, other: Gd<Self>, channel: i32, _other_channel: i32) {
        let bound = other.bind();
        self.buffer.op_max_buffer_f(&bound.buffer, channel as usize);
    }

    /// Set-union: this = min(this, other) (SDF union = min).
    #[func]
    fn op_union(&mut self, other: Gd<Self>, channel: i32, _other_channel: i32) {
        let bound = other.bind();
        self.buffer.op_min_buffer_f(&bound.buffer, channel as usize);
    }

    /// `this = this + other`, voxel by voxel, reading both as floats.
    #[func]
    fn op_add_buffer_f(&mut self, other: Gd<Self>, channel: i32) {
        self.buffer_op(other, channel, |buffer, other, channel| {
            buffer.op_add_buffer_f(other, channel)
        });
    }

    /// `this = this - other`, voxel by voxel, reading both as floats.
    #[func]
    fn op_sub_buffer_f(&mut self, other: Gd<Self>, channel: i32) {
        self.buffer_op(other, channel, |buffer, other, channel| {
            buffer.op_sub_buffer_f(other, channel)
        });
    }

    /// `this = this * other`, voxel by voxel, reading both as floats.
    #[func]
    fn op_mul_buffer_f(&mut self, other: Gd<Self>, channel: i32) {
        self.buffer_op(other, channel, |buffer, other, channel| {
            buffer.op_mul_buffer_f(other, channel)
        });
    }

    /// Element-wise minimum with `other`, reading both as floats.
    #[func]
    fn op_min_buffer_f(&mut self, other: Gd<Self>, channel: i32) {
        self.buffer_op(other, channel, |buffer, other, channel| {
            buffer.op_min_buffer_f(other, channel)
        });
    }

    /// Element-wise maximum with `other`, reading both as floats.
    #[func]
    fn op_max_buffer_f(&mut self, other: Gd<Self>, channel: i32) {
        self.buffer_op(other, channel, |buffer, other, channel| {
            buffer.op_max_buffer_f(other, channel)
        });
    }

    /// Multiplies every voxel of `channel` by `value`, read as a float.
    #[func]
    fn op_mul_value_f(&mut self, other: f32, channel: i32) {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer.op_mul_value_f: invalid channel");
            return;
        };
        if !other.is_finite() {
            godot_error!("VoxelBuffer.op_mul_value_f: other must be finite");
            return;
        }
        self.buffer.op_mul_value_f(other, channel);
    }

    /// For every voxel, writes `value_if_less` into `dst_channel` when the
    /// source buffer's `src_channel` (read as a float) is below `threshold`,
    /// and `value_if_more` otherwise.
    #[func]
    #[allow(clippy::too_many_arguments)]
    fn op_select_less_src_f_dst_i_values(
        &mut self,
        src: Gd<Self>,
        src_channel: i32,
        threshold: f32,
        value_if_less: i64,
        value_if_more: i64,
        dst_channel: i32,
    ) {
        let Ok(src_channel) = validate_channel(src_channel) else {
            godot_error!("VoxelBuffer.op_select_less_src_f_dst_i_values: invalid source channel");
            return;
        };
        let Ok(dst_channel) = validate_channel(dst_channel) else {
            godot_error!(
                "VoxelBuffer.op_select_less_src_f_dst_i_values: invalid destination channel"
            );
            return;
        };
        if !threshold.is_finite() {
            godot_error!("VoxelBuffer.op_select_less_src_f_dst_i_values: threshold must be finite");
            return;
        }
        let bound = src.bind();
        self.buffer.op_select_less_src_f_dst_i_values(
            &bound.buffer,
            src_channel,
            threshold,
            value_if_less,
            value_if_more,
            dst_channel,
        );
    }

    /// Paste another buffer's channels into this one at an offset.
    #[func]
    fn paste(&mut self, other: Gd<Self>, min: godot::builtin::Vector3i, channel_mask: i64) {
        let bound = other.bind();
        self.buffer.paste(
            &bound.buffer,
            Vector3i::zero(),
            Vector3i::new(min.x, min.y, min.z),
            channel_mask as u8,
        );
    }
}

impl VoxelBufferGD {
    /// Borrow the underlying engine-agnostic [`VoxelBuffer`]. Used by sibling
    /// binding classes (mesher resources, modifiers) that need direct access
    /// to run voxel-core logic without round-tripping through Godot calls.
    pub fn core_buffer(&self) -> &VoxelBuffer {
        &self.buffer
    }

    /// Mutably borrow the underlying [`VoxelBuffer`].
    pub fn core_buffer_mut(&mut self) -> &mut VoxelBuffer {
        &mut self.buffer
    }

    /// Construct a `VoxelBufferGD` wrapping an already-built engine-agnostic
    /// [`VoxelBuffer`]. Used by sibling binding classes (e.g. `VoxelFormat`)
    /// that need to hand back a fully-configured Godot buffer from a core one.
    pub fn from_core(base: Base<RefCounted>, buffer: VoxelBuffer) -> Self {
        Self { base, buffer }
    }
}

#[cfg(test)]
mod validation_tests {
    use super::*;
    use std::f32::consts::FRAC_1_SQRT_2;
    use voxel_core::storage::voxel_buffer::{MAX_CHANNELS, MAX_SIZE};

    #[test]
    fn validate_channel_rejects_values_outside_the_core_channel_range() {
        assert!(validate_channel(-1).is_err());
        assert!(validate_channel(MAX_CHANNELS as i32).is_err());
    }

    #[test]
    fn validate_buffer_size_rejects_negative_and_oversized_dimensions() {
        assert!(validate_buffer_size(-1, 1, 1).is_err());
        assert!(validate_buffer_size(MAX_SIZE as i32 + 1, 1, 1).is_err());
    }

    #[test]
    fn validate_buffer_size_rejects_overflowing_and_oversized_total_volume() {
        assert!(validate_buffer_size(MAX_SIZE as i32, MAX_SIZE as i32, MAX_SIZE as i32).is_err());
        assert!(validate_buffer_size(129, 128, 128).is_err());
        assert_eq!(
            validate_buffer_size(128, 128, 128),
            Ok(Vector3i::new(128, 128, 128))
        );
    }

    #[test]
    fn validate_position_rejects_coordinates_outside_the_buffer() {
        assert!(validate_position(Vector3i::new(-1, 0, 0), Vector3i::splat(4)).is_err());
    }

    #[test]
    fn script_item_count_rejects_oversized_allocations() {
        assert!(validate_script_item_count((MAX_SCRIPT_ITEMS + 1) as i32).is_err());
    }

    #[test]
    fn instance_transform_applies_rotation_scale_and_position() {
        // Identity rotation, scale 2, at (1, 2, 3).
        let identity = BlockInstanceData {
            position: Vector3f::new(1.0, 2.0, 3.0),
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: 2.0,
            item_index: 0,
        };
        let t = instance_transform(&identity);
        assert_eq!(t.origin, Vector3::new(1.0, 2.0, 3.0));
        assert_eq!(t.basis.col_a(), Vector3::new(2.0, 0.0, 0.0));
        assert_eq!(t.basis.col_b(), Vector3::new(0.0, 2.0, 0.0));
        assert_eq!(t.basis.col_c(), Vector3::new(0.0, 0.0, 2.0));

        // 90-degree yaw around +Y: quaternion (0, sqrt(2)/2, 0, sqrt(2)/2).
        let yawed = BlockInstanceData {
            position: Vector3f::zero(),
            rotation: [0.0, FRAC_1_SQRT_2, 0.0, FRAC_1_SQRT_2],
            scale: 1.0,
            item_index: 0,
        };
        let t = instance_transform(&yawed);
        let close = |a: Vector3, b: Vector3| {
            (a.x - b.x).abs() < 1e-6 && (a.y - b.y).abs() < 1e-6 && (a.z - b.z).abs() < 1e-6
        };
        assert!(close(t.basis.col_a(), Vector3::new(0.0, 0.0, -1.0)));
        assert!(close(t.basis.col_c(), Vector3::new(1.0, 0.0, 0.0)));
    }

    #[test]
    fn bucket_instances_by_item_splits_and_drops_out_of_range() {
        let make = |item_index: u32| BlockInstanceData {
            position: Vector3f::new(item_index as f32, 0.0, 0.0),
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: 1.0,
            item_index,
        };
        let buckets = bucket_instances_by_item(&[make(0), make(1), make(0), make(9)], 2);
        assert_eq!(buckets.len(), 2);
        assert_eq!(buckets[0].len(), 2);
        assert_eq!(buckets[1].len(), 1);
    }
}

// ---------------------------------------------------------------------------
// VoxelInstancer — scatters the items of a library over a terrain
// ---------------------------------------------------------------------------

/// How an item shows its instances with a MultiMesh, read from a
/// `VoxelInstanceLibraryMultiMeshItem`.
struct MultiMeshLook {
    /// The mesh of each level of detail, from the finest one that has a
    /// mesh. An item without any shows a box.
    meshes: Vec<Option<Gd<Mesh>>>,
    /// How far from the viewer each mesh stays, as a share of the distance
    /// the terrain keeps its finest blocks to.
    ratios: [f32; MAX_MESH_LODS],
    material_override: Option<Gd<Material>>,
    render_layer: u32,
    cast_shadow: i64,
    gi_mode: i64,
    /// Whether instances beyond the coarsest mesh are not drawn at all.
    hide_beyond_max_lod: bool,
    /// What takes the place of a removed instance: nothing, a scene, or a
    /// call of `_on_instance_removed` on the item.
    removal_behavior: i64,
    removal_scene: Option<Gd<PackedScene>>,
    /// The item resource, which a removal callback is called on.
    resource: Option<Gd<Resource>>,
    /// How the instances collide.
    collision: CollisionLook,
}

/// How the instances of an item collide, read from a
/// `VoxelInstanceLibraryMultiMeshItem`.
struct CollisionLook {
    /// How far from a viewer the colliders exist: at every distance when
    /// negative, never when zero.
    distance: f32,
    /// The physics layers the colliders are on, and those they collide with.
    layer: u32,
    mask: u32,
    /// Each collision shape of an instance, and its transform on the
    /// instance.
    shapes: Arc<[(Gd<Shape3D>, Transform3D)]>,
    /// The groups the collider nodes join.
    groups: Arc<[StringName]>,
}

impl CollisionLook {
    /// No colliders.
    fn none() -> Self {
        Self {
            distance: -1.0,
            layer: 1,
            mask: 1,
            shapes: Vec::new().into(),
            groups: Vec::new().into(),
        }
    }

    /// When the item has colliders at all: it needs a shape to collide with,
    /// then its distance says where.
    fn range(&self) -> ColliderRange {
        if self.shapes.is_empty() {
            ColliderRange::Never
        } else {
            collider_range(self.distance)
        }
    }

    fn identity(&self) -> CollisionIdentity {
        CollisionIdentity {
            distance: self.distance.to_bits(),
            layer: self.layer,
            mask: self.mask,
            shapes: self.shapes.iter().cloned().collect(),
            groups: self.groups.to_vec(),
        }
    }
}

/// What tells two collider setups apart: the instancer takes the library
/// again when it changes.
#[derive(Debug, PartialEq)]
struct CollisionIdentity {
    distance: u32,
    layer: u32,
    mask: u32,
    shapes: Vec<(Gd<Shape3D>, Transform3D)>,
    groups: Vec<StringName>,
}

impl MultiMeshLook {
    /// A box for every instance, and nothing else.
    fn placeholder() -> Self {
        Self {
            meshes: vec![None],
            ratios: [0.2, 0.35, 0.6, 1.0],
            material_override: None,
            render_layer: 1,
            cast_shadow: 1,
            gi_mode: 1,
            hide_beyond_max_lod: false,
            removal_behavior: 0,
            removal_scene: None,
            resource: None,
            collision: CollisionLook::none(),
        }
    }

    /// The levels a block can be at: one per mesh, and one more when
    /// instances beyond the coarsest are hidden.
    fn level_count(&self) -> usize {
        self.meshes.len() + usize::from(self.hide_beyond_max_lod)
    }

    fn identity(&self) -> MultiMeshIdentity {
        MultiMeshIdentity {
            meshes: self
                .meshes
                .iter()
                .map(|mesh| mesh.as_ref().map(Gd::instance_id))
                .collect(),
            ratios: self.ratios.map(f32::to_bits),
            material_override: self.material_override.as_ref().map(Gd::instance_id),
            render_layer: self.render_layer,
            cast_shadow: self.cast_shadow,
            gi_mode: self.gi_mode,
            hide_beyond_max_lod: self.hide_beyond_max_lod,
            removal_behavior: self.removal_behavior,
            removal_scene: self.removal_scene.as_ref().map(Gd::instance_id),
            resource: self.resource.as_ref().map(Gd::instance_id),
            collision: self.collision.identity(),
        }
    }
}

/// What tells two MultiMesh looks apart: the instancer takes the library
/// again when it changes.
#[derive(Debug, PartialEq)]
struct MultiMeshIdentity {
    meshes: Vec<Option<InstanceId>>,
    ratios: [u32; MAX_MESH_LODS],
    material_override: Option<InstanceId>,
    render_layer: u32,
    cast_shadow: i64,
    gi_mode: i64,
    hide_beyond_max_lod: bool,
    removal_behavior: i64,
    removal_scene: Option<InstanceId>,
    resource: Option<InstanceId>,
    collision: CollisionIdentity,
}

/// A block of the node, in units of its blocks: `(x, y, z, lod)`.
type BlockKey = (i32, i32, i32, u8);
/// A box of `size` around the block at `position`, the blocks being `unit`
/// wide: a larger box stays centered on the block.
fn block_debug_box(
    position: Vector3i,
    unit: f32,
    size: f32,
    color: [f32; 4],
) -> crate::debug_draw::DebugBox {
    let margin = (size - unit) * 0.5;
    crate::debug_draw::DebugBox {
        origin: [
            position.x as f32 * unit - margin,
            position.y as f32 * unit - margin,
            position.z as f32 * unit - margin,
        ],
        size: [size, size, size],
        color,
    }
}

/// What tells an instance of a block apart from the same one after a new
/// scatter: its item and where it stands.
type InstanceKey = (u32, [u32; 3]);

/// What is shown for the instances of an item.
enum ItemLook {
    MultiMesh(MultiMeshLook),
    /// The scene instantiated once per instance. Without one, nothing is.
    Scene(Option<Gd<PackedScene>>),
}

impl ItemLook {
    fn identity(&self) -> ItemIdentityLook {
        match self {
            Self::MultiMesh(look) => ItemIdentityLook::MultiMesh(look.identity()),
            Self::Scene(None) => ItemIdentityLook::Nothing,
            Self::Scene(Some(scene)) => ItemIdentityLook::Scene(scene.instance_id()),
        }
    }
}

#[derive(Debug, PartialEq)]
enum ItemIdentityLook {
    MultiMesh(MultiMeshIdentity),
    Scene(InstanceId),
    Nothing,
}

/// What tells the items of a library apart from what the instancer took last.
#[derive(Debug, PartialEq)]
struct LibraryIdentity(Vec<ItemIdentity>);

#[derive(Debug, PartialEq)]
struct ItemIdentity {
    id: i32,
    density: u32,
    min_scale: u32,
    max_scale: u32,
    snap_to_normal: bool,
    lod_index: i32,
    look: ItemIdentityLook,
    ground: (u32, u32),
}

/// What tells whether an instance still has ground under it once the terrain
/// moved: how far along the instance's up axis the distance is read, and how
/// far from the surface counts as air.
#[derive(Debug, Clone, Copy, PartialEq)]
struct GroundCheck {
    offset: f32,
    threshold: f32,
}

impl Default for GroundCheck {
    fn default() -> Self {
        Self {
            offset: -0.1,
            threshold: 0.0,
        }
    }
}

/// What is shown for `resource`, an item of an instance library.
fn read_look(resource: &Gd<Resource>) -> ItemLook {
    if let Ok(item) = resource
        .clone()
        .try_cast::<crate::resources3::VoxelInstanceLibraryMultiMeshItemGD>()
    {
        let bound = item.bind();
        let meshes: Vec<Option<Gd<Mesh>>> = bound
            .meshes
            .iter()
            .cloned()
            .take_while(|mesh| mesh.is_some())
            .collect();
        return ItemLook::MultiMesh(MultiMeshLook {
            meshes: if meshes.is_empty() {
                vec![None]
            } else {
                meshes
            },
            ratios: bound.distance_ratios,
            material_override: bound.material_override_value.clone(),
            render_layer: u32::try_from(bound.render_layer_value).unwrap_or(1),
            cast_shadow: bound.cast_shadow_value,
            gi_mode: bound.gi_mode_value,
            hide_beyond_max_lod: bound.hide_beyond_max_lod_value,
            removal_behavior: bound.removal_behavior_value,
            removal_scene: bound.removal_scene_value.clone(),
            resource: Some(resource.clone()),
            collision: CollisionLook {
                distance: bound.collision_distance_value,
                layer: bound.collision_layer_value as u32,
                mask: bound.collision_mask_value as u32,
                shapes: bound.collision_shape_list.clone().into(),
                groups: bound.collider_group_names.clone().into(),
            },
        });
    }
    if let Ok(item) = resource
        .clone()
        .try_cast::<crate::resources3::VoxelInstanceLibrarySceneItemGD>()
    {
        return ItemLook::Scene(item.bind().scene_value.clone());
    }
    ItemLook::MultiMesh(MultiMeshLook {
        resource: Some(resource.clone()),
        ..MultiMeshLook::placeholder()
    })
}

/// The items of `library`, from the lowest id: how they scatter and what they
/// show. Items of another kind are skipped.
fn read_library(
    library: &Gd<crate::resources::VoxelInstanceLibraryGD>,
) -> (
    LibraryIdentity,
    Vec<voxel_core::instancing::InstanceLibraryItem>,
    Vec<ItemLook>,
    Vec<GroundCheck>,
) {
    let bound = library.bind();
    let mut identities = Vec::new();
    let mut items = Vec::new();
    let mut looks = Vec::new();
    let mut grounds = Vec::new();
    for id in bound.sorted_item_ids() {
        let Some(resource) = bound.item_resource(id) else {
            continue;
        };
        let Some(common) = crate::resources::with_instance_item(&resource, Clone::clone) else {
            continue;
        };
        let look = read_look(&resource);
        let scene = matches!(look, ItemLook::Scene(_));
        // The instancer spawns in the finest blocks only: an item of other
        // levels gets none.
        identities.push(ItemIdentity {
            id,
            density: (common.density * f32::from(common.lod_index == 0)).to_bits(),
            min_scale: common.min_scale.to_bits(),
            max_scale: common.max_scale.to_bits(),
            snap_to_normal: common.snap_to_normal,
            lod_index: common.lod_index,
            look: look.identity(),
            ground: (
                common.floating_sdf_offset_along_normal.to_bits(),
                common.floating_sdf_threshold.to_bits(),
            ),
        });
        grounds.push(GroundCheck {
            offset: common.floating_sdf_offset_along_normal,
            threshold: common.floating_sdf_threshold,
        });
        items.push(voxel_core::instancing::InstanceLibraryItem {
            name: common.name.to_string(),
            mesh_type: if scene {
                InstanceMeshType::Scene
            } else {
                InstanceMeshType::MultiMesh
            },
            density: common.density * f32::from(common.lod_index == 0),
            min_scale: common.min_scale,
            max_scale: common.max_scale,
            snap_to_normal: common.snap_to_normal,
            ..Default::default()
        });
        looks.push(look);
    }
    (LibraryIdentity(identities), items, looks, grounds)
}

/// A Godot `Node3D` that scatters the items of a `VoxelInstanceLibrary`
/// over a parent [`VoxelTerrain`](crate::terrain::VoxelTerrain) or
/// [`VoxelLodTerrain`](crate::resources2::VoxelLodTerrainGD), using
/// [`voxel_core::instancing`].
#[derive(GodotClass)]
#[class(base = Node3D, tool, rename = VoxelInstancer)]
pub struct VoxelInstancerGD {
    base: Base<Node3D>,
    /// The items the node scatters with, by index. They come from
    /// `library` when the node has one, else from `add_item`.
    items: InstanceLibrary,
    /// The library resource the items come from, when the node has one.
    library_resource: Option<Gd<crate::resources::VoxelInstanceLibraryGD>>,
    /// The items as last read from the library.
    library_identity: Option<LibraryIdentity>,
    /// The id of each item: its index, unless it comes from a library.
    item_ids: Vec<i32>,
    /// What is shown for each item.
    item_looks: Vec<ItemLook>,
    /// How the ground under an instance of each item is judged.
    item_ground: Vec<GroundCheck>,
    /// Scatter config.
    config: ScatterConfig,
    /// Live MultiMeshInstance3D children created by the last one-shot scatter.
    uploaded_instances: Vec<Gd<MultiMeshInstance3D>>,
    /// Live scene-instance `Node3D` children created by the last one-shot
    /// scatter.
    uploaded_scene_nodes: Vec<Gd<Node3D>>,
    /// Resident per-block instance data, streamed with terrain paging.
    instance_blocks: voxel_core::instancing::InstanceBlockMap,
    /// Nodes keyed by streamed block `(x, y, z, lod)`.
    streamed_nodes: HashMap<(i32, i32, i32, u8), Vec<StreamedInstanceNode>>,
    /// How far the last update of the mesh levels went over the sorted block
    /// keys: the next one resumes there.
    lod_update_cursor: usize,
    /// How long one update of the colliders limited to a distance may take,
    /// in microseconds, and where the last one stopped over the sorted block
    /// keys.
    collision_update_budget: i64,
    collision_cursor: usize,
    /// The blocks and items whose colliders, limited to a distance, are on.
    colliders_on: HashSet<(BlockKey, usize)>,
    /// The MultiMeshes fading in or out while fading is enabled, how long a
    /// fade takes, and whether it is.
    fading: Vec<FadingNode>,
    fading_enabled_value: bool,
    fading_duration_value: f32,
    /// The library the items come from.
    #[export]
    #[var(hint = RESOURCE_TYPE, hint_string = "VoxelInstanceLibrary", get = get_library, set = set_library)]
    library: PhantomVar<Option<Gd<crate::resources::VoxelInstanceLibraryGD>>>,
    /// Where "up" is on the terrain: towards the positive Y axis, as on a
    /// plane, or away from the origin, as on a planet. It turns the instances
    /// that do not snap to the normal of their surface.
    #[export]
    #[var(hint = ENUM, hint_string = "PositiveY,Sphere", get = get_up_mode, set = set_up_mode)]
    up_mode: PhantomVar<i64>,
    /// How long one update of the mesh levels may take, in microseconds.
    mesh_lod_update_budget: i64,
    /// The pinned `mesh_lod_update_budget_microseconds` property.
    #[export]
    #[var(
        get = get_mesh_lod_update_budget_microseconds,
        set = set_mesh_lod_update_budget_microseconds
    )]
    mesh_lod_update_budget_microseconds: PhantomVar<i64>,
    /// How long one update of the colliders an item limits to a distance may
    /// take, in microseconds. An update that runs out of it goes on at the
    /// next block on the next one.
    #[export]
    #[var(
        get = get_collision_update_budget_microseconds,
        set = set_collision_update_budget_microseconds
    )]
    collision_update_budget_microseconds: PhantomVar<i64>,
    /// Whether each MultiMesh fades in when its block loads and out when it
    /// unloads. The material of its instances must fade them with the value
    /// the instancer writes to `u_lod_fade`: an `instance uniform vec2` whose
    /// X goes from 0 to 1 over the fade, and whose Y says whether the
    /// instances appear (1) or vanish (0).
    #[export]
    #[var(get = get_fading_enabled, set = set_fading_enabled)]
    fading_enabled: PhantomVar<bool>,
    /// How long a fade takes, in seconds, between 0 and 5.
    #[export]
    #[var(get = get_fading_duration, set = set_fading_duration)]
    fading_duration: PhantomVar<f32>,
    /// Density multiplier.
    #[export]
    density_multiplier: f32,
    /// Whether the no-surface-points warning has fired (one-shot).
    warned_no_surface: bool,
    /// The parent's mesh counter as last seen. When it advances, the resident
    /// blocks the terrain meshed anew are scattered again: otherwise
    /// instances would float over dug ground or stay buried under raised
    /// terrain.
    mesh_revision_seen: i64,
    /// The revision each resident block's mesh was at when it was scattered.
    /// A different one now means the terrain meshed it since.
    block_mesh_revisions: HashMap<(i32, i32, i32, u8), u64>,
    /// The wanted blocks at the last update, and the parent's mesh counter
    /// they were taken at. They are taken again only when it advances.
    wanted_blocks: HashSet<(i32, i32, i32, u8)>,
    wanted_revision: i64,
    /// Instances removed on purpose, by block. Scattering the block again
    /// does not bring them back; they are forgotten when it unloads.
    removed_instances: HashMap<BlockKey, HashSet<InstanceKey>>,
    /// The seed and the density multiplier every scatter was made with. A
    /// change of either starts over.
    scatter_settings_seen: (u32, u32),
    /// Whether the debug draw shows, and which of its flags are set.
    debug_draw_enabled: bool,
    debug_draw_flags: u32,
    /// The lines of the debug draw, while it shows something.
    debug_draw_node: Option<Gd<MeshInstance3D>>,
    /// Whether the debug draw is out of date.
    debug_draw_stale: bool,
    /// The blocks an edit of the terrain scattered again since they loaded.
    edited_blocks: HashSet<BlockKey>,
}

/// A node spawned for one streamed instance block: one `MultiMeshInstance3D`
/// per MultiMesh item, or one `Node3D` per instance for scene items. The
/// item is the one the instancer scatters with, by index.
enum StreamedInstanceNode {
    MultiMesh {
        item_index: usize,
        /// The level of detail the mesh is at.
        level: usize,
        instance: Gd<MultiMeshInstance3D>,
    },
    Scene {
        item_index: usize,
        root: Gd<Node3D>,
    },
    /// A collider node for one instance, of an item with collision shapes.
    Body {
        item_index: usize,
        body: Gd<VoxelInstancerRigidBodyGD>,
    },
}

impl StreamedInstanceNode {
    fn item_index(&self) -> usize {
        match self {
            Self::MultiMesh { item_index, .. }
            | Self::Scene { item_index, .. }
            | Self::Body { item_index, .. } => *item_index,
        }
    }
}

#[godot_api]
impl INode3D for VoxelInstancerGD {
    fn init(base: Base<Node3D>) -> Self {
        Self {
            base,
            items: InstanceLibrary::new(),
            library_resource: None,
            library_identity: None,
            item_ids: Vec::new(),
            item_looks: Vec::new(),
            item_ground: Vec::new(),
            config: ScatterConfig::default(),
            uploaded_instances: Vec::new(),
            uploaded_scene_nodes: Vec::new(),
            instance_blocks: voxel_core::instancing::InstanceBlockMap::new(),
            streamed_nodes: HashMap::new(),
            lod_update_cursor: 0,
            density_multiplier: 1.0,
            mesh_lod_update_budget: 500,
            mesh_lod_update_budget_microseconds: PhantomVar::default(),
            collision_update_budget: 500,
            collision_cursor: 0,
            colliders_on: HashSet::new(),
            fading: Vec::new(),
            fading_enabled_value: false,
            fading_duration_value: 0.3,
            library: PhantomVar::default(),
            up_mode: PhantomVar::default(),
            collision_update_budget_microseconds: PhantomVar::default(),
            fading_enabled: PhantomVar::default(),
            fading_duration: PhantomVar::default(),
            warned_no_surface: false,
            mesh_revision_seen: -1,
            block_mesh_revisions: HashMap::new(),
            wanted_blocks: HashSet::new(),
            wanted_revision: -1,
            removed_instances: HashMap::new(),
            scatter_settings_seen: (0, 1.0f32.to_bits()),
            debug_draw_enabled: false,
            debug_draw_flags: 0,
            debug_draw_node: None,
            debug_draw_stale: false,
            edited_blocks: HashSet::new(),
        }
    }

    fn ready(&mut self) {
        self.base_mut().set_process(true);
    }

    fn process(&mut self, delta: f64) {
        // Editor hint: no streaming work unless the scene is running (the
        // parent terrain is likewise gated by `run_stream_in_editor`).
        if godot::classes::Engine::singleton().is_editor_hint() {
            return;
        }
        let _ = self.sync_stream();
        self.advance_fading(delta);
    }
}

#[godot_api]
impl VoxelInstancerGD {
    /// Levels of detail the instancer supports.
    #[constant]
    const MAX_LOD: i64 = 8;

    /// Up is towards the positive Y axis.
    #[constant]
    const UP_MODE_POSITIVE_Y: i64 = 0;
    /// Up is opposite from the direction of the terrain's origin, for
    /// planet-shaped terrain.
    #[constant]
    const UP_MODE_SPHERE: i64 = 1;

    /// Debug draw flag: draw every block.
    #[constant]
    const DEBUG_DRAW_ALL_BLOCKS: i64 = 0;
    /// Debug draw flag: draw only edited blocks.
    #[constant]
    const DEBUG_DRAW_EDITED_BLOCKS: i64 = 1;
    /// Number of debug draw flags.
    #[constant]
    const DEBUG_DRAW_FLAGS_COUNT: i64 = 2;

    /// The library the items come from.
    #[func]
    fn get_library(&self) -> Option<Gd<crate::resources::VoxelInstanceLibraryGD>> {
        self.library_resource.clone()
    }

    /// Take the items from `library`. Its items are scattered from then on,
    /// each with what it shows: the meshes of a `VoxelInstanceLibraryMultiMeshItem`,
    /// the scene of a `VoxelInstanceLibrarySceneItem`. A change in the
    /// library or in one of its items is picked up by the next update. With
    /// no library, the items are the ones `add_item` made.
    #[func]
    fn set_library(&mut self, library: Option<Gd<crate::resources::VoxelInstanceLibraryGD>>) {
        self.library_resource = library.clone();
        // Without a library there are no items until `add_item` makes some.
        if library.is_none() {
            self.library_identity = None;
            self.items = InstanceLibrary::new();
            self.item_ids.clear();
            self.item_looks.clear();
            self.item_ground.clear();
        }
        self.drop_everything();
    }

    /// How long one update of the mesh levels may take, in microseconds.
    #[func]
    fn get_mesh_lod_update_budget_microseconds(&self) -> i64 {
        self.mesh_lod_update_budget
    }

    #[func]
    fn set_mesh_lod_update_budget_microseconds(&mut self, micros: i64) {
        self.mesh_lod_update_budget = micros.max(0);
    }

    /// Where "up" is on the terrain: `UP_MODE_POSITIVE_Y` or `UP_MODE_SPHERE`.
    #[func]
    fn get_up_mode(&self) -> i64 {
        match self.config.up_mode {
            UpMode::PositiveY => Self::UP_MODE_POSITIVE_Y,
            UpMode::Sphere => Self::UP_MODE_SPHERE,
        }
    }

    /// Decide where "up" is on the terrain: `UP_MODE_POSITIVE_Y` upright
    /// towards +Y, as on a plane, or `UP_MODE_SPHERE` upright away from the
    /// origin, as on a planet. The instances that do not snap to the normal
    /// of their surface turn accordingly, at the next update; the others, and
    /// the ones removed on purpose, stay as they are. Another value is
    /// refused.
    #[func]
    fn set_up_mode(&mut self, mode: i64) {
        let up_mode = match mode {
            Self::UP_MODE_POSITIVE_Y => UpMode::PositiveY,
            Self::UP_MODE_SPHERE => UpMode::Sphere,
            _ => {
                godot_error!("VoxelInstancer.set_up_mode: the mode must be UP_MODE_POSITIVE_Y or UP_MODE_SPHERE");
                return;
            }
        };
        if self.config.up_mode == up_mode {
            return;
        }
        self.config.up_mode = up_mode;
        let block_size = self.parent_block_size();
        for (position, lod) in self.instance_blocks.keys().collect::<Vec<_>>() {
            self.scatter_block_again(position, lod, block_size);
        }
    }

    /// How long one update of the colliders an item limits to a distance may
    /// take, in microseconds.
    #[func]
    fn get_collision_update_budget_microseconds(&self) -> i64 {
        self.collision_update_budget
    }

    #[func]
    fn set_collision_update_budget_microseconds(&mut self, micros: i64) {
        self.collision_update_budget = micros.max(0);
    }

    /// Whether each MultiMesh fades in when its block loads and out when it
    /// unloads.
    #[func]
    fn get_fading_enabled(&self) -> bool {
        self.fading_enabled_value
    }

    #[func]
    fn set_fading_enabled(&mut self, enabled: bool) {
        self.fading_enabled_value = enabled;
    }

    /// How long a fade takes, in seconds.
    #[func]
    fn get_fading_duration(&self) -> f32 {
        self.fading_duration_value
    }

    /// Decide how long a fade takes, in seconds, between 0 and 5. A fade can
    /// still not be shorter than one ten-thousandth of a second.
    #[func]
    fn set_fading_duration(&mut self, duration: f32) {
        if !duration.is_finite() {
            godot_error!("VoxelInstancer.set_fading_duration: the duration must be a finite number of seconds");
            return;
        }
        self.fading_duration_value = duration.clamp(0.0, 5.0);
    }

    /// The instancer calls this at the end of the frame in which the body of
    /// an instance left its tree: the instance went with it.
    #[func]
    fn _body_released(
        &mut self,
        block: godot::builtin::Vector3i,
        lod: i64,
        item_index: i64,
        position: Vector3,
    ) {
        let block = Vector3i::new(block.x, block.y, block.z);
        let (Ok(lod), Ok(item_index)) = (u8::try_from(lod), usize::try_from(item_index)) else {
            return;
        };
        self.release_instance(
            block,
            lod,
            item_index,
            Vector3f::new(position.x, position.y, position.z),
        );
    }

    /// Add a scatter item (returns its index). Not while the node has a
    /// library: its items are the library's.
    #[func]
    fn add_item(&mut self, name: GString, density: f64, min_scale: f64, max_scale: f64) -> i32 {
        if self.library_resource.is_some() {
            godot_error!("VoxelInstancer.add_item: the items come from the library of the node");
            return -1;
        }
        let Ok(density) = validate_finite_f64(density) else {
            godot_error!("VoxelInstancer.add_item: density must be finite and f32-representable");
            return -1;
        };
        let Ok(min_scale) = validate_finite_f64(min_scale) else {
            godot_error!(
                "VoxelInstancer.add_item: minimum scale must be finite and f32-representable"
            );
            return -1;
        };
        let Ok(max_scale) = validate_finite_f64(max_scale) else {
            godot_error!(
                "VoxelInstancer.add_item: maximum scale must be finite and f32-representable"
            );
            return -1;
        };
        if density > 1.0 {
            godot_warn!(
                "VoxelInstancer.add_item: density is a probability per surface cell in 0..=1 (upstream uses per-square-meter density); clamping {density}"
            );
        }
        let item = voxel_core::instancing::InstanceLibraryItem {
            name: name.to_string(),
            density: density.min(1.0),
            min_scale,
            max_scale,
            ..Default::default()
        };
        let Ok(index) = i32::try_from(self.items.len()) else {
            godot_error!("VoxelInstancer.add_item: too many scatter items");
            return -1;
        };
        self.items.add_item(item);
        self.item_ids.push(index);
        self.item_looks
            .push(ItemLook::MultiMesh(MultiMeshLook::placeholder()));
        self.item_ground.push(GroundCheck::default());
        self.drop_everything();
        index
    }

    /// Assign the mesh this item shows. Assigning a mesh switches the item
    /// back to MultiMesh and clears its scene.
    #[func]
    fn set_item_mesh(&mut self, index: i32, mesh: Gd<Mesh>) {
        let Some(index) = self.own_item(index, "set_item_mesh") else {
            return;
        };
        if matches!(self.item_looks[index], ItemLook::Scene(_)) {
            self.item_looks[index] = ItemLook::MultiMesh(MultiMeshLook::placeholder());
        }
        if let ItemLook::MultiMesh(look) = &mut self.item_looks[index] {
            look.meshes = vec![Some(mesh)];
        }
        self.items.items[index].mesh_type = InstanceMeshType::MultiMesh;
        self.drop_everything();
    }

    /// Assign the scene instantiated per instance of this item: every
    /// scattered instance then spawns a real `Node3D` (the scene's root,
    /// placed at the instance) instead of joining a MultiMesh. Assigning a
    /// scene clears the item's mesh. Rejected, with one error, when the scene
    /// cannot be instantiated or its root is not a `Node3D`.
    #[func]
    fn set_item_scene(&mut self, index: i32, scene: Gd<PackedScene>) {
        let Some(index) = self.own_item(index, "set_item_scene") else {
            return;
        };
        if !scene_root_is_node3d(&scene) {
            godot_error!(
                "VoxelInstancer.set_item_scene: scene root must be a Node3D; assignment rejected"
            );
            return;
        }
        self.item_looks[index] = ItemLook::Scene(Some(scene));
        self.items.items[index].mesh_type = InstanceMeshType::Scene;
        self.drop_everything();
    }

    /// The scene assigned to an item, or `null` when it has none.
    #[func]
    fn get_item_scene(&self, index: i32) -> Option<Gd<PackedScene>> {
        match self
            .item_looks
            .get(usize::try_from(index).unwrap_or(usize::MAX))
        {
            Some(ItemLook::Scene(scene)) => scene.clone(),
            _ => None,
        }
    }

    /// Get the number of items.
    #[func]
    fn get_item_count(&self) -> i32 {
        i32::try_from(self.items.len()).unwrap_or(i32::MAX)
    }

    /// Set the random seed for scatter.
    #[func]
    fn set_seed(&mut self, seed: i64) {
        let Ok(seed) = u32::try_from(seed) else {
            godot_error!("VoxelInstancer.set_seed: seed must be between zero and u32::MAX");
            return;
        };
        self.config.seed = seed;
    }

    /// Generate instances from a VoxelBufferGD's surface: where the signed
    /// distances cross zero when the buffer holds any, else where air rests
    /// on block models. Returns the total instance count. The result replaces
    /// this node's children: MultiMesh items upload one
    /// `MultiMeshInstance3D` each, scene items spawn one `Node3D` per
    /// instance.
    #[func]
    fn scatter_from_buffer(&mut self, buffer: Gd<VoxelBufferGD>) -> i32 {
        if self.items.is_empty() {
            return 0;
        }
        if !self.density_multiplier.is_finite() {
            godot_error!("VoxelInstancer.scatter_from_buffer: density multiplier must be finite");
            return 0;
        }
        // Try to cast to VoxelBufferGD for direct field access.
        if let Ok(buf_gd) = buffer.clone().try_cast::<VoxelBufferGD>() {
            let bound = buf_gd.bind();
            // A buffer holding distances is a smooth one: the surface
            // follows them. Otherwise it is blocky.
            let holds_distances =
                bound.core_buffer().channel_depth(ChannelId::Sdf.index()) != ChannelDepth::Bit8;
            let (positions, normals) =
                crate::terrain::surface_points_of(bound.core_buffer(), holds_distances);
            drop(bound);
            drop(buf_gd);

            if positions.is_empty() {
                // The contract says the result replaces this node's children:
                // an emptied surface must clear the previous scatter, not
                // keep it rendering.
                self.clear_uploads();
                return 0;
            }

            let mut total = 0i64;
            let mut by_item: Vec<Vec<voxel_core::instancing::scatter::BlockInstanceData>> =
                Vec::new();
            for (idx, item) in self.items.items.iter().enumerate() {
                let Ok(seed_offset) = u32::try_from(idx) else {
                    godot_error!("VoxelInstancer.scatter_from_buffer: too many scatter items");
                    return 0;
                };
                let gen = RandomScatterGenerator {
                    density: item.density * self.density_multiplier,
                    min_scale: item.min_scale,
                    max_scale: item.max_scale,
                    snap_to_normal: item.snap_to_normal,
                };
                let result = gen.generate(&positions, &normals, seed_offset, &self.config);
                let Ok(count) = i64::try_from(result.len()) else {
                    godot_error!(
                        "VoxelInstancer.scatter_from_buffer: instance count exceeds i64 range"
                    );
                    return 0;
                };
                let Some(next_total) = total.checked_add(count) else {
                    godot_error!("VoxelInstancer.scatter_from_buffer: instance count overflow");
                    return 0;
                };
                total = next_total;
                by_item.push(result);
            }
            self.upload_scatter_instances(&by_item);
            return i32::try_from(total).unwrap_or(i32::MAX);
        }
        godot_error!("VoxelInstancer.scatter_from_buffer: argument must be a VoxelBuffer");
        0
    }

    /// Generate instances from dummy surface positions (test/debug).
    /// Returns the total instance count.
    #[func]
    fn scatter_test(&mut self, count: i32) -> i32 {
        let Ok(count) = validate_script_item_count(count) else {
            godot_error!("VoxelInstancer.scatter_test: count must fit the script allocation limit");
            return 0;
        };
        if self.items.is_empty() {
            return 0;
        }
        if !self.density_multiplier.is_finite() {
            godot_error!("VoxelInstancer.scatter_test: density multiplier must be finite");
            return 0;
        }
        let positions: Vec<Vector3f> = (0..count)
            .map(|i| Vector3f::new(i as f32, 0.0, 0.0))
            .collect();
        let normals = vec![Vector3f::new(0.0, 1.0, 0.0); count];
        let gen = RandomScatterGenerator {
            density: self.items.items[0].density * self.density_multiplier,
            min_scale: self.items.items[0].min_scale,
            max_scale: self.items.items[0].max_scale,
            snap_to_normal: true,
        };
        let result = gen.generate(&positions, &normals, 0, &self.config);
        self.upload_scatter_instances(std::slice::from_ref(&result));
        i32::try_from(result.len()).unwrap_or(i32::MAX)
    }

    /// Stream instances for every currently paged mesh block of a parent
    /// `VoxelTerrain` / `VoxelLodTerrain`. Called from `_process`; also
    /// available as a one-shot from GDScript.
    #[func]
    fn sync_stream(&mut self) -> i32 {
        self.take_library_if_changed();
        if self.items.is_empty() || !self.density_multiplier.is_finite() {
            return self.resident_count();
        }
        // The seed and the density multiplier decide every scatter: a change
        // of either starts over, rather than waiting for blocks to reload.
        let settings = (self.config.seed, self.density_multiplier.to_bits());
        if settings != self.scatter_settings_seen {
            self.scatter_settings_seen = settings;
            if !self.instance_blocks.is_empty() {
                self.drop_everything();
            }
        }
        let Some(locations) = self.parent_mesh_locations() else {
            return self.resident_count();
        };
        let revision = self.parent_mesh_revision();
        self.scatter_edited_blocks(revision);
        // The wanted set is only taken again when a mesh block came, changed
        // or left: an idle frame costs one comparison.
        if revision != self.wanted_revision {
            self.wanted_revision = revision;
            self.wanted_blocks = locations.iter().copied().collect();
            let block_size = self.parent_block_size();
            // Deterministic order for both lists: HashMap iteration would
            // leak random ordering into the scene-tree child order.
            let mut stale: Vec<(Vector3i, u8)> = self
                .instance_blocks
                .keys()
                .filter(|(pos, lod)| !self.wanted_blocks.contains(&(pos.x, pos.y, pos.z, *lod)))
                .collect();
            stale.sort_unstable_by_key(|(pos, lod)| (pos.x, pos.y, pos.z, *lod));
            for (pos, lod) in stale {
                self.unload_instance_block(pos, lod);
            }
            // The instancer spawns in the finest blocks only.
            let mut missing: Vec<(Vector3i, u8)> = self
                .wanted_blocks
                .iter()
                .filter(|(.., lod)| *lod == 0)
                .map(|(x, y, z, lod)| (Vector3i::new(*x, *y, *z), *lod))
                .filter(|(pos, lod)| !self.instance_blocks.contains(*pos, *lod))
                .collect();
            missing.sort_unstable_by_key(|(pos, lod)| (pos.x, pos.y, pos.z, *lod));
            for (pos, lod) in missing {
                self.load_instance_block(pos, lod, block_size);
            }
        }
        self.update_mesh_lods();
        self.update_collision_distances();
        self.redraw_debug();
        self.resident_count()
    }

    /// Number of resident streamed instance blocks.
    #[func]
    fn get_streamed_block_count(&self) -> i32 {
        i32::try_from(self.instance_blocks.len()).unwrap_or(i32::MAX)
    }

    /// Number of instances across all streamed blocks.
    #[func]
    fn get_streamed_instance_count(&self) -> i32 {
        i32::try_from(self.instance_blocks.instance_count()).unwrap_or(i32::MAX)
    }

    /// Number of instance blocks the instancer holds.
    #[func]
    fn debug_get_block_count(&self) -> i64 {
        self.instance_blocks.len() as i64
    }

    /// How many instances each item has over the blocks the instancer holds:
    /// `{item id: count}`.
    #[func]
    fn debug_get_instance_counts(&self) -> VarDictionary {
        let mut counts: BTreeMap<i32, i64> = BTreeMap::new();
        for (position, lod) in self.instance_blocks.keys() {
            let Some(block) = self.instance_blocks.get(position, lod) else {
                continue;
            };
            for instance in &block.instances {
                if let Some(id) = self.item_ids.get(instance.item_index as usize) {
                    *counts.entry(*id).or_insert(0) += 1;
                }
            }
        }
        let mut dict = VarDictionary::new();
        for (id, count) in counts {
            dict.set(&id.to_variant(), &count.to_variant());
        }
        dict
    }

    /// What the instancer holds in the block under `world_position` for the
    /// item `item_id`: `lod_index`, `aabb`, `grid_position` and `allocated`
    /// always; then `mesh_lod`, the `instances` as transforms, the `bodies`
    /// and the `scenes` when the block is allocated. The transforms come
    /// from what the instancer generated, so they read the same with and
    /// without a renderer.
    #[func]
    fn debug_get_block_infos(&self, world_position: Vector3, item_id: i64) -> VarDictionary {
        let mut dict = VarDictionary::new();
        let Some(item_index) = self.item_index_of(item_id) else {
            godot_error!("VoxelInstancer.debug_get_block_infos: invalid item id {item_id}");
            return dict;
        };
        let Ok(block_size) = u32::try_from(self.parent_block_size().max(1)) else {
            return dict;
        };
        let shift = block_size.trailing_zeros();
        let floored = |value: f32| value.floor() as i32;
        let block_position = Vector3i::new(
            floored(world_position.x),
            floored(world_position.y),
            floored(world_position.z),
        ) >> shift;
        let origin = block_position * block_size as i32;
        dict.set("lod_index", &0_i64.to_variant());
        dict.set(
            "aabb",
            &Aabb::new(
                Vector3::new(origin.x as f32, origin.y as f32, origin.z as f32),
                Vector3::splat(block_size as f32),
            )
            .to_variant(),
        );
        dict.set(
            "grid_position",
            &godot::builtin::Vector3i::new(block_position.x, block_position.y, block_position.z)
                .to_variant(),
        );
        let key = (block_position.x, block_position.y, block_position.z, 0);
        let allocated = self.instance_blocks.contains(block_position, 0);
        dict.set("allocated", &allocated.to_variant());
        if !allocated {
            return dict;
        }
        let mesh_lod = self
            .streamed_nodes
            .get(&key)
            .and_then(|nodes| {
                nodes.iter().find_map(|node| match node {
                    StreamedInstanceNode::MultiMesh {
                        item_index: index,
                        level,
                        ..
                    } if *index == item_index => Some(*level as i64),
                    _ => None,
                })
            })
            .unwrap_or(0);
        dict.set("mesh_lod", &mesh_lod.to_variant());
        let mut instances = VarArray::new();
        if let Some(block) = self.instance_blocks.get(block_position, 0) {
            for instance in block
                .instances
                .iter()
                .filter(|instance| instance.item_index as usize == item_index)
            {
                instances.push(&instance_transform(instance).to_variant());
            }
        }
        dict.set("instances", &instances);
        let scenes: VarArray = self
            .streamed_nodes
            .get(&key)
            .map(|nodes| {
                nodes
                    .iter()
                    .filter(|node| {
                        matches!(node, StreamedInstanceNode::Scene { .. })
                            && node.item_index() == item_index
                    })
                    .filter_map(|node| match node {
                        StreamedInstanceNode::Scene { root, .. } => Some(root.to_variant()),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        // The collider nodes of the item in the block.
        let bodies: VarArray = self
            .streamed_nodes
            .get(&key)
            .map(|nodes| {
                nodes
                    .iter()
                    .filter(|node| node.item_index() == item_index)
                    .filter_map(|node| match node {
                        // One freed by the user has left already.
                        StreamedInstanceNode::Body { body, .. } => {
                            body.is_instance_valid().then(|| body.to_variant())
                        }
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        dict.set("bodies", &bodies);
        dict.set("scenes", &scenes);
        dict
    }

    /// Show or hide the debug draw of the node: the boxes of its blocks, as
    /// the draw flags say. Off by default.
    #[func]
    fn debug_set_draw_enabled(&mut self, enabled: bool) {
        self.debug_draw_enabled = enabled;
        self.debug_draw_stale = true;
        self.redraw_debug();
    }

    /// Whether the debug draw shows.
    #[func]
    fn debug_is_draw_enabled(&self) -> bool {
        self.debug_draw_enabled
    }

    /// Set one of the draw flags: `DEBUG_DRAW_ALL_BLOCKS` draws a box around
    /// every block the node holds, `DEBUG_DRAW_EDITED_BLOCKS` around those an
    /// edit of the terrain scattered again (green) and those with a removal
    /// nothing saved (yellow).
    #[func]
    fn debug_set_draw_flag(&mut self, flag: i64, enabled: bool) {
        let Some(bit) = Self::draw_flag_bit(flag) else {
            godot_error!(
                "VoxelInstancer.debug_set_draw_flag: flag must be one of the DEBUG_DRAW_* constants"
            );
            return;
        };
        if enabled {
            self.debug_draw_flags |= bit;
        } else {
            self.debug_draw_flags &= !bit;
        }
        self.debug_draw_stale = true;
        self.redraw_debug();
    }

    /// Whether a draw flag is set.
    #[func]
    fn debug_get_draw_flag(&self, flag: i64) -> bool {
        match Self::draw_flag_bit(flag) {
            Some(bit) => self.debug_draw_flags & bit != 0,
            None => {
                godot_error!(
                    "VoxelInstancer.debug_get_draw_flag: flag must be one of the DEBUG_DRAW_* constants"
                );
                false
            }
        }
    }

    /// Save what the node shows as a scene, at `fpath`: a root named
    /// `VoxelInstancerRoot` with one child per MultiMesh item, holding a
    /// `MultiMeshInstance3D` per block of its instances, with the mesh and
    /// the look of the item. The meshes are bundled in the file. Scene items
    /// are left out, as upstream does.
    #[func]
    fn debug_dump_as_scene(&self, fpath: GString) {
        if fpath.is_empty() {
            godot_error!("VoxelInstancer.debug_dump_as_scene: a file path is required");
            return;
        }
        let root = self.dump_nodes();
        let error = crate::debug_draw::save_scene_tree(root.upcast::<Node>(), &fpath);
        if error.ord() != 0 {
            godot_error!(
                "VoxelInstancer.debug_dump_as_scene: the scene could not be saved (error {})",
                error.ord()
            );
        }
    }

    /// Remove every instance whose origin is inside the sphere. `center` is
    /// in the node's own coordinates. What the item of each removed instance
    /// asks for happens to it. The removal lasts while the blocks stay
    /// loaded, edits of the terrain included; they unload when the viewer
    /// moves away.
    #[func]
    fn remove_instances_in_sphere(&mut self, center: Vector3, radius: f64) {
        if !center.is_finite() || !radius.is_finite() || radius < 0.0 {
            godot_error!(
                "VoxelInstancer.remove_instances_in_sphere: center and radius must be finite, and the radius not negative"
            );
            return;
        }
        let center = Vector3f::new(center.x, center.y, center.z);
        let radius_squared = (radius * radius) as f32;
        let (changed, removed) = self.instance_blocks.retain_instances(|instance| {
            v3::length_squared(instance.position - center) >= radius_squared
        });
        // What was removed on purpose must not come back when its block is
        // scattered again, as after an edit of the terrain next to it.
        for removed in &removed {
            let key = (
                removed.position_in_blocks.x,
                removed.position_in_blocks.y,
                removed.position_in_blocks.z,
                removed.lod_index,
            );
            self.removed_instances
                .entry(key)
                .or_default()
                .insert(instance_key(&removed.instance));
        }
        for (position, lod) in changed {
            let key = (position.x, position.y, position.z, lod);
            if let Some(nodes) = self.streamed_nodes.remove(&key) {
                self.free_streamed_nodes(nodes, false);
            }
            let Some(block) = self.instance_blocks.get(position, lod) else {
                continue;
            };
            let by_item = bucket_instances_by_item(&block.instances, self.items.len());
            let nodes = self.upload_block_instances(position, lod, &by_item, false);
            self.streamed_nodes.insert(key, nodes);
        }
        for item_index in 0..self.items.len() {
            let of_item: Vec<BlockInstanceData> = removed
                .iter()
                .filter(|removed| removed.instance.item_index as usize == item_index)
                .map(|removed| removed.instance)
                .collect();
            self.announce_removals(item_index, &of_item);
        }
        // The blocks with a removal show in the debug draw.
        self.debug_draw_stale |= !removed.is_empty();
    }
}

impl VoxelInstancerGD {
    /// Free the children created by the last one-shot scatter. Nodes are
    /// removed from the tree before `queue_free` so same-frame re-scatters
    /// never present two generations as siblings (Godot would otherwise
    /// auto-mangle the new children's names for the rest of the frame).
    fn clear_uploads(&mut self) {
        let mut instances = std::mem::take(&mut self.uploaded_instances);
        let mut scenes = std::mem::take(&mut self.uploaded_scene_nodes);
        for mut old in instances.drain(..) {
            self.base_mut().remove_child(&old);
            old.queue_free();
        }
        for mut old in scenes.drain(..) {
            self.base_mut().remove_child(&old);
            old.queue_free();
        }
    }

    fn upload_scatter_instances(&mut self, by_item: &[Vec<BlockInstanceData>]) {
        self.clear_uploads();
        for (item_index, instances) in by_item.iter().enumerate() {
            if instances.is_empty() {
                continue;
            }
            if let Some(ItemLook::Scene(scene)) = self.item_looks.get(item_index) {
                let Some(scene) = scene.clone() else {
                    continue;
                };
                for root in instantiate_scene_nodes(
                    &scene,
                    &format!("scatter_scene_{item_index}"),
                    instances,
                ) {
                    self.base_mut().add_child(&root);
                    self.uploaded_scene_nodes.push(root);
                }
                continue;
            }
            let mesh = self.mesh_at(item_index, 0);
            let mut node =
                self.multimesh_node(mesh, instances, &format!("scatter_item_{item_index}"));
            self.apply_look(item_index, &mut node);
            self.base_mut().add_child(&node);
            self.uploaded_instances.push(node);
        }
    }

    fn parent_mesh_locations(&self) -> Option<Vec<(i32, i32, i32, u8)>> {
        let parent = self.base().get_parent()?;
        if let Ok(terrain) = parent.clone().try_cast::<crate::terrain::VoxelTerrain>() {
            return Some(unpack_mesh_locations(
                terrain.bind().get_mesh_block_locations(),
            ));
        }
        if let Ok(terrain) = parent.try_cast::<crate::resources2::VoxelLodTerrainGD>() {
            return Some(unpack_mesh_locations(
                terrain.bind().get_mesh_block_locations(),
            ));
        }
        None
    }

    /// Whether the parent terrain's surface is made of distances rather than
    /// block models. So is a terrain that is not there yet.
    fn parent_is_smooth(&self) -> bool {
        let Some(parent) = self.base().get_parent() else {
            return true;
        };
        if let Ok(terrain) = parent.clone().try_cast::<crate::terrain::VoxelTerrain>() {
            return terrain.bind().surface_is_smooth();
        }
        if let Ok(terrain) = parent.try_cast::<crate::resources2::VoxelLodTerrainGD>() {
            return terrain.bind().surface_is_smooth();
        }
        true
    }

    /// Whether the parent terrain's block at `position` holds voxel data.
    fn parent_block_has_models(&self, position: Vector3i) -> bool {
        let Some(parent) = self.base().get_parent() else {
            return false;
        };
        if let Ok(terrain) = parent.clone().try_cast::<crate::terrain::VoxelTerrain>() {
            return terrain.bind().block_has_models(position);
        }
        if let Ok(terrain) = parent.try_cast::<crate::resources2::VoxelLodTerrainGD>() {
            return terrain.bind().block_has_models(position);
        }
        false
    }

    fn parent_mesh_revision(&self) -> i64 {
        let Some(parent) = self.base().get_parent() else {
            return 0;
        };
        if let Ok(terrain) = parent.clone().try_cast::<crate::terrain::VoxelTerrain>() {
            return terrain.bind().get_mesh_revision();
        }
        if let Ok(terrain) = parent.try_cast::<crate::resources2::VoxelLodTerrainGD>() {
            return terrain.bind().get_mesh_revision();
        }
        0
    }

    /// The revision the parent terrain's mesh block was last meshed at.
    fn parent_mesh_block_revision(&self, position: Vector3i, lod: u8) -> Option<u64> {
        let parent = self.base().get_parent()?;
        if let Ok(terrain) = parent.clone().try_cast::<crate::terrain::VoxelTerrain>() {
            return terrain.bind().mesh_block_revision(position, lod);
        }
        if let Ok(terrain) = parent.try_cast::<crate::resources2::VoxelLodTerrainGD>() {
            return terrain.bind().mesh_block_revision(position, lod);
        }
        None
    }

    /// Whether the ground an instance stands on is still there, for an item
    /// of a terrain of distances: the distance is read a little along the
    /// instance's up axis, as its item says, and counts as air beyond what
    /// the item accepts. `None` when the terrain holds no distances to tell.
    fn still_grounded(&self, instance: &BlockInstanceData) -> Option<bool> {
        let ground = self.item_ground.get(instance.item_index as usize)?;
        // Where the instance's up axis points.
        let up = instance.up_axis();
        let position = Vector3f::new(
            instance.position.x + up.x * ground.offset,
            instance.position.y + up.y * ground.offset,
            instance.position.z + up.z * ground.offset,
        );
        let parent = self.base().get_parent()?;
        let distance =
            if let Ok(terrain) = parent.clone().try_cast::<crate::terrain::VoxelTerrain>() {
                terrain.bind().interpolated_sdf(position)
            } else if let Ok(terrain) = parent.try_cast::<crate::resources2::VoxelLodTerrainGD>() {
                terrain.bind().interpolated_sdf(position)
            } else {
                None
            };
        distance.map(|sdf| sdf <= ground.threshold)
    }

    fn parent_block_size(&self) -> i32 {
        let Some(parent) = self.base().get_parent() else {
            return 16;
        };
        if let Ok(terrain) = parent.clone().try_cast::<crate::terrain::VoxelTerrain>() {
            return terrain.bind().get_mesh_block_size().max(1);
        }
        if let Ok(terrain) = parent.try_cast::<crate::resources2::VoxelLodTerrainGD>() {
            return terrain.bind().get_mesh_block_size().max(1);
        }
        16
    }

    fn parent_surface_points(
        &self,
        position: Vector3i,
        block_size: i32,
    ) -> (Vec<Vector3f>, Vec<Vector3f>) {
        let Some(parent) = self.base().get_parent() else {
            return (Vec::new(), Vec::new());
        };
        if let Ok(terrain) = parent.clone().try_cast::<crate::terrain::VoxelTerrain>() {
            return terrain
                .bind()
                .surface_points_for_block(position, block_size);
        }
        if let Ok(terrain) = parent.try_cast::<crate::resources2::VoxelLodTerrainGD>() {
            return terrain
                .bind()
                .surface_points_for_block(position, block_size);
        }
        (Vec::new(), Vec::new())
    }

    /// The viewers of the parent terrain, where they stand in its voxels,
    /// and how far the terrain loads its finest blocks around them.
    fn parent_viewers(&self) -> (Vec<Vector3f>, f32) {
        let Some(parent) = self.base().get_parent() else {
            return (Vec::new(), 0.0);
        };
        let mut viewers = Vec::new();
        let mut distance = 0.0f32;
        let Ok(space) = parent.clone().try_cast::<Node3D>() else {
            return (viewers, distance);
        };
        let to_terrain = space.get_global_transform().affine_inverse();
        for child in parent.get_children().iter_shared() {
            let Ok(viewer) = child.clone().try_cast::<crate::terrain::VoxelViewer>() else {
                continue;
            };
            let bound = viewer.bind();
            let position = to_terrain * bound.get_world_position();
            let viewer_distance = bound.view_distance_voxels();
            drop(bound);
            viewers.push(Vector3f::new(position.x, position.y, position.z));
            // How far the terrain loads its finest blocks around a viewer.
            // The terrain never loads further than its own maximum, and a
            // terrain of several levels has the distance of its finest one.
            if let Ok(terrain) = parent.clone().try_cast::<crate::terrain::VoxelTerrain>() {
                distance = distance.max(
                    viewer_distance
                        .min(terrain.bind().max_view_distance_voxels())
                        .max(0) as f32,
                );
            } else if let Ok(terrain) = parent
                .clone()
                .try_cast::<crate::resources2::VoxelLodTerrainGD>()
            {
                distance = distance.max(terrain.bind().finest_lod_distance_voxels().max(0) as f32);
            }
        }
        (viewers, distance)
    }

    /// How many instances the blocks of the node hold.
    fn resident_count(&self) -> i32 {
        i32::try_from(self.instance_blocks.instance_count()).unwrap_or(i32::MAX)
    }

    /// The index of the item whose id is `item_id`, or `None` with an error.
    fn item_index_of(&self, item_id: i64) -> Option<usize> {
        let id = i32::try_from(item_id).ok()?;
        let index = self.item_ids.iter().position(|item| *item == id)?;
        Some(index)
    }

    /// The index of the item `index` made by `add_item`, when the node has
    /// no library and `index` is one of its items.
    fn own_item(&self, index: i32, caller: &str) -> Option<usize> {
        if self.library_resource.is_some() {
            godot_error!("VoxelInstancer.{caller}: the items come from the library of the node");
            return None;
        }
        let index = usize::try_from(index)
            .ok()
            .filter(|index| *index < self.items.len());
        if index.is_none() {
            godot_error!("VoxelInstancer.{caller}: index is out of range");
        }
        index
    }

    /// Take the items of the library again when it or one of them changed.
    fn take_library_if_changed(&mut self) {
        let Some(library) = self.library_resource.clone() else {
            return;
        };
        let (identity, items, looks, grounds) = read_library(&library);
        if self.library_identity.as_ref() == Some(&identity) {
            return;
        }
        let ids: Vec<i32> = identity.0.iter().map(|item| item.id).collect();
        self.library_identity = Some(identity);
        let mut taken = InstanceLibrary::new();
        for item in items {
            taken.add_item(item);
        }
        self.items = taken;
        self.item_ids = ids;
        self.item_looks = looks;
        self.item_ground = grounds;
        self.drop_everything();
    }

    /// Forget every streamed instance and node, then show the blocks again
    /// from scratch on the next update. Blocks emptied by a removal in a
    /// sphere are forgotten too: new items scatter anew.
    fn drop_everything(&mut self) {
        self.lod_update_cursor = 0;
        let resident: Vec<(Vector3i, u8)> = self.instance_blocks.keys().collect();
        for (position, lod) in resident {
            self.unload_instance_block(position, lod);
        }
        let leftover: Vec<StreamedInstanceNode> = self
            .streamed_nodes
            .drain()
            .flat_map(|(_, nodes)| nodes)
            .collect();
        self.free_streamed_nodes(leftover, true);
        // A fresh start: the next update takes the wanted blocks and loads
        // everything as if new.
        self.wanted_revision = -1;
    }

    /// Scatter again the resident blocks the terrain meshed since the last
    /// update. An edit remeshes them under the same keys, which the wanted
    /// set cannot tell; the revision of their mesh can.
    fn scatter_edited_blocks(&mut self, revision: i64) {
        if revision == self.mesh_revision_seen {
            return;
        }
        self.mesh_revision_seen = revision;
        let mut edited: Vec<(Vector3i, u8, u64)> = self
            .block_mesh_revisions
            .iter()
            .filter_map(|(key, seen)| {
                let position = Vector3i::new(key.0, key.1, key.2);
                let current = self.parent_mesh_block_revision(position, key.3)?;
                (current != *seen).then_some((position, key.3, current))
            })
            .collect();
        edited.sort_unstable_by_key(|(pos, lod, _)| (pos.x, pos.y, pos.z, *lod));
        let block_size = self.parent_block_size();
        for (position, lod, current) in edited {
            self.scatter_block_again(position, lod, block_size);
            self.block_mesh_revisions
                .insert((position.x, position.y, position.z, lod), current);
            self.debug_draw_stale |= self
                .edited_blocks
                .insert((position.x, position.y, position.z, lod));
        }
    }

    /// The mesh an item shows at a level of detail: its own, or a box when
    /// it has none there.
    fn mesh_at(&self, item_index: usize, level: usize) -> Gd<Mesh> {
        let mesh = match self.item_looks.get(item_index) {
            Some(ItemLook::MultiMesh(look)) => look.meshes.get(level).cloned().flatten(),
            _ => None,
        };
        mesh.unwrap_or_else(|| BoxMesh::new_gd().upcast::<Mesh>())
    }

    /// A `MultiMeshInstance3D` drawing `instances` with `mesh`, looking as
    /// the item says.
    fn multimesh_node(
        &self,
        mesh: Gd<Mesh>,
        instances: &[BlockInstanceData],
        name: &str,
    ) -> Gd<MultiMeshInstance3D> {
        let mut multimesh = MultiMesh::new_gd();
        multimesh.set_transform_format(TransformFormat::TRANSFORM_3D);
        let Ok(count) = i32::try_from(instances.len()) else {
            return MultiMeshInstance3D::new_alloc();
        };
        multimesh.set_mesh(&mesh);
        multimesh.set_instance_count(count);
        for (i, instance) in instances.iter().enumerate() {
            let Ok(index) = i32::try_from(i) else {
                break;
            };
            multimesh.set_instance_transform(index, instance_transform(instance));
        }
        let mut node = MultiMeshInstance3D::new_alloc();
        node.set_multimesh(&multimesh);
        node.set_name(name);
        node
    }

    /// Give a MultiMesh node the look of its item: material, render layer,
    /// shadows and global illumination.
    fn apply_look(&self, item_index: usize, node: &mut Gd<MultiMeshInstance3D>) {
        use godot::classes::geometry_instance_3d::{GiMode, ShadowCastingSetting};
        let Some(ItemLook::MultiMesh(look)) = self.item_looks.get(item_index) else {
            return;
        };
        if let Some(material) = &look.material_override {
            node.set_material_override(material);
        }
        node.set_layer_mask(look.render_layer);
        let ord = |value: i64| i32::try_from(value).unwrap_or(-1);
        if let Some(mode) = ShadowCastingSetting::try_from_ord(ord(look.cast_shadow)) {
            node.set_cast_shadows_setting(mode);
        }
        if let Some(mode) = GiMode::try_from_ord(ord(look.gi_mode)) {
            node.set_gi_mode(mode);
        }
    }

    fn load_instance_block(&mut self, position: Vector3i, lod_index: u8, block_size: i32) {
        let instances = self.scatter_block(position, block_size);
        let by_item = bucket_instances_by_item(&instances, self.items.len());
        let nodes = self.upload_block_instances(position, lod_index, &by_item, true);
        self.streamed_nodes
            .insert((position.x, position.y, position.z, lod_index), nodes);
        self.block_mesh_revisions.insert(
            (position.x, position.y, position.z, lod_index),
            self.parent_mesh_block_revision(position, lod_index)
                .unwrap_or(0),
        );
        self.instance_blocks
            .upsert(voxel_core::instancing::InstanceBlock::new(
                position, lod_index, instances,
            ));
    }

    /// The instances the items scatter over the surface of a block.
    fn scatter_block(&mut self, position: Vector3i, block_size: i32) -> Vec<BlockInstanceData> {
        let (positions, normals) = self.parent_surface_points(position, block_size);
        // A block of air has no points on any terrain. Only block models can
        // be missed as a whole, when the terrain is not what the extractor
        // expects.
        let all_air = self.parent_is_smooth() || !self.parent_block_has_models(position);
        if positions.is_empty() && !all_air && !self.warned_no_surface {
            self.warned_no_surface = true;
            godot_warn!(
                "VoxelInstancer: a mesh block holds voxels but no surface points. Blocky \
                 terrain gives points on the tops of its models, where air rests on solid \
                 ground; smooth terrain along its signed distances."
            );
        }
        voxel_core::instancing::scatter_block_instances(
            &self.items,
            &self.config,
            self.density_multiplier,
            &positions,
            &normals,
        )
    }

    /// Scatter a block again after the terrain meshed it anew. The instances
    /// that come back are the same ones; the others are removed, and their
    /// item is told so. Instances removed on purpose stay removed.
    fn scatter_block_again(&mut self, position: Vector3i, lod_index: u8, block_size: i32) {
        let Some(old) = self.instance_blocks.remove(position, lod_index) else {
            return;
        };
        let key = (position.x, position.y, position.z, lod_index);
        let mut instances = self.scatter_block(position, block_size);
        let removed_here = self.removed_instances.get(&key);
        if removed_here.is_some_and(|keys| !keys.is_empty()) {
            instances.retain(|instance| {
                !removed_here.is_some_and(|keys| keys.contains(&instance_key(instance)))
            });
        }
        let still_there: HashSet<(u32, [u32; 3])> = instances.iter().map(instance_key).collect();
        let mut removed: Vec<Vec<BlockInstanceData>> = vec![Vec::new(); self.items.len()];
        let mut grounded: Vec<BlockInstanceData> = Vec::new();
        for instance in &old.instances {
            if still_there.contains(&instance_key(instance)) {
                continue;
            }
            // Its point moved or went. It stands on as it was while the
            // ground under it is still there, as its item sees it.
            if self.still_grounded(instance) == Some(true) {
                grounded.push(*instance);
            } else if let Some(slot) = removed.get_mut(instance.item_index as usize) {
                slot.push(*instance);
            }
        }
        if !grounded.is_empty() {
            // What was scattered within a voxel of them gives way to them.
            instances.retain(|instance| {
                !grounded.iter().any(|kept| {
                    kept.item_index == instance.item_index
                        && v3::length_squared(kept.position - instance.position) < 1.0
                })
            });
            instances.extend(grounded);
        }
        if instances == old.instances {
            // Nothing moved: the nodes of the block stay as they are.
            self.instance_blocks.upsert(old);
            return;
        }
        if let Some(nodes) = self.streamed_nodes.remove(&key) {
            self.free_streamed_nodes(nodes, false);
        }
        for (item_index, removed) in removed.iter().enumerate() {
            self.announce_removals(item_index, removed);
        }
        let by_item = bucket_instances_by_item(&instances, self.items.len());
        let nodes = self.upload_block_instances(position, lod_index, &by_item, false);
        self.streamed_nodes.insert(key, nodes);
        self.instance_blocks
            .upsert(voxel_core::instancing::InstanceBlock::new(
                position, lod_index, instances,
            ));
    }

    /// Forget a block, its nodes and what was removed from it on purpose. Gone
    /// for good or for a fresh start, its next load scatters it as if new.
    fn unload_instance_block(&mut self, position: Vector3i, lod_index: u8) {
        self.instance_blocks.remove(position, lod_index);
        let key = (position.x, position.y, position.z, lod_index);
        self.colliders_on.retain(|(block, _)| *block != key);
        if let Some(nodes) = self.streamed_nodes.remove(&key) {
            self.free_streamed_nodes(nodes, true);
        }
        self.removed_instances.remove(&key);
        self.block_mesh_revisions.remove(&key);
        if self.edited_blocks.remove(&key) {
            self.debug_draw_stale = true;
        }
    }

    /// The bit of a draw flag in `debug_draw_flags`, or `None` with an error
    /// when `flag` names none.
    fn draw_flag_bit(flag: i64) -> Option<u32> {
        u32::try_from(flag)
            .ok()
            .filter(|flag| *flag < Self::DEBUG_DRAW_FLAGS_COUNT as u32)
            .map(|flag| 1 << flag)
    }

    /// Bring the lines of the debug draw in step with the blocks, when they
    /// are out of date. Without the draw on, or a flag set, there are none.
    fn redraw_debug(&mut self) {
        if !self.debug_draw_stale {
            return;
        }
        self.debug_draw_stale = false;
        let shows = self.debug_draw_enabled && self.debug_draw_flags != 0;
        let boxes = if shows {
            self.debug_boxes()
        } else {
            Vec::new()
        };
        // The lines are the node's own: freed with it, or by the user.
        self.debug_draw_node
            .take_if(|node| !node.is_instance_valid());
        if let Some(mesh) = crate::debug_draw::build_line_mesh(&boxes) {
            if let Some(node) = &mut self.debug_draw_node {
                node.set_mesh(&mesh);
            } else {
                let mut node = MeshInstance3D::new_alloc();
                node.set_name("debug_blocks");
                node.set_mesh(&mesh);
                // Lines over the terrain, not shadows on it.
                node.set_cast_shadows_setting(
                    godot::classes::geometry_instance_3d::ShadowCastingSetting::OFF,
                );
                self.base_mut().add_child(&node);
                self.debug_draw_node = Some(node);
            }
        } else if let Some(mut old) = self.debug_draw_node.take() {
            self.base_mut().remove_child(&old);
            old.queue_free();
        }
    }

    /// The boxes of the debug draw, as its flags say: every block in green,
    /// orange-red when it has no instance; the blocks an edit of the terrain
    /// scattered again in green, and those with a removal nothing saved in
    /// yellow. The last two are drawn a little larger than their block, so
    /// they show over the first.
    fn debug_boxes(&self) -> Vec<crate::debug_draw::DebugBox> {
        const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
        const WITHOUT_INSTANCE: [f32; 4] = [1.0, 0.25, 0.0, 1.0];
        const UNSAVED: [f32; 4] = [1.0, 1.0, 0.0, 1.0];
        let unit = self.parent_block_size().max(1) as f32;
        let mut boxes = Vec::new();
        if self.debug_draw_flags & (1 << Self::DEBUG_DRAW_ALL_BLOCKS) != 0 {
            let mut blocks: Vec<(Vector3i, u8)> = self.instance_blocks.keys().collect();
            blocks.sort_unstable_by_key(|(pos, lod)| (pos.x, pos.y, pos.z, *lod));
            for (position, lod) in blocks {
                let size = unit * (1u32 << lod) as f32;
                let has_instances = self
                    .instance_blocks
                    .get(position, lod)
                    .is_some_and(|block| !block.instances.is_empty());
                boxes.push(block_debug_box(
                    position,
                    size,
                    size,
                    if has_instances {
                        GREEN
                    } else {
                        WITHOUT_INSTANCE
                    },
                ));
            }
        }
        if self.debug_draw_flags & (1 << Self::DEBUG_DRAW_EDITED_BLOCKS) != 0 {
            let mut unsaved: Vec<BlockKey> = self
                .removed_instances
                .iter()
                .filter(|(_, removed)| !removed.is_empty())
                .map(|(key, _)| *key)
                .collect();
            unsaved.sort_unstable();
            let mut edited: Vec<BlockKey> = self
                .edited_blocks
                .iter()
                .filter(|key| !unsaved.contains(key))
                .copied()
                .collect();
            edited.sort_unstable();
            for (key, color) in edited
                .iter()
                .map(|key| (*key, GREEN))
                .chain(unsaved.iter().map(|key| (*key, UNSAVED)))
            {
                let position = Vector3i::new(key.0, key.1, key.2);
                // A little larger than the block, about the same on each
                // side, so it shows over the box of the first flag.
                let block_size = unit * (1u32 << key.3) as f32;
                boxes.push(block_debug_box(
                    position,
                    block_size,
                    block_size + unit * 0.04,
                    color,
                ));
            }
        }
        boxes
    }

    /// The instances of the node as a tree of nodes, for
    /// `debug_dump_as_scene` and the dump of a parent terrain. The nodes
    /// belong to the caller.
    pub(crate) fn dump_nodes(&self) -> Gd<Node3D> {
        let mut root = Node3D::new_alloc();
        root.set_name("VoxelInstancerRoot");
        root.set_transform(self.base().get_transform());
        let mut blocks: Vec<(Vector3i, u8)> = self.instance_blocks.keys().collect();
        blocks.sort_unstable_by_key(|(pos, lod)| (pos.x, pos.y, pos.z, *lod));
        for (item_index, look) in self.item_looks.iter().enumerate() {
            if !matches!(look, ItemLook::MultiMesh(_)) {
                continue;
            }
            let mut layer = Node3D::new_alloc();
            layer.set_name(&format!("Item{item_index}"));
            let mut holds_any = false;
            for (position, lod) in blocks.iter().copied() {
                let instances: Vec<BlockInstanceData> = self
                    .instance_blocks
                    .get(position, lod)
                    .map(|block| {
                        block
                            .instances
                            .iter()
                            .filter(|instance| instance.item_index as usize == item_index)
                            .copied()
                            .collect()
                    })
                    .unwrap_or_default();
                if instances.is_empty() {
                    continue;
                }
                holds_any = true;
                let mut node = self.multimesh_node(
                    self.mesh_at(item_index, 0),
                    &instances,
                    &format!("block_{}_{}_{}", position.x, position.y, position.z),
                );
                self.apply_look(item_index, &mut node);
                layer.add_child(&node);
            }
            if holds_any {
                root.add_child(&layer);
            } else {
                layer.free();
            }
        }
        root
    }

    /// Do what the item asks for its removed instances: put a scene in their
    /// place, under the node, or call `_on_instance_removed` on the item.
    fn announce_removals(&mut self, item_index: usize, removed: &[BlockInstanceData]) {
        let Some(ItemLook::MultiMesh(look)) = self.item_looks.get(item_index) else {
            return;
        };
        if removed.is_empty() || look.removal_behavior == 0 {
            return;
        }
        let scene = look.removal_scene.clone();
        let item = look.resource.clone();
        if look.removal_behavior == 1 {
            let Some(scene) = scene else {
                godot_error!(
                    "VoxelInstancer: an item removes instances with a scene, and has none"
                );
                return;
            };
            let mut roots = Vec::new();
            for instance in removed {
                let Some(node) = scene.instantiate() else {
                    godot_error!("VoxelInstancer: a removal scene failed to instantiate");
                    break;
                };
                if let Ok(mut root) = node.clone().try_cast::<Node3D>() {
                    root.set_transform(instance_transform(instance));
                } else {
                    godot_error!("VoxelInstancer: the root of a removal scene is not a Node3D");
                }
                roots.push(node);
            }
            for root in roots {
                self.base_mut().add_child(&root);
            }
            return;
        }
        let Some(item) = item else {
            return;
        };
        let Ok(mut item) =
            item.try_cast::<crate::resources3::VoxelInstanceLibraryMultiMeshItemGD>()
        else {
            return;
        };
        let instancer = self.to_gd();
        for instance in removed {
            item.bind_mut()
                .announce_removed_instance(instancer.clone(), instance_transform(instance));
        }
    }

    /// Whether an item has more than one level of detail to show.
    fn has_leveled_items(&self) -> bool {
        self.item_looks
            .iter()
            .any(|look| matches!(look, ItemLook::MultiMesh(look) if look.level_count() > 1))
    }

    /// The center of a block, counted in voxels like the viewers.
    fn block_center(&self, key: (i32, i32, i32, u8)) -> Vector3f {
        let block_size = self.parent_block_size().max(1) as f32;
        let half = block_size * 0.5;
        Vector3f::new(
            key.0 as f32 * block_size + half,
            key.1 as f32 * block_size + half,
            key.2 as f32 * block_size + half,
        )
    }

    /// Pick the mesh of each block by its distance to the nearest viewer, a
    /// few blocks at a time so one update stays within the budget.
    fn update_mesh_lods(&mut self) {
        let (viewers, max_distance) = self.parent_viewers();
        // Nothing to pick without a viewer or an item with levels of detail.
        if viewers.is_empty()
            || !max_distance.is_finite()
            || max_distance <= 0.0
            || !self.has_leveled_items()
        {
            return;
        }
        let started = std::time::Instant::now();
        let budget = self.mesh_lod_update_budget.max(0);
        let mut keys: Vec<(i32, i32, i32, u8)> = self.streamed_nodes.keys().copied().collect();
        keys.sort_unstable();
        if keys.is_empty() {
            return;
        }
        let start = self.lod_update_cursor.min(keys.len() - 1);
        let mut index = start;
        loop {
            let key = keys[index];
            let center = self.block_center(key);
            let Some(nodes) = self.streamed_nodes.get_mut(&key) else {
                break;
            };
            for node in nodes.iter_mut() {
                let StreamedInstanceNode::MultiMesh {
                    item_index,
                    level,
                    instance,
                } = node
                else {
                    continue;
                };
                let ItemLook::MultiMesh(look) = &self.item_looks[*item_index] else {
                    continue;
                };
                if look.level_count() <= 1 {
                    continue;
                }
                let wanted = level_towards(center, look, &viewers, max_distance, *level);
                if wanted == *level {
                    continue;
                }
                *level = wanted;
                show_level(look, wanted, instance);
            }
            index = (index + 1) % keys.len();
            if index == start || started.elapsed().as_micros() > budget as u128 {
                break;
            }
        }
        self.lod_update_cursor = index;
    }

    /// Take `nodes` out of the tree and free them. Removing them first keeps
    /// two generations of the same block from being siblings for a frame.
    /// Take `nodes` out of the tree and free them. With `fading` and a
    /// MultiMesh that shows, the node stays until it faded out instead. A
    /// collider is untied from the instancer first, so its going does not
    /// take its instance along.
    fn free_streamed_nodes(&mut self, nodes: Vec<StreamedInstanceNode>, fading: bool) {
        for node in nodes {
            let mut old = match node {
                StreamedInstanceNode::MultiMesh { instance, .. } => {
                    if fading && self.fading_enabled_value && instance.is_visible_in_tree() {
                        self.fade_out(instance);
                        continue;
                    }
                    instance.upcast()
                }
                StreamedInstanceNode::Scene { root, .. } => root,
                // One freed by the user is gone already: nothing is left to
                // untie, and the instance went with it.
                StreamedInstanceNode::Body { body, .. } if !body.is_instance_valid() => continue,
                StreamedInstanceNode::Body { mut body, .. } => {
                    body.bind_mut().detach();
                    body.upcast()
                }
            };
            self.base_mut().remove_child(&old);
            old.queue_free();
        }
    }

    fn upload_block_instances(
        &mut self,
        position: Vector3i,
        lod_index: u8,
        by_item: &[Vec<BlockInstanceData>],
        loading: bool,
    ) -> Vec<StreamedInstanceNode> {
        let key = (position.x, position.y, position.z, lod_index);
        let mut nodes = Vec::new();
        // Where the viewers stand, for the items with levels of detail. Read
        // once, and only when there are any.
        let mut viewers: Option<(Vec<Vector3f>, f32)> = None;
        for (item_index, instances) in by_item.iter().enumerate() {
            if instances.is_empty() {
                continue;
            }
            if let Some(ItemLook::Scene(scene)) = self.item_looks.get(item_index) {
                let Some(scene) = scene.clone() else {
                    // A scene item without a scene has nothing to
                    // instantiate; skip it like upstream skips empty items.
                    continue;
                };
                let prefix = format!(
                    "scene_lod{lod_index}_{}_{}_{}_{item_index}",
                    position.x, position.y, position.z
                );
                for root in instantiate_scene_nodes(&scene, &prefix, instances) {
                    self.base_mut().add_child(&root);
                    nodes.push(StreamedInstanceNode::Scene { item_index, root });
                }
                continue;
            }
            // A block far from the viewer starts at the mesh it should show,
            // not at the finest one for the frames an update may take.
            let level = match self.item_looks.get(item_index) {
                Some(ItemLook::MultiMesh(look)) if look.level_count() > 1 => {
                    if viewers.is_none() {
                        viewers = Some(self.parent_viewers());
                    }
                    if let Some((viewers, max_distance)) = &viewers {
                        level_towards(
                            self.block_center((position.x, position.y, position.z, lod_index)),
                            look,
                            viewers,
                            *max_distance,
                            0,
                        )
                    } else {
                        0
                    }
                }
                _ => 0,
            };
            let mesh = self.mesh_at(item_index, level);
            let name = format!(
                "inst_lod{lod_index}_{}_{}_{}_{item_index}",
                position.x, position.y, position.z
            );
            let mut node = self.multimesh_node(mesh, instances, &name);
            self.apply_look(item_index, &mut node);
            if let Some(ItemLook::MultiMesh(look)) = self.item_looks.get(item_index) {
                show_level(look, level, &mut node);
                // The colliders an item has at every distance, or that it
                // keeps on near a viewer: a block scattered again keeps them.
                let colliders = match look.collision.range() {
                    ColliderRange::Always => true,
                    ColliderRange::Within(_) => self.colliders_on.contains(&(key, item_index)),
                    ColliderRange::Never => false,
                };
                if colliders {
                    for (ordinal, instance) in instances.iter().enumerate() {
                        if let Some(body) =
                            self.make_body(item_index, instance, position, lod_index, ordinal)
                        {
                            self.base_mut().add_child(&body);
                            nodes.push(StreamedInstanceNode::Body { item_index, body });
                        }
                    }
                }
                // A block that loads fades in. One that was scattered again
                // is as visible as it was.
                if loading && self.fading_enabled_value {
                    self.fade_in(node.clone());
                }
            }
            self.base_mut().add_child(&node);
            nodes.push(StreamedInstanceNode::MultiMesh {
                item_index,
                level,
                instance: node,
            });
        }
        nodes
    }

    /// A collider node for `instance` of the item `item_index`, where the
    /// instance stands: a rigid body held still, with a `CollisionShape3D`
    /// per shape of the item on the layers and in the groups it says. `None`
    /// when the item has no shape.
    fn make_body(
        &self,
        item_index: usize,
        instance: &BlockInstanceData,
        position: Vector3i,
        lod_index: u8,
        ordinal: usize,
    ) -> Option<Gd<VoxelInstancerRigidBodyGD>> {
        let ItemLook::MultiMesh(look) = self.item_looks.get(item_index)? else {
            return None;
        };
        if look.collision.shapes.is_empty() {
            return None;
        }
        let mut body = VoxelInstancerRigidBodyGD::new_alloc();
        body.set_collision_layer(look.collision.layer);
        body.set_collision_mask(look.collision.mask);
        for (shape, local) in look.collision.shapes.iter() {
            let mut node = CollisionShape3D::new_alloc();
            node.set_shape(shape);
            node.set_transform(*local);
            body.add_child(&node);
        }
        for group in look.collision.groups.iter() {
            body.add_to_group(group);
        }
        body.set_transform(instance_transform(instance));
        body.set_name(&format!(
            "body_lod{lod_index}_{}_{}_{}_{item_index}_{ordinal}",
            position.x, position.y, position.z
        ));
        body.bind_mut().attach(Attachment {
            instancer: self.to_gd(),
            block: position,
            lod: lod_index,
            item_index,
            position: instance.position,
            item_id: i64::from(self.item_ids.get(item_index).copied().unwrap_or(-1)),
        });
        Some(body)
    }

    /// Give the instances of an item in a block their colliders.
    fn give_block_colliders(&mut self, key: BlockKey, item_index: usize) {
        let position = Vector3i::new(key.0, key.1, key.2);
        let instances: Vec<BlockInstanceData> = self
            .instance_blocks
            .get(position, key.3)
            .map(|block| {
                block
                    .instances
                    .iter()
                    .filter(|instance| instance.item_index as usize == item_index)
                    .copied()
                    .collect()
            })
            .unwrap_or_default();
        for (ordinal, instance) in instances.iter().enumerate() {
            if let Some(body) = self.make_body(item_index, instance, position, key.3, ordinal) {
                self.base_mut().add_child(&body);
                if let Some(nodes) = self.streamed_nodes.get_mut(&key) {
                    nodes.push(StreamedInstanceNode::Body { item_index, body });
                }
            }
        }
    }

    /// Take the colliders of an item in a block away.
    fn take_block_colliders(&mut self, key: BlockKey, item_index: usize) {
        let Some(nodes) = self.streamed_nodes.get_mut(&key) else {
            return;
        };
        let bodies: Vec<StreamedInstanceNode> = nodes
            .extract_if(.., |node| {
                matches!(node, StreamedInstanceNode::Body { item_index: of, .. } if *of == item_index)
            })
            .collect();
        self.free_streamed_nodes(bodies, false);
    }

    /// Give the blocks near a viewer the colliders their items limit to a
    /// distance, and take them from the others, a few blocks at a time so
    /// one update stays within its budget. The distance is from the box of a
    /// block, and a block keeps its colliders a little further than it got
    /// them.
    fn update_collision_distances(&mut self) {
        let limited: Vec<(usize, f32)> = self
            .item_looks
            .iter()
            .enumerate()
            .filter_map(|(item_index, look)| match look {
                ItemLook::MultiMesh(look) => match look.collision.range() {
                    ColliderRange::Within(distance) => Some((item_index, distance)),
                    _ => None,
                },
                ItemLook::Scene(_) => None,
            })
            .collect();
        if limited.is_empty() {
            self.collision_cursor = 0;
            return;
        }
        let unit = self.parent_block_size().max(1) as f32;
        let (viewers, _) = self.parent_viewers();
        let budget = self.collision_update_budget.max(0);
        let started = std::time::Instant::now();
        let mut keys: Vec<BlockKey> = self
            .instance_blocks
            .keys()
            .map(|(position, lod)| (position.x, position.y, position.z, lod))
            .collect();
        keys.sort_unstable();
        if keys.is_empty() {
            self.collision_cursor = 0;
            return;
        }
        let start = self.collision_cursor.min(keys.len() - 1);
        let mut index = start;
        loop {
            let key = keys[index];
            let size = unit * (1u32 << key.3) as f32;
            let origin = Vector3f::new(
                key.0 as f32 * size,
                key.1 as f32 * size,
                key.2 as f32 * size,
            );
            let distance_squared = viewers
                .iter()
                .map(|viewer| distance_squared_to_block(origin, size, *viewer))
                .fold(f32::INFINITY, f32::min);
            for (item_index, distance) in &limited {
                let active = self.colliders_on.contains(&(key, *item_index));
                let wanted = colliders_wanted(distance_squared, *distance, active);
                if wanted == active {
                    continue;
                }
                if wanted {
                    self.give_block_colliders(key, *item_index);
                    self.colliders_on.insert((key, *item_index));
                } else {
                    self.take_block_colliders(key, *item_index);
                    self.colliders_on.remove(&(key, *item_index));
                }
            }
            index = (index + 1) % keys.len();
            if index == start || started.elapsed().as_micros() > budget as u128 {
                break;
            }
        }
        self.collision_cursor = index;
    }

    /// The body of an instance left the tree: the instance goes with it, and
    /// what its item asks of a removed instance happens to it. The instance
    /// does not come back while the block stays loaded.
    fn release_instance(
        &mut self,
        block: Vector3i,
        lod: u8,
        item_index: usize,
        position: Vector3f,
    ) {
        let key = (block.x, block.y, block.z, lod);
        let Some(mut instances) = self.instance_blocks.remove(block, lod) else {
            return;
        };
        let Some(index) = instances.instances.iter().position(|instance| {
            instance.item_index as usize == item_index && instance.position == position
        }) else {
            // The instance is gone already, or moved: nothing to release.
            self.instance_blocks.upsert(instances);
            return;
        };
        let removed = instances.instances.remove(index);
        self.removed_instances
            .entry(key)
            .or_default()
            .insert(instance_key(&removed));
        self.instance_blocks.upsert(instances);
        if let Some(nodes) = self.streamed_nodes.remove(&key) {
            self.free_streamed_nodes(nodes, false);
        }
        self.announce_removals(item_index, std::slice::from_ref(&removed));
        let Some(held) = self.instance_blocks.get(block, lod) else {
            return;
        };
        let by_item = bucket_instances_by_item(&held.instances, self.items.len());
        let nodes = self.upload_block_instances(block, lod, &by_item, false);
        self.streamed_nodes.insert(key, nodes);
        self.debug_draw_stale = true;
    }

    /// A block loaded: its MultiMesh fades in, over the duration.
    fn fade_in(&mut self, mut node: Gd<MultiMeshInstance3D>) {
        crate::instancer_body::set_lod_fade(&mut node, 0.0, true);
        self.fading.push(FadingNode {
            node,
            progress: 0.0,
            appearing: true,
        });
    }

    /// A block unloaded: its MultiMesh fades out where it stands, and leaves
    /// the tree when it has. One still fading in fades out from how far it
    /// had come, so what is on screen does not jump.
    fn fade_out(&mut self, mut node: Gd<MultiMeshInstance3D>) {
        let progress = self
            .fading
            .iter()
            .position(|fading| fading.appearing && fading.node == node)
            .map(|index| 1.0 - self.fading.remove(index).progress)
            .unwrap_or(0.0);
        crate::instancer_body::set_lod_fade(&mut node, progress, false);
        self.fading.push(FadingNode {
            node,
            progress,
            appearing: false,
        });
    }

    /// Bring the fading MultiMeshes one frame further. One fading in is done
    /// when it shows in full; one fading out leaves the tree then.
    fn advance_fading(&mut self, delta: f64) {
        if self.fading.is_empty() {
            return;
        }
        let step = (delta / f64::from(self.fading_duration_value.max(0.0001))) as f32;
        let mut done = Vec::new();
        for (index, fading) in self.fading.iter_mut().enumerate() {
            fading.progress = (fading.progress + step).min(1.0);
            crate::instancer_body::set_lod_fade(
                &mut fading.node,
                fading.progress,
                fading.appearing,
            );
            if fading.progress >= 1.0 {
                done.push(index);
            }
        }
        for index in done.into_iter().rev() {
            let mut fading = self.fading.remove(index);
            if !fading.appearing {
                self.base_mut().remove_child(&fading.node);
                fading.node.queue_free();
            }
        }
    }
}

/// A MultiMesh fading in or out. `u_lod_fade` on it goes from 0 to 1 over
/// the fade; the node appears with its block or vanishes with it.
struct FadingNode {
    node: Gd<MultiMeshInstance3D>,
    progress: f32,
    appearing: bool,
}

/// The level of detail a block at `center` shows, coming from `level`: the
/// coarser mesh only takes over a little further than its distance, so a
/// viewer standing where two levels meet does not see them flip.
fn level_towards(
    center: Vector3f,
    look: &MultiMeshLook,
    viewers: &[Vector3f],
    max_distance: f32,
    level: usize,
) -> usize {
    let mut distance_squared = f32::INFINITY;
    for viewer in viewers {
        distance_squared = distance_squared.min(v3::length_squared(center - *viewer));
    }
    let level_count = look.level_count();
    let mut wanted = level.min(level_count - 1);
    while wanted + 1 < level_count
        && distance_squared > (look.ratios[wanted] * max_distance * 1.05).powi(2)
    {
        wanted += 1;
    }
    while wanted > 0 && distance_squared < (look.ratios[wanted - 1] * max_distance).powi(2) {
        wanted -= 1;
    }
    wanted
}

/// Show level `level` of an item's meshes on the MultiMesh of a block. Past
/// the last mesh is where an item that hides beyond it shows nothing.
fn show_level(look: &MultiMeshLook, level: usize, instance: &mut Gd<MultiMeshInstance3D>) {
    if level >= look.meshes.len() {
        instance.set_visible(false);
        return;
    }
    instance.set_visible(true);
    if let Some(mesh) = &look.meshes[level] {
        if let Some(mut multimesh) = instance.get_multimesh() {
            multimesh.set_mesh(mesh);
        }
    }
}

#[cfg(test)]
mod mesh_level_tests {
    use super::*;

    /// An item with `levels` meshes and the default distance ratios.
    fn look(levels: usize) -> MultiMeshLook {
        MultiMeshLook {
            meshes: vec![None; levels],
            ..MultiMeshLook::placeholder()
        }
    }

    #[test]
    fn a_block_shows_the_level_of_its_distance() {
        // Ratios 0.2, 0.35 and 0.6 of a view distance of 100 voxels.
        let look = look(4);
        let viewer = [Vector3f::new(0.0, 0.0, 0.0)];
        for (distance, level) in [(10.0, 0), (30.0, 1), (50.0, 2), (90.0, 3)] {
            assert_eq!(
                level_towards(Vector3f::new(distance, 0.0, 0.0), &look, &viewer, 100.0, 0),
                level,
                "at {distance} voxels"
            );
        }
    }

    #[test]
    fn the_coarser_mesh_gives_way_closer_than_it_takes_over() {
        let look = look(2);
        let viewer = [Vector3f::new(0.0, 0.0, 0.0)];
        let at = |distance: f32, level: usize| {
            level_towards(
                Vector3f::new(distance, 0.0, 0.0),
                &look,
                &viewer,
                100.0,
                level,
            )
        };
        // The coarse mesh takes over a little past 20 voxels, at 21.
        assert_eq!(at(21.0, 0), 0);
        assert_eq!(at(22.0, 0), 1);
        // Once it did, the same distance keeps it, so a viewer standing
        // there does not see the two flip.
        assert_eq!(at(22.0, 1), 1);
        assert_eq!(at(21.0, 1), 1);
        assert_eq!(at(19.0, 1), 0);
    }

    #[test]
    fn the_nearest_viewer_decides_and_a_level_out_of_range_comes_back() {
        let look = look(2);
        let viewers = [Vector3f::new(500.0, 0.0, 0.0), Vector3f::new(5.0, 0.0, 0.0)];
        assert_eq!(
            level_towards(Vector3f::new(0.0, 0.0, 0.0), &look, &viewers, 100.0, 0),
            0
        );
        // The item lost its meshes since the block took that level.
        assert_eq!(
            level_towards(Vector3f::new(0.0, 0.0, 0.0), &look, &viewers, 100.0, 9),
            0
        );
    }
}

fn instance_key(instance: &BlockInstanceData) -> InstanceKey {
    (
        instance.item_index,
        [
            instance.position.x.to_bits(),
            instance.position.y.to_bits(),
            instance.position.z.to_bits(),
        ],
    )
}

/// Split scattered instances into one bucket per item, dropping instances
/// whose item index is out of range.
fn bucket_instances_by_item(
    instances: &[BlockInstanceData],
    library_len: usize,
) -> Vec<Vec<BlockInstanceData>> {
    let mut by_item = vec![Vec::new(); library_len];
    for instance in instances {
        if let Some(slot) = by_item.get_mut(instance.item_index as usize) {
            slot.push(*instance);
        }
    }
    by_item
}

/// Whether `scene` can back a scene-typed item: it instantiates and its root
/// is a `Node3D`. The probe instance is never parented, so it is freed
/// explicitly.
fn scene_root_is_node3d(scene: &Gd<PackedScene>) -> bool {
    let Some(probe) = scene.instantiate() else {
        return false;
    };
    match probe.try_cast::<Node3D>() {
        Ok(root) => {
            root.free();
            true
        }
        Err(orphan) => {
            orphan.free();
            false
        }
    }
}

/// Build the Godot transform of one scattered instance: quaternion rotation,
/// uniform scale, world-space position.
fn instance_transform(instance: &BlockInstanceData) -> Transform3D {
    let [qx, qy, qz, qw] = instance.rotation;
    let quat = Quaternion::new(qx, qy, qz, qw);
    let basis = Basis::from_quaternion(quat).scaled(Vector3::splat(instance.scale));
    Transform3D::new(
        basis,
        Vector3::new(
            instance.position.x,
            instance.position.y,
            instance.position.z,
        ),
    )
}

/// Instantiate `scene` once per instance data entry, naming each root
/// `{prefix}_{i}`. Scenes whose root is not a `Node3D` are reported and
/// skipped, matching upstream's requirement that instance roots are 3D.
fn instantiate_scene_nodes(
    scene: &Gd<PackedScene>,
    prefix: &str,
    instances: &[BlockInstanceData],
) -> Vec<Gd<Node3D>> {
    let mut nodes = Vec::new();
    for (i, instance) in instances.iter().enumerate() {
        let Some(instantiated) = scene.instantiate() else {
            godot_error!("VoxelInstancer: scene failed to instantiate; instance {i} skipped");
            continue;
        };
        // The skipped subtree was never parented, so it must be freed
        // explicitly — dropping a manually-managed `Gd` alone would leak it.
        let mut node = match instantiated.try_cast::<Node3D>() {
            Ok(node) => node,
            Err(orphan) => {
                godot_error!(
                    "VoxelInstancer: scene root of item must be a Node3D; instance {i} skipped"
                );
                orphan.free();
                continue;
            }
        };
        node.set_transform(instance_transform(instance));
        node.set_name(&format!("{prefix}_{i}"));
        nodes.push(node);
    }
    nodes
}

fn unpack_mesh_locations(packed: PackedInt32Array) -> Vec<(i32, i32, i32, u8)> {
    let slice = packed.as_slice();
    let mut out = Vec::new();
    let mut index = 0;
    while index + 3 < slice.len() {
        let lod = u8::try_from(slice[index + 3].max(0)).unwrap_or(0);
        out.push((slice[index], slice[index + 1], slice[index + 2], lod));
        index += 4;
    }
    out
}

// ---------------------------------------------------------------------------
// VoxelRaycastResultGD — RefCounted result container
// ---------------------------------------------------------------------------

/// Result of a voxel raycast. Contains hit position, previous position,
/// and distance along the ray.
///
/// The pinned GDScript-facing properties (`distance`, `normal`, `position`,
/// `previous_position`) mirror upstream `VoxelRaycastResult`: read-only
/// members over values the raycast wrote.
#[derive(GodotClass)]
#[class(base = RefCounted, tool, rename = VoxelRaycastResult)]
pub struct VoxelRaycastResultGD {
    base: Base<RefCounted>,
    hit: Vector3i,
    previous: Vector3i,
    /// The pinned read-only `position` member.
    #[export]
    #[var(get = get_position, no_set)]
    position: PhantomVar<godot::builtin::Vector3i>,
    normal_value: Vector3f,
    /// The pinned read-only `previous_position` member.
    #[export]
    #[var(get = get_previous_position, no_set)]
    previous_position: PhantomVar<godot::builtin::Vector3i>,
    /// The pinned read-only `distance` member.
    #[export]
    #[var(get = get_distance, no_set)]
    distance: f32,
    /// The pinned read-only `normal` member.
    #[export]
    #[var(get = get_normal, no_set)]
    normal: PhantomVar<Vector3>,
}

#[godot_api]
impl IRefCounted for VoxelRaycastResultGD {
    fn init(base: Base<RefCounted>) -> Self {
        Self::from_hit(
            base,
            SdfRayHit {
                position: Vector3i::zero(),
                previous_position: Vector3i::zero(),
                distance: 0.0,
                normal: Vector3f::zero(),
            },
        )
    }
}

impl VoxelBufferGD {
    /// Shared checks of the two-buffer float operations: a valid channel,
    /// a `VoxelBuffer` of the same size and channel depth.
    fn buffer_op(
        &mut self,
        other: Gd<Self>,
        channel: i32,
        operation: impl FnOnce(&mut VoxelBuffer, &VoxelBuffer, usize),
    ) {
        let Ok(channel) = validate_channel(channel) else {
            godot_error!("VoxelBuffer: invalid channel");
            return;
        };
        let bound = other.bind();
        if self.buffer.size() != bound.buffer.size() {
            godot_error!("VoxelBuffer: both buffers must have the same size");
            return;
        }
        if self.buffer.channel_depth(channel) != bound.buffer.channel_depth(channel) {
            godot_error!("VoxelBuffer: both buffers must have the same channel depth");
            return;
        }
        operation(&mut self.buffer, &bound.buffer, channel);
    }

    /// Call `callback(position: Vector3i, metadata)` for each entry, in the
    /// order given.
    fn invoke_metadata_callback(callback: &Callable, entries: Vec<(Vector3i, MetadataValue)>) {
        if !callback.is_valid() {
            godot_error!("VoxelBuffer metadata iteration: callback is null");
            return;
        }
        for (position, value) in entries {
            let metadata = metadata_to_variant(&value);
            let mut args = VarArray::new();
            args.push(
                &godot::builtin::Vector3i::new(position.x, position.y, position.z).to_variant(),
            );
            args.push(&metadata);
            if let Err(error) = callback.callv(&args).try_to::<Variant>() {
                godot_error!(
                    "VoxelBuffer metadata iteration: callback failed at {position:?}: {error}"
                );
                return;
            }
        }
    }

    /// The two image formats the SDF texture bridge supports.
    fn texture_format(output_format: i32) -> Option<ImageFormat> {
        match ImageFormat::try_from_ord(output_format) {
            Some(format @ (ImageFormat::R8 | ImageFormat::L8)) => Some(format),
            _ => {
                godot_error!(
                    "VoxelBuffer.create_3d_texture_from_sdf_zxy: only FORMAT_R8 and FORMAT_L8 are supported"
                );
                None
            }
        }
    }

    /// The SDF channel as one image per Z level in `format`.
    fn sdf_texture_layers(&self, format: ImageFormat) -> Option<Array<Gd<Image>>> {
        let slices = match voxel_core::storage::image_export::sdf_to_unorm8_slices_zxy(&self.buffer)
        {
            Ok(slices) => slices,
            Err(reason) => {
                godot_error!("VoxelBuffer 3D texture: {reason} (the SDF channel must be 16-bit)");
                return None;
            }
        };
        let size = self.buffer.size();
        let mut layers = Array::new();
        for slice in slices {
            let image = Image::create_from_data(
                size.y,
                size.x,
                false,
                format,
                &PackedByteArray::from(slice.as_slice()),
            )?;
            layers.push(&image);
        }
        Some(layers)
    }
}

impl VoxelRaycastResultGD {
    /// Build a result from a core SDF raycast hit.
    pub(crate) fn from_hit(base: Base<RefCounted>, hit: SdfRayHit) -> Self {
        Self {
            base,
            hit: hit.position,
            previous: hit.previous_position,
            distance: hit.distance,
            normal_value: hit.normal,
            normal: PhantomVar::default(),
            position: PhantomVar::default(),
            previous_position: PhantomVar::default(),
        }
    }
}

#[godot_api]
impl VoxelRaycastResultGD {
    /// Whether this result represents a valid hit. The DDA always advances at
    /// least one voxel before a hit, so a hit's position differs from the one
    /// before it; a default-constructed result reports no hit.
    #[func]
    fn did_hit(&self) -> bool {
        self.hit != self.previous
    }

    // -----------------------------------------------------------------
    // Pinned VoxelRaycastResult properties (read-only getters)
    // (upstream 5828cbeb: VoxelRaycastResult.xml).
    // -----------------------------------------------------------------

    /// Distance from the ray origin to the hit (upstream default `0.0`).
    #[func]
    fn get_distance(&self) -> f32 {
        self.distance
    }

    /// Unit vector pointing away from the surface that was hit (upstream
    /// default `Vector3(0, 0, 0)`). Only available when the producing
    /// `VoxelTool` was configured to compute normals.
    #[func]
    fn get_normal(&self) -> Vector3 {
        Vector3::new(
            self.normal_value.x,
            self.normal_value.y,
            self.normal_value.z,
        )
    }

    /// Integer position of the voxel that was hit (upstream default
    /// `Vector3i(0, 0, 0)`).
    #[func]
    fn get_position(&self) -> godot::builtin::Vector3i {
        godot::builtin::Vector3i::new(self.hit.x, self.hit.y, self.hit.z)
    }

    /// Integer position of the previous voxel along the ray before the final
    /// hit (upstream default `Vector3i(0, 0, 0)`).
    #[func]
    fn get_previous_position(&self) -> godot::builtin::Vector3i {
        godot::builtin::Vector3i::new(self.previous.x, self.previous.y, self.previous.z)
    }
}

// ---------------------------------------------------------------------------
// VoxelNodeGD — base Node3D for voxel volumes (VoxelNode equivalent)
// ---------------------------------------------------------------------------

/// Base Node3D for voxel volume nodes. Holds shared properties.
/// In C++ this is the base class for VoxelTerrain/VoxelLodTerrain.
/// In Rust, VoxelTerrain inherits Node3D directly, but this class
/// exists for API parity and future VoxelLodTerrain.
///
/// The pinned GDScript-facing properties (`cast_shadow`, `format`,
/// `generator`, `gi_mode`, `mesher`, `render_layers_mask`, `stream`) and the
/// `convert_to_nodes` method mirror upstream `VoxelNode` (5828cbeb). They are
/// stored faithfully so GDScript reads round-trip.
#[derive(GodotClass)]
#[class(base = Node3D, tool, rename = VoxelNode)]
pub struct VoxelNodeGD {
    base: Base<Node3D>,
    /// The pinned GDScript-facing `stream` property.
    #[export]
    #[var(get = get_stream, set = set_stream)]
    stream: PhantomVar<Option<Gd<Resource>>>,
    /// The pinned GDScript-facing `generator` property.
    #[export]
    #[var(get = get_generator, set = set_generator)]
    generator: PhantomVar<Option<Gd<Resource>>>,
    /// Pinned `cast_shadow` (backing field; enum `ShadowCastingSetting`).
    /// Upstream default 1 (SHADOW_CASTING_SETTING_ONE_PASS).
    cast_shadow_value: i32,
    /// Pinned `gi_mode` (backing field; enum `GIMode`). Upstream default 0
    /// (GI_MODE_DISABLED).
    gi_mode_value: i32,
    /// Pinned `render_layers_mask` (backing field). Upstream default 1.
    render_layers_mask_value: i32,
    /// Pinned `format` resource (backing field; `None` until assigned).
    format_resource: Option<Gd<crate::resources::VoxelFormatGD>>,
    /// Pinned `generator` resource (backing field; `None` until assigned).
    generator_resource: Option<Gd<Resource>>,
    /// Pinned `mesher` resource (backing field; `None` until assigned).
    mesher_resource: Option<Gd<Resource>>,
    /// Pinned `stream` resource (backing field; `None` until assigned).
    stream_resource: Option<Gd<Resource>>,
    /// The pinned GDScript-facing `mesher` property.
    #[export]
    #[var(get = get_mesher, set = set_mesher)]
    mesher: PhantomVar<Option<Gd<Resource>>>,
    /// The pinned GDScript-facing `format` property.
    #[export]
    #[var(hint = RESOURCE_TYPE, hint_string = "VoxelFormat", get = get_format, set = set_format)]
    format: PhantomVar<Option<Gd<crate::resources::VoxelFormatGD>>>,
    /// The pinned GDScript-facing `gi_mode` property.
    #[export]
    #[var(hint = ENUM, hint_string = "Disabled,Static (VoxelGI/SDFGI/LightmapGI),Dynamic (VoxelGI only)", get = get_gi_mode, set = set_gi_mode)]
    gi_mode: PhantomVar<i32>,
    /// The pinned GDScript-facing `cast_shadow` property.
    #[export]
    #[var(hint = ENUM, hint_string = "Off,On,Double-Sided,Shadows Only", get = get_shadow_casting, set = set_shadow_casting)]
    cast_shadow: PhantomVar<i32>,
    /// The pinned GDScript-facing `render_layers_mask` property.
    #[export]
    #[var(hint = LAYERS_3D_RENDER, get = get_render_layers_mask, set = set_render_layers_mask)]
    render_layers_mask: PhantomVar<i32>,
    /// Whether the terrain streams blocks around viewers.
    #[export]
    auto_load: bool,
    /// Maximum view distance in voxels.
    #[export]
    max_view_distance: i64,
}

#[godot_api]
impl INode3D for VoxelNodeGD {
    fn init(base: Base<Node3D>) -> Self {
        Self {
            base,
            auto_load: true,
            max_view_distance: 192,
            cast_shadow_value: 1,
            gi_mode_value: 0,
            render_layers_mask_value: 1,
            format_resource: None,
            generator_resource: None,
            mesher_resource: None,
            stream_resource: None,
            cast_shadow: PhantomVar::default(),
            format: PhantomVar::default(),
            generator: PhantomVar::default(),
            gi_mode: PhantomVar::default(),
            mesher: PhantomVar::default(),
            render_layers_mask: PhantomVar::default(),
            stream: PhantomVar::default(),
        }
    }
}

#[godot_api]
impl VoxelNodeGD {
    /// NodeConversionFlags: include instancer output as MultiMeshInstance
    /// chunks (canonical `NODE_CONVERSION_INCLUDE_INSTANCER`).
    #[constant]
    const NODE_CONVERSION_INCLUDE_INSTANCER: i64 = 1;
    /// NodeConversionFlags: include chunks internally hidden by the LOD system
    /// (canonical `NODE_CONVERSION_INCLUDE_INVISIBLE_BLOCKS`).
    #[constant]
    const NODE_CONVERSION_INCLUDE_INVISIBLE_BLOCKS: i64 = 2;
    /// NodeConversionFlags: apply material overrides present on the terrain to
    /// result chunks (canonical `NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES`).
    #[constant]
    const NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES: i64 = 4;

    /// Whether this node is currently streaming blocks.
    #[func]
    fn is_streaming(&self) -> bool {
        self.auto_load
    }

    /// The effective view distance in blocks (max_view_distance / 16, min 1).
    #[func]
    fn get_view_distance_blocks(&self) -> i64 {
        (self.max_view_distance / 16).max(1)
    }

    // -----------------------------------------------------------------
    // Pinned VoxelNode method
    // (upstream 5828cbeb: VoxelNode.xml).
    // -----------------------------------------------------------------

    /// Generates a tree of vanilla Godot nodes representing the terrain at the
    /// time of calling (canonical `convert_to_nodes`). The returned root is
    /// not added to the scene tree. `flags` is a bitmask of
    /// `NODE_CONVERSION_*` constants. Faithful stub: the Rust binding does not
    /// yet build the snapshot tree, so `None` is returned.
    #[func]
    fn convert_to_nodes(&self, _flags: i32) -> Option<Gd<godot::classes::Node3D>> {
        // As upstream: the base node holds no meshes to convert. The terrains
        // have the method of their own.
        godot_error!(
            "VoxelNode.convert_to_nodes: not implemented here, use VoxelTerrain.convert_to_nodes or VoxelLodTerrain.convert_to_nodes"
        );
        None
    }

    /// The abstract node holds no voxels, so it has no tool: `null`. Use
    /// `VoxelTerrain.get_voxel_tool` or `VoxelLodTerrain.get_voxel_tool`.
    #[func]
    fn get_voxel_tool(&self) -> Option<Gd<crate::voxel_tool::VoxelToolGD>> {
        None
    }

    /// The abstract node holds no voxels, so nothing needs saving and the
    /// tracker is complete. Use `VoxelTerrain.save_modified_blocks` or
    /// `VoxelLodTerrain.save_modified_blocks`.
    #[func]
    fn save_modified_blocks(&mut self) -> Gd<crate::resources::VoxelSaveCompletionTrackerGD> {
        Gd::from_init_fn(crate::resources::VoxelSaveCompletionTrackerGD::init)
    }

    // -----------------------------------------------------------------
    // Pinned VoxelNode properties
    // (upstream 5828cbeb: VoxelNode.xml).
    // -----------------------------------------------------------------

    /// Shadow casting mode used by terrain meshes (enum
    /// `GeometryInstance3D.ShadowCastingSetting`; upstream default 1).
    #[func]
    fn get_shadow_casting(&self) -> i32 {
        self.cast_shadow_value
    }

    #[func]
    fn set_shadow_casting(&mut self, mode: i32) {
        self.cast_shadow_value = mode;
    }

    /// Overrides the default format of voxels (`None` = engine default).
    #[func]
    fn get_format(&self) -> Option<Gd<crate::resources::VoxelFormatGD>> {
        self.format_resource.clone()
    }

    #[func]
    fn set_format(&mut self, format: Option<Gd<crate::resources::VoxelFormatGD>>) {
        self.format_resource = format;
    }

    /// Procedural generator used to load voxel blocks when not present in the
    /// stream (`None` until assigned).
    #[func]
    fn get_generator(&self) -> Option<Gd<Resource>> {
        self.generator_resource.clone()
    }

    #[func]
    fn set_generator(&mut self, generator: Option<Gd<Resource>>) {
        self.generator_resource = generator;
    }

    /// Global Illumination mode used by terrain meshes (enum
    /// `GeometryInstance3D.GIMode`; upstream default 0).
    #[func]
    fn get_gi_mode(&self) -> i32 {
        self.gi_mode_value
    }

    #[func]
    fn set_gi_mode(&mut self, mode: i32) {
        self.gi_mode_value = mode;
    }

    /// Defines how voxels are transformed into visible meshes (`None` until
    /// assigned).
    #[func]
    fn get_mesher(&self) -> Option<Gd<Resource>> {
        self.mesher_resource.clone()
    }

    #[func]
    fn set_mesher(&mut self, mesher: Option<Gd<Resource>>) {
        self.mesher_resource = mesher;
    }

    /// Render layers mask used by terrain meshes (upstream default 1).
    #[func]
    fn get_render_layers_mask(&self) -> i32 {
        self.render_layers_mask_value
    }

    #[func]
    fn set_render_layers_mask(&mut self, mask: i32) {
        self.render_layers_mask_value = mask;
    }

    /// Primary source of persistent voxel data (`None` until assigned).
    #[func]
    fn get_stream(&self) -> Option<Gd<Resource>> {
        self.stream_resource.clone()
    }

    #[func]
    fn set_stream(&mut self, stream: Option<Gd<Resource>>) {
        self.stream_resource = stream;
    }
}

// ---------------------------------------------------------------------------
// VoxelGeneratorGraphGD — Resource wrapper for GraphGenerator
// ---------------------------------------------------------------------------

/// A Godot `Resource` wrapping a graph-based terrain generator.
///
/// The graph is the `VoxelGraphFunction` that `get_main_function` hands out;
/// everything the generator does lowers it to what the runtime evaluates. The
/// methods of the port's first graph model (`add_node`, `get_graph_json`, …)
/// build and read that same graph.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelGeneratorGraph)]
pub struct VoxelGeneratorGraphGD {
    base: Base<Resource>,
    /// The graph, as the script edits it.
    main_function: Gd<crate::graph_function::VoxelGraphFunctionGD>,
    /// Upstream's `graph_data`: the graph of the main function, saved with
    /// the scene and never shown.
    #[export]
    #[var(usage_flags = [STORAGE], get = _get_graph_data, set = _set_graph_data)]
    graph_data: PhantomVar<VarDictionary>,
    // -----------------------------------------------------------------
    // Pinned VoxelGeneratorGraph members (upstream VoxelGeneratorGraph.xml).
    // Backing fields + validated setters; `use_xz_caching` is wired into the
    // core generator, the rest are stored faithfully (see setter comments).
    // -----------------------------------------------------------------
    /// Pinned `debug_block_clipping` (stored; upstream inverts clipped blocks
    /// for visualization — the Rust core does not implement block clipping
    /// inversion yet, so this currently steers nothing).
    debug_block_clipping_value: bool,
    /// Pinned `sdf_clip_threshold` (stored; core culling is interval-based and
    /// always-on, so the threshold does not gate anything yet).
    sdf_clip_threshold_value: f32,
    /// Pinned `subdivision_size` (stored; the core does not run range analysis
    /// on block subdivisions yet).
    subdivision_size_value: i64,
    /// Pinned `texture_mode` (stored; texture outputs are not produced by the
    /// Rust graph runtime yet).
    texture_mode_value: i64,
    /// Pinned `use_optimized_execution_map` (stored; the Rust runtime has no
    /// per-area node-skipping execution map yet).
    use_optimized_execution_map_value: bool,
    /// Pinned `use_subdivision` (stored; gates `subdivision_size`, which the
    /// core does not consume yet).
    use_subdivision_value: bool,
    /// Pinned `use_xz_caching` — wired to the core generator's XZ-prefix
    /// cache (see `create_core_generator`).
    use_xz_caching_value: bool,
    /// Pinned `texture_mode` GDScript property (enum `TextureMode`).
    #[export]
    #[var(hint = ENUM, hint_string = "Mixel4,Single", get = get_texture_mode, set = set_texture_mode)]
    texture_mode: PhantomVar<i64>,
    /// Pinned `sdf_clip_threshold` GDScript property.
    #[export_group(name = "Performance Tuning")]
    #[export]
    #[var(get = get_sdf_clip_threshold, set = set_sdf_clip_threshold)]
    sdf_clip_threshold: PhantomVar<f32>,
    /// Pinned `use_optimized_execution_map` GDScript property.
    #[export]
    #[var(get = is_using_optimized_execution_map, set = set_use_optimized_execution_map)]
    use_optimized_execution_map: PhantomVar<bool>,
    /// Pinned `use_subdivision` GDScript property.
    #[export]
    #[var(get = is_using_subdivision, set = set_use_subdivision)]
    use_subdivision: PhantomVar<bool>,
    /// Pinned `subdivision_size` GDScript property.
    #[export]
    #[var(get = get_subdivision_size, set = set_subdivision_size)]
    subdivision_size: PhantomVar<i64>,
    /// Pinned `use_xz_caching` GDScript property.
    #[export]
    #[var(get = is_using_xz_caching, set = set_use_xz_caching)]
    use_xz_caching: PhantomVar<bool>,
    /// Pinned `debug_block_clipping` GDScript property.
    #[export]
    #[var(get = is_debug_clipped_blocks, set = set_debug_clipped_blocks)]
    debug_block_clipping: PhantomVar<bool>,
}

#[godot_api]
impl IResource for VoxelGeneratorGraphGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            main_function: crate::graph_function::VoxelGraphFunctionGD::new_gd(),
            graph_data: PhantomVar::default(),
            // Pinned upstream defaults (VoxelGeneratorGraph.xml).
            debug_block_clipping_value: false,
            sdf_clip_threshold_value: 1.5,
            subdivision_size_value: 16,
            texture_mode_value: 0,
            use_optimized_execution_map_value: true,
            use_subdivision_value: true,
            use_xz_caching_value: true,
            debug_block_clipping: PhantomVar::default(),
            sdf_clip_threshold: PhantomVar::default(),
            subdivision_size: PhantomVar::default(),
            texture_mode: PhantomVar::default(),
            use_optimized_execution_map: PhantomVar::default(),
            use_subdivision: PhantomVar::default(),
            use_xz_caching: PhantomVar::default(),
        }
    }
}

#[godot_api]
impl VoxelGeneratorGraphGD {
    // Pinned `TextureMode` enum constants (upstream VoxelGeneratorGraph.xml).
    #[constant]
    const TEXTURE_MODE_MIXEL4: i64 = 0;
    #[constant]
    const TEXTURE_MODE_SINGLE: i64 = 1;

    /// A node of the graph was renamed: its id. Emitted when
    /// `get_main_function().set_node_name` renames one, which is also when
    /// the function emits its own.
    #[signal]
    fn node_name_changed(node_id: i64);

    /// Canonical `get_main_function`: the graph this generator generates.
    /// Its nodes, wires and parameters are the generator's.
    #[func]
    fn get_main_function(&self) -> Gd<crate::graph_function::VoxelGraphFunctionGD> {
        let function = self.main_function.clone();
        function.bind().set_owner(&self.to_gd());
        function
    }

    /// Canonical `clear`: erase all nodes and connections from the graph
    /// (alias of [`Self::clear_graph`]).
    #[func]
    fn clear(&mut self) {
        self.clear_graph();
    }

    /// Canonical `compile`: compile the graph and return a report dictionary.
    ///
    /// Layout: `{"success": bool, "node_id": int, "message": String}`.
    /// `node_id` is `-1` on success or when the error is not about a
    /// particular node; otherwise it is the id of the offending node.
    #[func]
    fn compile(&self) -> VarDictionary {
        let mut result = VarDictionary::new();
        let failure = match self.lowered_graph(false) {
            Err(error) => Some((error.node_id.map_or(-1, i64::from), error.message)),
            Ok(graph) => CompiledGraph::compile(&graph)
                .err()
                .map(|error| graph_compile_error_report(&error)),
        };
        match failure {
            None => {
                result.set("success", true);
                result.set("node_id", -1_i64);
                result.set("message", &GString::new());
            }
            Some((node_id, message)) => {
                result.set("success", false);
                result.set("node_id", node_id);
                result.set("message", &message.to_godot());
            }
        }
        result
    }

    /// Generates a block of voxels within the specified world area (pinned
    /// `generate_block`, upstream `VoxelGenerator.xml`). Same pattern as the
    /// other concrete generators: build the core generator, run it into the
    /// buffer, truncate the float origin via the shared helper.
    #[func]
    fn generate_block(
        &self,
        mut out_buffer: Gd<crate::voxel_buffer::VoxelBufferGD>,
        origin_in_voxels: Vector3,
        lod: i32,
    ) {
        let generator = self.create_core_generator();
        crate::generators::generate_core_block_into_gd(
            generator.as_ref(),
            &mut out_buffer,
            origin_in_voxels,
            lod,
        );
    }

    /// Canonical `debug_analyze_range`: estimate the SDF output range over the
    /// axis-aligned box with corners `min_pos`/`max_pos`. Returns
    /// `Vector2(min, max)`; `Vector2(NAN, NAN)` (with an error log) on invalid
    /// input or a graph that does not compile.
    ///
    /// Note: this is interval analysis over the compiled graph — upstream's
    /// variant inspects its optimized execution map instead. For a debug
    /// method the interval estimate is the honest equivalent.
    #[func]
    fn debug_analyze_range(&self, min_pos: Vector3, max_pos: Vector3) -> Vector2 {
        let Some(graph) = self.runtime_graph("debug_analyze_range") else {
            return Vector2::new(f32::NAN, f32::NAN);
        };
        match graph_debug_analyze_range(
            &graph,
            [min_pos.x, min_pos.y, min_pos.z],
            [max_pos.x, max_pos.y, max_pos.z],
        ) {
            Ok((min, max)) => Vector2::new(min, max),
            Err(message) => {
                godot_error!("VoxelGeneratorGraph.debug_analyze_range: {message}");
                Vector2::new(f32::NAN, f32::NAN)
            }
        }
    }

    /// Canonical `raycast_sdf_approx`: march the ray from `ray_origin` to
    /// `ray_end` in steps of `stride`, sampling the compiled SDF. Returns the
    /// distance from the origin at the first sample where the SDF is negative,
    /// or `-1.0` when the ray never enters matter (or the input is invalid /
    /// the graph does not compile). The result is accurate up to `stride`.
    #[func]
    fn raycast_sdf_approx(&self, ray_origin: Vector3, ray_end: Vector3, stride: f32) -> f32 {
        let Some(graph) = self.runtime_graph("raycast_sdf_approx") else {
            return -1.0;
        };
        match graph_raycast_sdf_approx(
            &graph,
            [ray_origin.x, ray_origin.y, ray_origin.z],
            [ray_end.x, ray_end.y, ray_end.z],
            stride,
        ) {
            Ok(Some(distance)) => distance,
            Ok(None) => -1.0,
            Err(message) => {
                godot_error!("VoxelGeneratorGraph.raycast_sdf_approx: {message}");
                -1.0
            }
        }
    }

    /// Canonical `debug_load_waves_preset`: replace the graph with the
    /// built-in sin-waves terrain preset
    /// (`sin(0.1 * x) + cos(0.1 * z)` → SDF).
    #[func]
    fn debug_load_waves_preset(&mut self) {
        match GraphFunction::from_legacy_graph(&waves_preset_graph()) {
            Ok(function) => self.replace_main_function(function),
            Err(message) => godot_error!("VoxelGeneratorGraph.debug_load_waves_preset: {message}"),
        }
    }

    /// Canonical `debug_measure_microseconds_per_voxel`: indicative timing of
    /// the compiled graph. With `use_singular_queries = false` it times whole
    /// Y-slice generation; with `true` it times the same volume as one query
    /// per voxel. Returns microseconds per voxel, or `-1.0` if the graph has
    /// no SDF output or does not compile.
    #[func]
    fn debug_measure_microseconds_per_voxel(&self, use_singular_queries: bool) -> f32 {
        let Some(graph) = self.runtime_graph("debug_measure_microseconds_per_voxel") else {
            return -1.0;
        };
        graph_measure_microseconds_per_voxel(&graph, use_singular_queries)
    }

    /// Canonical `generate_image_from_sdf`: sample the compiled SDF on the
    /// plane spanned by the transform's X/Y axes (span `size` in world units,
    /// centered on the transform origin) and store each sample into the
    /// corresponding image pixel (samples centered on pixels). The image
    /// should have a 32-bit float format and must not be compressed. The
    /// written pixel count is bounded by the shared
    /// `MAX_GENERATED_IMAGE_PIXELS` script workload budget.
    #[func]
    fn generate_image_from_sdf(
        &self,
        mut im: Gd<godot::classes::Image>,
        transform: Transform3D,
        size: Vector2,
    ) {
        let width = im.get_width();
        let height = im.get_height();
        if width <= 0 || height <= 0 {
            godot_error!("VoxelGeneratorGraph.generate_image_from_sdf: image must not be empty");
            return;
        }
        let pixel_count = i64::from(width) * i64::from(height);
        if pixel_count > crate::resources3::MAX_GENERATED_IMAGE_PIXELS {
            godot_error!(
                "VoxelGeneratorGraph.generate_image_from_sdf: pixel count exceeds the script workload limit"
            );
            return;
        }
        if !size.x.is_finite() || !size.y.is_finite() || size.x <= 0.0 || size.y <= 0.0 {
            godot_error!(
                "VoxelGeneratorGraph.generate_image_from_sdf: size components must be finite and positive"
            );
            return;
        }
        if im.is_compressed() {
            godot_error!(
                "VoxelGeneratorGraph.generate_image_from_sdf: image must not be compressed"
            );
            return;
        }
        let Some(graph) = self.runtime_graph("generate_image_from_sdf") else {
            return;
        };
        let Ok(compiled) = CompiledGraph::compile(&graph) else {
            godot_error!("VoxelGeneratorGraph.generate_image_from_sdf: graph does not compile");
            return;
        };
        if !compiled.nodes().iter().any(|n| n.kind.is_output()) {
            godot_error!(
                "VoxelGeneratorGraph.generate_image_from_sdf: graph has no SDF output node"
            );
            return;
        }
        let mut scratch = voxel_core::generators::graph::CompiledScratch::new();
        for py in 0..height {
            for px in 0..width {
                // Pixel-center samples; +Y up in the plane like upstream.
                let u = ((px as f32 + 0.5) / width as f32 - 0.5) * size.x;
                let v = (0.5 - (py as f32 + 0.5) / height as f32) * size.y;
                let local = Vector3::new(u, v, 0.0);
                let world = transform.basis * local + transform.origin;
                let sdf = sample_compiled_sdf(&compiled, world.x, world.y, world.z, &mut scratch);
                im.set_pixel(px, py, Color::from_rgb(sdf, sdf, sdf));
            }
        }
    }

    /// Canonical `bake_sphere_bumpmap`: fill `im` with a height map of the
    /// graph's signed distance on the sphere of `ref_radius` around the
    /// origin, in panorama projection (the image wraps the sphere once along
    /// its width; its top row is the south pole). Each pixel is the distance
    /// brought from `sdf_min..sdf_max` to `0..1` and turned around: the
    /// brighter, the closer the surface. The image must not be compressed and
    /// may have at most as many pixels as `generate_image_from_sdf` accepts.
    /// Nothing is written when the graph does not compile or has no SDF
    /// output.
    #[func]
    fn bake_sphere_bumpmap(
        &self,
        mut im: Gd<godot::classes::Image>,
        ref_radius: f32,
        sdf_min: f32,
        sdf_max: f32,
    ) {
        let Some((width, height)) = sphere_bake_image_size(&im, "bake_sphere_bumpmap") else {
            return;
        };
        let Some(graph) = self.runtime_graph("bake_sphere_bumpmap") else {
            return;
        };
        let baked = bake_sphere(&graph, |compiled| {
            voxel_core::generators::graph::bake_sphere_bumpmap(
                compiled, width, height, ref_radius, sdf_min, sdf_max,
            )
        });
        match baked {
            Ok(pixels) => {
                for (i, value) in pixels.iter().enumerate() {
                    im.set_pixel(
                        (i % width) as i32,
                        (i / width) as i32,
                        Color::from_rgb(*value, *value, *value),
                    );
                }
            }
            Err(message) => {
                godot_error!("VoxelGeneratorGraph.bake_sphere_bumpmap: {message}");
            }
        }
    }

    /// Canonical `bake_sphere_normalmap`: fill `im` with a normal map of the
    /// same surface over the same panorama, for a generator that makes a
    /// planet. `strength` says how much the distance tilts the normals, and
    /// its sign which way is out; a normal pointing straight out of the
    /// sphere is `(0.5, 0.5, 1)`. Same image requirements and failures as
    /// [`Self::bake_sphere_bumpmap`].
    #[func]
    fn bake_sphere_normalmap(
        &self,
        mut im: Gd<godot::classes::Image>,
        ref_radius: f32,
        strength: f32,
    ) {
        let Some((width, height)) = sphere_bake_image_size(&im, "bake_sphere_normalmap") else {
            return;
        };
        let Some(graph) = self.runtime_graph("bake_sphere_normalmap") else {
            return;
        };
        let baked = bake_sphere(&graph, |compiled| {
            voxel_core::generators::graph::bake_sphere_normalmap(
                compiled, width, height, ref_radius, strength,
            )
        });
        match baked {
            Ok(pixels) => {
                for (i, color) in pixels.iter().enumerate() {
                    im.set_pixel(
                        (i % width) as i32,
                        (i / width) as i32,
                        Color::from_rgb(color[0], color[1], color[2]),
                    );
                }
            }
            Err(message) => {
                godot_error!("VoxelGeneratorGraph.bake_sphere_normalmap: {message}");
            }
        }
    }

    // -----------------------------------------------------------------
    // Pinned VoxelGeneratorGraph members (upstream VoxelGeneratorGraph.xml).
    // -----------------------------------------------------------------

    /// Pinned `debug_block_clipping` getter. Stored faithfully; the core does
    /// not implement clipped-block inversion yet, so it steers nothing.
    #[func]
    fn is_debug_clipped_blocks(&self) -> bool {
        self.debug_block_clipping_value
    }

    #[func]
    fn set_debug_clipped_blocks(&mut self, enabled: bool) {
        self.debug_block_clipping_value = enabled;
    }

    /// Pinned `sdf_clip_threshold` getter (any finite real).
    #[func]
    fn get_sdf_clip_threshold(&self) -> f32 {
        self.sdf_clip_threshold_value
    }

    #[func]
    fn set_sdf_clip_threshold(&mut self, threshold: f32) {
        if validate_graph_finite_float(threshold).is_err() {
            godot_error!("VoxelGeneratorGraph.set_sdf_clip_threshold: value must be finite");
            return;
        }
        self.sdf_clip_threshold_value = threshold;
    }

    /// Pinned `subdivision_size` getter (positive power of two).
    #[func]
    fn get_subdivision_size(&self) -> i64 {
        self.subdivision_size_value
    }

    #[func]
    fn set_subdivision_size(&mut self, size: i64) {
        if validate_graph_subdivision_size(size).is_err() {
            godot_error!(
                "VoxelGeneratorGraph.set_subdivision_size: value must be a power of two >= 2"
            );
            return;
        }
        self.subdivision_size_value = size;
    }

    /// Pinned `texture_mode` getter (enum `TextureMode`).
    #[func]
    fn get_texture_mode(&self) -> i64 {
        self.texture_mode_value
    }

    #[func]
    fn set_texture_mode(&mut self, mode: i64) {
        if validate_graph_texture_mode(mode).is_err() {
            godot_error!(
                "VoxelGeneratorGraph.set_texture_mode: value must be TEXTURE_MODE_MIXEL4 (0) or TEXTURE_MODE_SINGLE (1)"
            );
            return;
        }
        self.texture_mode_value = mode;
    }

    /// Pinned `use_optimized_execution_map` getter. Stored faithfully; the
    /// Rust runtime has no per-area node-skipping execution map yet.
    #[func]
    fn is_using_optimized_execution_map(&self) -> bool {
        self.use_optimized_execution_map_value
    }

    #[func]
    fn set_use_optimized_execution_map(&mut self, enabled: bool) {
        self.use_optimized_execution_map_value = enabled;
    }

    /// Pinned `use_subdivision` getter. Gates `subdivision_size`, which the
    /// core does not consume yet.
    #[func]
    fn is_using_subdivision(&self) -> bool {
        self.use_subdivision_value
    }

    #[func]
    fn set_use_subdivision(&mut self, enabled: bool) {
        self.use_subdivision_value = enabled;
    }

    /// Pinned `use_xz_caching` getter. Wired to the core generator's
    /// XZ-prefix cache (see `create_core_generator`).
    #[func]
    fn is_using_xz_caching(&self) -> bool {
        self.use_xz_caching_value
    }

    #[func]
    fn set_use_xz_caching(&mut self, enabled: bool) {
        self.use_xz_caching_value = enabled;
    }

    /// Upstream's `graph_data`: what the main function saves.
    #[func]
    fn _get_graph_data(&self) -> VarDictionary {
        self.main_function.bind().graph_data()
    }

    /// Read upstream's `graph_data` into the main function.
    #[func]
    fn _set_graph_data(&mut self, data: VarDictionary) {
        self.main_function.bind().load_graph_data_or_clear(&data);
    }

    // -----------------------------------------------------------------
    // The port's first model of the graph
    // -----------------------------------------------------------------

    /// Remove every node from the graph.
    #[func]
    fn clear_graph(&mut self) {
        self.main_function.bind().clear_graph();
    }

    /// Append a node. Port arguments are node ids; `-1` means unconnected.
    /// Returns the new node id, or `-1` for an unknown kind or a refused value.
    #[func]
    fn add_node(&mut self, kind: GString, a: i64, b: i64, c: i64, d: i64, value: f32) -> i64 {
        if !value.is_finite() {
            godot_error!("VoxelGeneratorGraph.add_node: value must be finite");
            return -1;
        }
        let Some(node_kind) = voxel_core::generators::graph::node_kind_from_spec(
            &kind.to_string(),
            a,
            b,
            c,
            d,
            value,
            0.0,
        ) else {
            godot_error!("VoxelGeneratorGraph.add_node: unknown kind '{kind}'");
            return -1;
        };
        self.push_legacy(node_kind, "add_node")
    }

    /// Append an `Expression` node. Variables `x`/`y`/`z` bind to the given
    /// port ids (`-1` = 0.0). Returns the new node id, or `-1` on parse error.
    #[func]
    fn add_expression_node(&mut self, expression: GString, x: i64, y: i64, z: i64) -> i64 {
        let expression = match voxel_core::generators::graph::expression_node::ExpressionNode::new(
            &expression.to_string(),
            &[("x", 0), ("y", 1), ("z", 2)],
        ) {
            Ok(parsed) => std::sync::Arc::new(parsed),
            Err(message) => {
                godot_error!("VoxelGeneratorGraph.add_expression_node: {message}");
                return -1;
            }
        };
        self.push_legacy(
            NodeKind::Expression {
                x: voxel_core::generators::graph::optional_graph_port(x),
                y: voxel_core::generators::graph::optional_graph_port(y),
                z: voxel_core::generators::graph::optional_graph_port(z),
                expr: expression,
            },
            "add_expression_node",
        )
    }

    /// Append an `Image2D` node filled with `fill`, sampled at ports `x`/`y`.
    #[func]
    fn add_image2d_node(&mut self, width: i32, height: i32, fill: f32, x: i64, y: i64) -> i64 {
        if width <= 0 || height <= 0 || width > 4096 || height > 4096 || !fill.is_finite() {
            godot_error!(
                "VoxelGeneratorGraph.add_image2d_node: width/height must be in 1..=4096 and fill finite"
            );
            return -1;
        }
        let image = voxel_core::generators::graph::image::Image2D::new_filled(
            width as u32,
            height as u32,
            fill,
        );
        self.push_legacy(
            NodeKind::Image2D {
                x: voxel_core::generators::graph::optional_graph_port(x),
                y: voxel_core::generators::graph::optional_graph_port(y),
                image: std::sync::Arc::new(image),
            },
            "add_image2d_node",
        )
    }

    /// Number of nodes in the graph.
    #[func]
    fn get_graph_node_count(&self) -> i32 {
        i32::try_from(self.main_function.bind().node_count()).unwrap_or(i32::MAX)
    }

    /// `true` if the current graph compiles (every node lowers, no cycle).
    #[func]
    fn compile_graph(&self) -> bool {
        self.lowered_graph(false)
            .is_ok_and(|graph| CompiledGraph::compile(&graph).is_ok())
    }

    /// The whole graph in the compact interchange `set_graph_json` reads:
    /// `{"nodes":[{id, kind, a, b, c, d, value, expr, …}]}`, a lowered graph
    /// with its function nodes expanded. `{}` for an empty graph.
    #[func]
    fn get_graph_json(&self) -> GString {
        if self.main_function.bind().node_count() == 0 {
            return "{}".to_godot();
        }
        match self.lowered_graph(true) {
            Ok(graph) => voxel_core::generators::graph::graph_to_json(&graph).to_godot(),
            Err(error) => {
                godot_error!("VoxelGeneratorGraph.get_graph_json: {error}");
                "{}".to_godot()
            }
        }
    }

    /// Replace the graph with the one a compact interchange string holds
    /// (`{"nodes":[...]}`, as `get_graph_json` writes). `{}` or an empty
    /// string clears nothing; a string that cannot be read logs an error and
    /// leaves the graph as it was.
    #[func]
    fn set_graph_json(&mut self, json: GString) {
        let text = json.to_string();
        let trimmed = text.trim();
        if trimmed.is_empty() || trimmed == "{}" {
            return;
        }
        match parse_graph_json(trimmed).and_then(|graph| GraphFunction::from_legacy_graph(&graph)) {
            Ok(function) => self.replace_main_function(function),
            Err(message) => godot_error!("VoxelGeneratorGraph.set_graph_json: {message}"),
        }
    }

    /// The signed distance of a sphere (`center`, radius `r`) at world point
    /// `(px,py,pz)`, negative inside. Returns `NaN` for invalid input.
    #[func]
    #[allow(clippy::too_many_arguments)]
    fn sample_sphere_sdf(
        &self,
        cx: f32,
        cy: f32,
        cz: f32,
        r: f32,
        px: f32,
        py: f32,
        pz: f32,
    ) -> f32 {
        if !cx.is_finite()
            || !cy.is_finite()
            || !cz.is_finite()
            || !px.is_finite()
            || !py.is_finite()
            || !pz.is_finite()
            || !r.is_finite()
            || r < 0.0
        {
            godot_error!("VoxelGeneratorGraph.sample_sphere_sdf: inputs must be finite and radius non-negative");
            return f32::NAN;
        }
        sample_sdf(&sphere_at_graph(cx, cy, cz, r, px, py, pz), 0.0, 0.0, 0.0).unwrap_or(f32::NAN)
    }

    /// Returns the number of nodes in the graph.
    #[func]
    fn get_node_count(&self) -> i32 {
        self.get_graph_node_count()
    }

    /// Compile the current graph and sample the SDF at `(x, y, z)`.
    /// Returns `NaN` if the graph is empty or does not compile.
    #[func]
    fn compile_and_sample(&self, x: f32, y: f32, z: f32) -> f32 {
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            godot_error!("VoxelGeneratorGraph.compile_and_sample: coordinates must be finite");
            return f32::NAN;
        }
        if self.main_function.bind().node_count() == 0 {
            return f32::NAN;
        }
        self.lowered_graph(false)
            .ok()
            .and_then(|graph| sample_sdf(&graph, x, y, z))
            .unwrap_or(f32::NAN)
    }
}

impl VoxelGeneratorGraphGD {
    /// A node of the main function was renamed: the generator says so too.
    ///
    /// Takes a shared reference, so that a handler of either signal may read
    /// the generator, and so that a rename never waits for the generator while
    /// a thread holds the generator and waits for the function. The signal is
    /// sent through the handle, which needs no mutable reference.
    pub(crate) fn emit_node_name_changed(&self, node_id: i64) {
        self.to_gd().signals().node_name_changed().emit(node_id);
    }

    /// The graph as the runtime evaluates it, or an error saying which node
    /// cannot be lowered. With `eager`, every node that can be lowered is,
    /// not only those an output reads.
    pub(crate) fn lowered_graph(
        &self,
        eager: bool,
    ) -> Result<std::sync::Arc<voxel_core::generators::graph::Graph>, FunctionError> {
        self.main_function.bind().lowered(eager)
    }

    /// The same, with the error logged and `None` in its place.
    fn runtime_graph(
        &self,
        method: &str,
    ) -> Option<std::sync::Arc<voxel_core::generators::graph::Graph>> {
        match self.lowered_graph(false) {
            Ok(graph) => Some(graph),
            Err(error) => {
                godot_error!("VoxelGeneratorGraph.{method}: {error}");
                None
            }
        }
    }

    /// Add one node of the port's first model to the graph. Answers the index
    /// the node has there, which the port arguments of `add_node` use.
    fn push_legacy(&mut self, kind: NodeKind, method: &str) -> i64 {
        let function = self.main_function.bind();
        match function.push_legacy(&kind) {
            Ok(index) => i64::from(index),
            Err(message) => {
                godot_error!("VoxelGeneratorGraph.{method}: {message}");
                -1
            }
        }
    }

    fn replace_main_function(&mut self, function: GraphFunction) {
        self.main_function.bind().replace_with(function);
    }

    /// Build the engine-agnostic generator assigned to terrain. An empty graph
    /// becomes a default origin sphere so assigning this resource never
    /// silently turns into Waves. The pinned `use_xz_caching` property gates
    /// the core generator's XZ-prefix cache.
    pub(crate) fn create_core_generator(&self) -> voxel_core::storage::SharedVoxelGenerator {
        let graph = match self.lowered_graph(false) {
            Ok(graph) if graph.nodes().is_empty() => default_sphere_graph(),
            Ok(graph) => (*graph).clone(),
            Err(error) => {
                // Reported once per terrain: it asks for its generator when it
                // is set up, not for every block.
                godot_error!("VoxelGeneratorGraph: the graph does not lower: {error}");
                voxel_core::generators::graph::Graph::new()
            }
        };
        Arc::new(
            voxel_core::generators::graph::GraphGenerator::new(graph)
                .with_xz_caching(self.use_xz_caching_value),
        )
    }
}

/// The graph of an empty generator: a sphere of radius 32 at the origin, so
/// that assigning the resource never gives an empty world.
fn default_sphere_graph() -> voxel_core::generators::graph::Graph {
    use voxel_core::generators::graph::{Graph, GraphPort, NodeKind};
    let mut graph = Graph::new();
    let nx = graph.push(NodeKind::InputX);
    let ny = graph.push(NodeKind::InputY);
    let nz = graph.push(NodeKind::InputZ);
    let nr = graph.push(NodeKind::Constant(32.0));
    let sphere = graph.push(NodeKind::SdfSphere {
        x: Some(GraphPort::new(nx)),
        y: Some(GraphPort::new(ny)),
        z: Some(GraphPort::new(nz)),
        radius: Some(GraphPort::new(nr)),
    });
    graph.push(NodeKind::OutputSdf {
        a: Some(GraphPort::new(sphere)),
    });
    graph
}

/// The built-in sin-waves terrain preset (`debug_load_waves_preset`):
/// `sdf = sin(0.1 * x) + cos(0.1 * z)`. Built from existing node kinds
/// (InputX/Z, Constant, Multiply, Sin, Cos, Add, OutputSdf) so it exercises
/// the ordinary graph pipeline. Engine-free for unit testing.
fn waves_preset_graph() -> voxel_core::generators::graph::Graph {
    use voxel_core::generators::graph::{Graph, GraphPort, NodeKind};
    const FREQUENCY: f32 = 0.1;
    let mut graph = Graph::new();
    let nx = graph.push(NodeKind::InputX);
    let nz = graph.push(NodeKind::InputZ);
    let frequency = graph.push(NodeKind::Constant(FREQUENCY));
    let scaled_x = graph.push(NodeKind::Multiply {
        a: Some(GraphPort::new(nx)),
        b: Some(GraphPort::new(frequency)),
    });
    let scaled_z = graph.push(NodeKind::Multiply {
        a: Some(GraphPort::new(nz)),
        b: Some(GraphPort::new(frequency)),
    });
    let sin_x = graph.push(NodeKind::Sin {
        a: Some(GraphPort::new(scaled_x)),
    });
    let cos_z = graph.push(NodeKind::Cos {
        a: Some(GraphPort::new(scaled_z)),
    });
    let sum = graph.push(NodeKind::Add {
        a: Some(GraphPort::new(sin_x)),
        b: Some(GraphPort::new(cos_z)),
    });
    graph.push(NodeKind::OutputSdf {
        a: Some(GraphPort::new(sum)),
    });
    graph
}

/// Map a core topology error to the pinned `compile()` report fields:
/// `(node_id, message)`. `node_id` is `-1` when the error is not about a
/// particular node (cycles). Engine-free for unit testing.
pub(crate) fn graph_compile_error_report(
    error: &voxel_core::generators::graph::TopoError,
) -> (i64, String) {
    use voxel_core::generators::graph::TopoError;
    match error {
        TopoError::Cycle => (
            -1,
            "the graph contains a cycle (a node depends on itself)".to_owned(),
        ),
        TopoError::DanglingPort(id) => (
            i64::from(*id),
            format!("an input references node {id}, which does not exist"),
        ),
    }
}

/// A graph holding one sphere: the signed distance of the sphere of radius
/// `r` around `(cx, cy, cz)`, read at `(px, py, pz)`. `SdfSphere` measures
/// from the origin, so the point goes in relative to the center.
fn sphere_at_graph(cx: f32, cy: f32, cz: f32, r: f32, px: f32, py: f32, pz: f32) -> Graph {
    let mut graph = Graph::new();
    let x = graph.push(NodeKind::Constant(px - cx));
    let y = graph.push(NodeKind::Constant(py - cy));
    let z = graph.push(NodeKind::Constant(pz - cz));
    let radius = graph.push(NodeKind::Constant(r));
    let sphere = graph.push(NodeKind::SdfSphere {
        x: Some(GraphPort::new(x)),
        y: Some(GraphPort::new(y)),
        z: Some(GraphPort::new(z)),
        radius: Some(GraphPort::new(radius)),
    });
    graph.push(NodeKind::OutputSdf {
        a: Some(GraphPort::new(sphere)),
    });
    graph
}

/// Sample the first SDF output of a compiled graph at a single world point.
/// Returns `NaN` when the graph produces no SDF output. Engine-free.
fn sample_compiled_sdf(
    compiled: &voxel_core::generators::graph::CompiledGraph,
    x: f32,
    y: f32,
    z: f32,
    scratch: &mut voxel_core::generators::graph::CompiledScratch,
) -> f32 {
    use voxel_core::generators::graph::{GraphInputs, GraphOutput};
    let xs = [x];
    let zs = [z];
    let inputs = GraphInputs { x: &xs, y, z: &zs };
    let mut out = Vec::new();
    compiled.generate_slice(&inputs, 1, scratch, &mut out, false);
    out.into_iter()
        .find(|(kind, _)| *kind == GraphOutput::Sdf)
        .and_then(|(_, values)| values.into_iter().next())
        .unwrap_or(f32::NAN)
}

/// The size of the image a sphere bake writes into, or `None` with an error
/// when it has no pixels, is compressed, or has more pixels than the script
/// workload budget allows.
fn sphere_bake_image_size(im: &Gd<godot::classes::Image>, caller: &str) -> Option<(usize, usize)> {
    let width = usize::try_from(im.get_width()).unwrap_or(0);
    let height = usize::try_from(im.get_height()).unwrap_or(0);
    if width == 0 || height == 0 {
        godot_error!("VoxelGeneratorGraph.{caller}: image must not be empty");
        return None;
    }
    if im.is_compressed() {
        godot_error!("VoxelGeneratorGraph.{caller}: image must not be compressed");
        return None;
    }
    if i64::try_from(width * height).unwrap_or(i64::MAX)
        > crate::resources3::MAX_GENERATED_IMAGE_PIXELS
    {
        godot_error!("VoxelGeneratorGraph.{caller}: pixel count exceeds the script workload limit");
        return None;
    }
    Some((width, height))
}

/// Compile `graph` and bake from it, with the failures of either as messages.
fn bake_sphere<R>(
    graph: &voxel_core::generators::graph::Graph,
    bake: impl FnOnce(
        &voxel_core::generators::graph::CompiledGraph,
    ) -> Result<R, voxel_core::generators::graph::SphereBakeError>,
) -> Result<R, String> {
    voxel_core::generators::graph::CompiledGraph::compile(graph)
        .map_err(|error| graph_compile_error_report(&error).1)
        .and_then(|compiled| bake(&compiled).map_err(|error| error.to_string()))
}

/// Interval estimate of the graph's SDF output over the axis-aligned box with
/// corners `min_pos`/`max_pos` (corners may be given in any order). Returns
/// `(min, max)`; infinite bounds mean "not analysable" (hard nodes such as
/// noise fall back to a conservative full range). Engine-free for testing.
fn graph_debug_analyze_range(
    graph: &voxel_core::generators::graph::Graph,
    min_pos: [f32; 3],
    max_pos: [f32; 3],
) -> Result<(f32, f32), String> {
    use voxel_core::generators::graph::CompiledGraph;
    use voxel_core::math::Interval;
    if min_pos.iter().chain(max_pos.iter()).any(|v| !v.is_finite()) {
        return Err("box corners must be finite".to_owned());
    }
    let compiled =
        CompiledGraph::compile(graph).map_err(|error| graph_compile_error_report(&error).1)?;
    let interval = compiled.analyze_range(
        Interval::from_unordered(min_pos[0], max_pos[0]),
        Interval::from_unordered(min_pos[1], max_pos[1]),
        Interval::from_unordered(min_pos[2], max_pos[2]),
    );
    Ok((interval.min, interval.max))
}

/// Upper bound on ray-march samples in [`graph_raycast_sdf_approx`]. Keeps a
/// degenerate long-ray / tiny-stride combination from hanging the caller;
/// matching upstream exactly is not attempted.
const MAX_RAYCAST_SAMPLES: u32 = 65_536;

/// March the ray from `ray_origin` towards `ray_end` in steps of `stride`,
/// sampling the compiled SDF at each step.
///
/// * `Ok(Some(distance))` — first sample along the ray where the SDF is
///   negative; `distance` is measured from `ray_origin` and is accurate up to
///   `stride`.
/// * `Ok(None)` — the ray never entered matter (or the march hit the sample
///   cap; see [`MAX_RAYCAST_SAMPLES`]).
/// * `Err(message)` — invalid input (non-finite endpoints, zero-length ray,
///   non-positive stride) or the graph does not compile / has no SDF output.
///
/// Engine-free for unit testing.
fn graph_raycast_sdf_approx(
    graph: &voxel_core::generators::graph::Graph,
    ray_origin: [f32; 3],
    ray_end: [f32; 3],
    stride: f32,
) -> Result<Option<f32>, String> {
    use voxel_core::generators::graph::CompiledGraph;
    if ray_origin
        .iter()
        .chain(ray_end.iter())
        .any(|v| !v.is_finite())
    {
        return Err("ray endpoints must be finite".to_owned());
    }
    if !stride.is_finite() || stride <= 0.0 {
        return Err("stride must be finite and strictly positive".to_owned());
    }
    let delta = [
        ray_end[0] - ray_origin[0],
        ray_end[1] - ray_origin[1],
        ray_end[2] - ray_origin[2],
    ];
    let length = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    if length == 0.0 {
        return Err("ray has zero length".to_owned());
    }
    if !length.is_finite() {
        return Err("ray is too long (length is not finite)".to_owned());
    }
    let compiled =
        CompiledGraph::compile(graph).map_err(|error| graph_compile_error_report(&error).1)?;
    if !compiled.nodes().iter().any(|n| n.kind.is_output()) {
        return Err("graph has no SDF output node".to_owned());
    }
    let direction = [delta[0] / length, delta[1] / length, delta[2] / length];
    let samples = ((length / stride) + 1.0)
        .min(MAX_RAYCAST_SAMPLES as f32)
        .max(1.0) as u32;
    let mut scratch = voxel_core::generators::graph::CompiledScratch::new();
    for i in 0..samples {
        let d = (i as f32) * stride;
        if d > length {
            break;
        }
        let sdf = sample_compiled_sdf(
            &compiled,
            ray_origin[0] + direction[0] * d,
            ray_origin[1] + direction[1] * d,
            ray_origin[2] + direction[2] * d,
            &mut scratch,
        );
        if sdf < 0.0 {
            return Ok(Some(d));
        }
    }
    Ok(None)
}

/// Indicative microseconds-per-voxel timing of the compiled graph
/// (`debug_measure_microseconds_per_voxel`). With
/// `use_singular_queries = false`, times whole Y-slice generation; with
/// `true`, times one single-voxel query per voxel. Returns `-1.0` when the
/// graph does not compile or has no SDF output. Engine-free for testing.
fn graph_measure_microseconds_per_voxel(
    graph: &voxel_core::generators::graph::Graph,
    use_singular_queries: bool,
) -> f32 {
    use std::time::Instant;
    use voxel_core::generators::graph::{CompiledGraph, CompiledScratch, GraphInputs};
    let Ok(compiled) = CompiledGraph::compile(graph) else {
        return -1.0;
    };
    if !compiled.nodes().iter().any(|n| n.kind.is_output()) {
        return -1.0;
    }
    let mut scratch = CompiledScratch::new();
    let mut outputs = Vec::new();
    const SLICE_SIDE: usize = 32;
    const SLICE_VOXELS: usize = SLICE_SIDE * SLICE_SIDE;
    const SLICE_ITERATIONS: usize = 8;
    const SINGULAR_QUERIES: usize = 512;
    let xs: Vec<f32> = (0..SLICE_VOXELS).map(|i| (i % SLICE_SIDE) as f32).collect();
    let zs: Vec<f32> = (0..SLICE_VOXELS).map(|i| (i / SLICE_SIDE) as f32).collect();
    let start = Instant::now();
    let total_voxels = if use_singular_queries {
        for i in 0..SINGULAR_QUERIES {
            let x = [i as f32];
            let z = [(i / 3) as f32];
            let inputs = GraphInputs {
                x: &x,
                y: (i % 5) as f32,
                z: &z,
            };
            compiled.generate_slice(&inputs, 1, &mut scratch, &mut outputs, false);
        }
        SINGULAR_QUERIES
    } else {
        for _ in 0..SLICE_ITERATIONS {
            let inputs = GraphInputs {
                x: &xs,
                y: 0.0,
                z: &zs,
            };
            compiled.generate_slice(&inputs, SLICE_VOXELS, &mut scratch, &mut outputs, false);
        }
        SLICE_VOXELS * SLICE_ITERATIONS
    };
    let elapsed = start.elapsed();
    (elapsed.as_secs_f64() * 1.0e6 / total_voxels as f64) as f32
}

/// Finite-float validation for the canonical graph float property.
fn validate_graph_finite_float(value: f32) -> Result<f32, &'static str> {
    if !value.is_finite() {
        return Err("value must be finite");
    }
    Ok(value)
}

/// `subdivision_size` must be a positive power of two (upstream rejects other
/// values so block subdivision stays aligned).
fn validate_graph_subdivision_size(size: i64) -> Result<i64, &'static str> {
    if size < 2 || (size & (size - 1)) != 0 {
        return Err("value must be a power of two >= 2");
    }
    Ok(size)
}

/// `texture_mode` accepts exactly the two pinned `TextureMode` values.
fn validate_graph_texture_mode(mode: i64) -> Result<i64, &'static str> {
    if mode == VoxelGeneratorGraphGD::TEXTURE_MODE_MIXEL4
        || mode == VoxelGeneratorGraphGD::TEXTURE_MODE_SINGLE
    {
        return Ok(mode);
    }
    Err("value must be TEXTURE_MODE_MIXEL4 (0) or TEXTURE_MODE_SINGLE (1)")
}

/// Parse the compact interchange produced / accepted by `set_graph_json`.
/// Format: `{"nodes":[{"kind":"InputX"},{"kind":"Constant","value":10},
/// {"kind":"SdfSphere","a":0,"b":1,"c":2,"d":3},{"kind":"OutputSdf","a":4}]}`.
fn parse_graph_json(text: &str) -> Result<voxel_core::generators::graph::Graph, String> {
    use voxel_core::generators::graph::{node_kind_from_spec_full, Graph};
    let mut graph = Graph::new();
    let Some(nodes_start) = text.find('[') else {
        return Err("expected a JSON object with a nodes array".to_owned());
    };
    let Some(nodes_end) = text.rfind(']') else {
        return Err("nodes array is not closed".to_owned());
    };
    if nodes_end < nodes_start {
        return Err("nodes array is malformed".to_owned());
    }
    let body = &text[nodes_start + 1..nodes_end];
    for raw_object in body.split('}') {
        let object = raw_object.trim().trim_start_matches(',').trim();
        if object.is_empty() {
            continue;
        }
        let object = object.trim_start_matches('{').trim();
        let Some(kind) = json_string_field(object, "kind") else {
            return Err("each node must have a kind".to_owned());
        };
        let a = json_i64_field(object, "a").unwrap_or(-1);
        let b = json_i64_field(object, "b").unwrap_or(-1);
        let c = json_i64_field(object, "c").unwrap_or(-1);
        let d = json_i64_field(object, "d").unwrap_or(-1);
        let value = json_f32_field(object, "value").unwrap_or(0.0);
        let value2 = json_f32_field(object, "value2").unwrap_or(0.0);
        let node_kind = if kind == "Expression" {
            let expr = json_string_field(object, "expr").unwrap_or_default();
            // An expression over `x`, `y`, `z`, or over the inputs its
            // `vars` and `ports` name.
            match (
                json_string_array_field(object, "vars"),
                json_i64_array_field(object, "ports"),
            ) {
                (Some(names), Some(ports)) if !names.is_empty() => {
                    voxel_core::generators::graph::expression_inputs_from_spec(
                        &expr, &names, &ports,
                    )?
                }
                _ => {
                    let parsed =
                        voxel_core::generators::graph::expression_node::ExpressionNode::new(
                            &expr,
                            &[("x", 0), ("y", 1), ("z", 2)],
                        )?;
                    voxel_core::generators::graph::NodeKind::Expression {
                        x: voxel_core::generators::graph::optional_graph_port(a),
                        y: voxel_core::generators::graph::optional_graph_port(b),
                        z: voxel_core::generators::graph::optional_graph_port(c),
                        expr: std::sync::Arc::new(parsed),
                    }
                }
            }
        } else {
            // The seed of a spots node, or a domain warp's whole settings.
            let ints = json_i64_array_field(object, "ints").unwrap_or_default();
            // A domain warp's other settings.
            let floats = json_f32_array_field(object, "floats").unwrap_or_default();
            let Some(node_kind) =
                node_kind_from_spec_full(&kind, a, b, c, d, value, value2, &ints, &floats)
            else {
                return Err(format!("unknown or invalid node kind '{kind}'"));
            };
            node_kind
        };
        graph.push(node_kind);
    }
    if graph.nodes().is_empty() {
        return Err("nodes array is empty".to_owned());
    }
    Ok(graph)
}

fn json_string_field(object: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let rest = object.split_once(&needle)?.1;
    let rest = rest.trim_start_matches(|c: char| c == ':' || c.is_whitespace());
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(rest[..end].to_owned())
}

fn json_i64_field(object: &str, key: &str) -> Option<i64> {
    json_number_token(object, key)?.parse().ok()
}

fn json_f32_field(object: &str, key: &str) -> Option<f32> {
    json_number_token(object, key)?.parse().ok()
}

fn json_number_token<'a>(object: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let rest = object.split_once(&needle)?.1;
    let rest = rest.trim_start_matches(|c: char| c == ':' || c.is_whitespace());
    let end = rest
        .find(|c: char| {
            !(c.is_ascii_digit() || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E')
        })
        .unwrap_or(rest.len());
    let token = rest[..end].trim();
    if token.is_empty() {
        None
    } else {
        Some(token)
    }
}

/// The items of an array under `key`, between its brackets.
fn json_array_field<'a>(object: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\":");
    let rest = object.split_once(&needle)?.1;
    let rest = rest.trim_start().strip_prefix('[')?;
    let end = rest.find(']')?;
    Some(&rest[..end])
}

fn json_string_array_field(object: &str, key: &str) -> Option<Vec<String>> {
    let items = json_array_field(object, key)?;
    if items.trim().is_empty() {
        return Some(Vec::new());
    }
    Some(
        items
            .split(',')
            .map(|item| item.trim().trim_matches('"').to_owned())
            .collect(),
    )
}

fn json_i64_array_field(object: &str, key: &str) -> Option<Vec<i64>> {
    let items = json_array_field(object, key)?;
    if items.trim().is_empty() {
        return Some(Vec::new());
    }
    items
        .split(',')
        .map(|item| item.trim().parse::<i64>())
        .collect::<Result<Vec<i64>, _>>()
        .ok()
}

fn json_f32_array_field(object: &str, key: &str) -> Option<Vec<f32>> {
    let items = json_array_field(object, key)?;
    if items.trim().is_empty() {
        return Some(Vec::new());
    }
    items
        .split(',')
        .map(|item| item.trim().parse::<f32>())
        .collect::<Result<Vec<f32>, _>>()
        .ok()
        .filter(|values| values.iter().all(|value| value.is_finite()))
}

#[cfg(test)]
mod graph_json_tests {
    use super::parse_graph_json;
    use voxel_core::generators::graph::function::{GraphFunction, NoFunctions};
    use voxel_core::generators::graph::{graph_to_json, lower_everything, GraphPort, NodeKind};
    use voxel_core::generators::spot_noise::SpotNoise;

    /// The text a graph has once it went through the main function of a
    /// generator, as `get_graph_json` writes it after `set_graph_json` read it.
    fn through_main_function(text: &str) -> String {
        let graph = parse_graph_json(text).expect("the interchange reads");
        let function = GraphFunction::from_legacy_graph(&graph).expect("the graph converts");
        graph_to_json(&lower_everything(&function, &NoFunctions).expect("the graph lowers"))
    }

    fn sample(graph: &voxel_core::generators::graph::Graph, x: f32, y: f32, z: f32) -> f32 {
        let compiled = voxel_core::generators::graph::CompiledGraph::compile(graph).unwrap();
        let mut scratch = voxel_core::generators::graph::CompiledScratch::new();
        super::sample_compiled_sdf(&compiled, x, y, z, &mut scratch)
    }

    /// Whether two interchange texts hold graphs that make the same thing.
    /// The main function writes its nodes in the order they feed the outputs,
    /// which is not the order they were written in.
    fn same_values(first: &str, second: &str) -> bool {
        let first = parse_graph_json(first).expect("the first reads");
        let second = parse_graph_json(second).expect("the second reads");
        if first.nodes().len() != second.nodes().len() {
            return false;
        }
        [
            (0.0f32, 0.0f32, 0.0f32),
            (1.0, 2.0, 3.0),
            (-4.0, 0.5, 2.0),
            (10.0, -10.0, 7.0),
            (0.75, 9.0, 9.0),
        ]
        .iter()
        .all(|&(x, y, z)| (sample(&first, x, y, z) - sample(&second, x, y, z)).abs() < 1e-5)
    }

    #[test]
    fn graph_json_round_trips_through_the_main_function() {
        let text = r#"{"nodes":[
            {"id":0,"kind":"InputX"},
            {"id":1,"kind":"InputY"},
            {"id":2,"kind":"InputZ"},
            {"id":3,"kind":"Constant","value":2.5},
            {"id":4,"kind":"Add","a":0,"b":3},
            {"id":5,"kind":"Expression","a":4,"b":1,"c":2,"expr":"x + y * z"},
            {"id":6,"kind":"SdfSphere","a":5,"b":1,"c":2},
            {"id":7,"kind":"ImageRepeat","a":0,"b":1,"value":0.75,"value2":1},
            {"id":8,"kind":"Min","a":6,"b":7},
            {"id":9,"kind":"OutputSdf","a":8}
        ]}"#;
        let again = through_main_function(text);
        assert!(same_values(text, &again), "{again}");
        // A second pass changes nothing more.
        assert_eq!(through_main_function(&again), again);

        // The brush a tool uses: a unit sphere unioned with the SDF it reads.
        let brush = r#"{"nodes":[{"id":0,"kind":"InputSdf"},{"id":1,"kind":"InputX"},{"id":2,"kind":"InputY"},{"id":3,"kind":"InputZ"},{"id":4,"kind":"Constant","value":1},{"id":5,"kind":"SdfSphere","a":1,"b":2,"c":3,"d":4},{"id":6,"kind":"Min","a":0,"b":5},{"id":7,"kind":"OutputSdf","a":6}]}"#;
        assert!(same_values(brush, &through_main_function(brush)));

        // The first model's defaults hold: a sphere with no wire to its radius
        // has radius 1, and nothing auto-connects.
        let unit = r#"{"nodes":[{"id":0,"kind":"InputX"},{"id":1,"kind":"InputY"},{"id":2,"kind":"InputZ"},{"id":3,"kind":"SdfSphere","a":0,"b":1,"c":2},{"id":4,"kind":"OutputSdf","a":3}]}"#;
        let graph = parse_graph_json(unit).unwrap();
        let lowered = lower_everything(
            &GraphFunction::from_legacy_graph(&graph).unwrap(),
            &NoFunctions,
        )
        .unwrap();
        assert!((sample(&lowered, 0.0, 0.0, 0.0) + 1.0).abs() < 1e-5);
        // An output nothing feeds gives zero, not y: the first model has no auto-connect.
        let loose = r#"{"nodes":[{"kind":"OutputSdf"}]}"#;
        let graph = parse_graph_json(loose).unwrap();
        let lowered = lower_everything(
            &GraphFunction::from_legacy_graph(&graph).unwrap(),
            &NoFunctions,
        )
        .unwrap();
        assert_eq!(sample(&lowered, 3.0, 5.0, 7.0), 0.0);
    }

    #[test]
    fn graph_json_reads_two_values_and_named_expression_inputs() {
        // A smoothstep keeps both edges, an image its fill and filter, an
        // expression the inputs its names bind to.
        let text = r#"{"nodes":[{"id":0,"kind":"InputX"},{"id":1,"kind":"Constant","value":4},{"id":2,"kind":"Smoothstep","a":0,"value":1.5,"value2":4.25},{"id":3,"kind":"Powi","a":2,"value":3},{"id":4,"kind":"Expression","a":1,"b":3,"c":-1,"d":-1,"expr":"u + v","vars":["u","v"],"ports":[1,3]},{"id":5,"kind":"OutputSdf","a":4}]}"#;
        let graph = parse_graph_json(text).expect("the interchange reads");
        assert!(matches!(
            graph.nodes()[2].kind,
            NodeKind::Smoothstep { edge0, edge1, .. } if edge0 == 1.5 && edge1 == 4.25
        ));
        assert!(matches!(
            &graph.nodes()[4].kind,
            NodeKind::ExpressionInputs { inputs, .. }
                if inputs.len() == 2 && inputs[0] == Some(GraphPort::new(1))
        ));
        let again = through_main_function(text);
        assert!(same_values(text, &again), "{again}");
        assert!(
            again.contains("\"ports\":[0,3],\"vars\":[\"u\",\"v\"]"),
            "{again}"
        );
        // The seed of a spots node travels as `ints`, its cell size as
        // `value` and its jitter as `value2`.
        let spots = r#"{"nodes":[{"id":0,"kind":"InputX"},{"id":1,"kind":"InputZ"},{"id":2,"kind":"Spots2D","a":0,"b":1,"value":16,"value2":0.5,"ints":[7]},{"id":3,"kind":"OutputSdf","a":2}]}"#;
        let graph = parse_graph_json(spots).expect("the interchange reads");
        assert!(matches!(
            &graph.nodes()[2].kind,
            NodeKind::Spot2D { spot, .. }
                if *spot == SpotNoise::new(7, 16.0, 0.5).unwrap()
        ));
        let again = through_main_function(spots);
        assert!(same_values(spots, &again), "{again}");
        assert!(again.contains("\"ints\":[7]"), "{again}");
        // A refused cell size is an error, and so is an unknown kind.
        assert!(parse_graph_json(r#"{"nodes":[{"kind":"Spots3D","value":-2}]}"#).is_err());
        assert!(parse_graph_json(r#"{"nodes":[{"kind":"Nope"}]}"#).is_err());
        assert_eq!(through_main_function(&again), again);
        // A name that is no identifier, or more names than ports, is refused.
        assert!(parse_graph_json(
            r#"{"nodes":[{"kind":"Expression","expr":"u","vars":["2u"],"ports":[0]}]}"#
        )
        .is_err());
        assert!(parse_graph_json(
            r#"{"nodes":[{"kind":"Expression","expr":"u + v","vars":["u","v"],"ports":[0]}]}"#
        )
        .is_err());
        assert!(parse_graph_json(r#"{"nodes":[{"kind":"Nope"}]}"#).is_err());
    }

    #[test]
    fn gradient_nodes_round_trip_with_their_warp() {
        use voxel_core::generators::graph::runtime::WarpAxis;
        use voxel_core::generators::noise::WarpConfig;
        let gradient = r#"{"nodes":[{"id":0,"kind":"InputX"},{"id":1,"kind":"InputZ"},{"id":2,"kind":"NoiseGradient2D","a":0,"b":1,"ints":[1,1,7,2,3,0],"floats":[0.05,30,2.5,0.4]},{"id":3,"kind":"OutputSdf","a":2}]}"#;
        let graph = parse_graph_json(gradient).expect("the interchange reads");
        let Some(NodeKind::NoiseGradient2D { axis, warp, .. }) =
            graph.nodes().iter().find_map(|node| match &node.kind {
                kind @ NodeKind::NoiseGradient2D { .. } => Some(kind),
                _ => None,
            })
        else {
            panic!("no gradient node: {:?}", graph.nodes());
        };
        // The axis, and every setting of the warp.
        assert_eq!(*axis, WarpAxis::Y);
        assert_eq!(
            **warp,
            WarpConfig {
                noise_type: Some(voxel_core::fastnoise_lite::DomainWarpType::OpenSimplex2Reduced),
                seed: Some(7),
                frequency: Some(0.05),
                amplitude: Some(30.0),
                fractal_type: Some(voxel_core::fastnoise_lite::FractalType::Ridged),
                fractal_octaves: Some(3),
                fractal_lacunarity: Some(2.5),
                fractal_gain: Some(0.4),
                rotation_type_3d: Some(voxel_core::fastnoise_lite::RotationType3D::None),
            }
        );
        // Through the main function of a generator: one gradient node, on the
        // output it gives, with everything it had.
        let again = through_main_function(gradient);
        assert!(same_values(gradient, &again), "{again}");
        assert_eq!(through_main_function(&again), again);
        // In 3D, a warp that leaves settings out keeps the library's defaults.
        let three = r#"{"nodes":[{"kind":"NoiseGradient3D","ints":[2,2,-4,5,2,2],"floats":[0.5,12,3,0.25]}]}"#;
        let graph = parse_graph_json(three).expect("the interchange reads");
        assert!(graph.nodes().iter().any(|node| matches!(
            &node.kind,
            NodeKind::NoiseGradient3D { axis: WarpAxis::Z, warp, .. }
                if warp.seed == Some(-4) && warp.amplitude == Some(12.0)
        )));
        // No axis, or a number that is not one: refused.
        assert!(parse_graph_json(r#"{"nodes":[{"kind":"NoiseGradient2D"}]}"#).is_err());
        assert!(parse_graph_json(
            r#"{"nodes":[{"kind":"NoiseGradient2D","ints":[7,0,0,0,1,0],"floats":[0.1,1,2,0.5]}]}"#
        )
        .is_err());
        // A number that is not one leaves its setting to the library, as a
        // seed that is not one leaves the spots node's.
        let loose = parse_graph_json(
            r#"{"nodes":[{"kind":"NoiseGradient3D","ints":[0,0,0,0,1,0],"floats":[NaN,1,2,0.5]}]}"#,
        )
        .expect("the interchange reads");
        assert!(loose.nodes().iter().any(|node| matches!(
            &node.kind,
            NodeKind::NoiseGradient3D { warp, .. } if warp.frequency.is_none() && warp.amplitude.is_none()
        )));
    }
}

#[cfg(test)]
mod graph_generator_tests {
    use super::{
        graph_compile_error_report, graph_debug_analyze_range,
        graph_measure_microseconds_per_voxel, graph_raycast_sdf_approx, sample_compiled_sdf,
        validate_graph_finite_float, validate_graph_subdivision_size, validate_graph_texture_mode,
        waves_preset_graph, VoxelGeneratorGraphGD,
    };
    use voxel_core::generators::graph::function::{GraphFunction, NoFunctions};
    use voxel_core::generators::graph::{
        lower_everything, CompiledGraph, CompiledScratch, Graph, GraphNode, GraphPort, NodeKind,
        TopoError,
    };

    /// Sphere SDF of radius `radius` centred at the origin, fed by the world
    /// coordinate inputs.
    fn sphere_graph(radius: f32) -> Graph {
        let mut graph = Graph::new();
        let nx = graph.push(NodeKind::InputX);
        let ny = graph.push(NodeKind::InputY);
        let nz = graph.push(NodeKind::InputZ);
        let nr = graph.push(NodeKind::Constant(radius));
        let sphere = graph.push(NodeKind::SdfSphere {
            x: Some(GraphPort::new(nx)),
            y: Some(GraphPort::new(ny)),
            z: Some(GraphPort::new(nz)),
            radius: Some(GraphPort::new(nr)),
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(sphere)),
        });
        graph
    }

    #[test]
    fn generator_graph_compile_report_maps_topology_errors_to_node_ids() {
        // A valid graph reports success through compile(), not the error map.
        assert!(CompiledGraph::compile(&sphere_graph(10.0)).is_ok());

        // Dangling port: node 0 reads from a node that does not exist (id 99).
        let mut dangling = Graph::new();
        dangling.push(NodeKind::Add {
            a: Some(GraphPort::new(99)),
            b: None,
        });
        let error = CompiledGraph::compile(&dangling).unwrap_err();
        assert_eq!(error, TopoError::DanglingPort(99));
        let (node_id, message) = graph_compile_error_report(&error);
        assert_eq!(node_id, 99, "dangling port should blame its node");
        // {id} in the message is the missing *referenced* node, so the text
        // must describe it as referenced-not-existing (node 0 is the node
        // holding the input; 99 is the one that does not exist).
        assert_eq!(message, "an input references node 99, which does not exist");

        // Cycle: nodes 1 and 2 reference each other; no single node is to
        // blame, so the pinned report uses -1.
        let mut cyclic = Graph::new();
        cyclic.add_node(GraphNode::new(
            1,
            NodeKind::Add {
                a: Some(GraphPort::new(2)),
                b: None,
            },
        ));
        cyclic.add_node(GraphNode::new(
            2,
            NodeKind::Add {
                a: Some(GraphPort::new(1)),
                b: None,
            },
        ));
        let error = CompiledGraph::compile(&cyclic).unwrap_err();
        assert_eq!(error, TopoError::Cycle);
        let (node_id, message) = graph_compile_error_report(&error);
        assert_eq!(node_id, -1, "cycle has no single offending node");
        assert!(!message.is_empty());
    }

    #[test]
    fn generator_graph_raycast_sdf_approx_hits_sphere_within_stride() {
        let graph = sphere_graph(10.0);
        // Straight through the sphere centre: the surface is at distance 20.
        let hit = graph_raycast_sdf_approx(&graph, [0.0, 0.0, -30.0], [0.0, 0.0, 30.0], 1.0)
            .expect("valid input");
        let distance = hit.expect("ray through the sphere must hit");
        assert!(
            (distance - 20.0).abs() <= 1.0,
            "hit distance {distance} should be within one stride of 20"
        );

        // Ray starting inside: immediate hit at distance 0.
        let inside = graph_raycast_sdf_approx(&graph, [0.0, 0.0, 0.0], [0.0, 0.0, 30.0], 1.0)
            .expect("valid input")
            .expect("ray starting inside must hit");
        assert_eq!(inside, 0.0);

        // Parallel ray that never enters the sphere: miss → Ok(None).
        let miss = graph_raycast_sdf_approx(&graph, [0.0, 0.0, 30.0], [0.0, 0.0, 60.0], 1.0)
            .expect("valid input");
        assert!(miss.is_none(), "ray outside the sphere must miss");

        // Invalid input: zero stride, zero-length ray, non-finite endpoints.
        assert!(
            graph_raycast_sdf_approx(&graph, [0.0, 0.0, -30.0], [0.0, 0.0, 30.0], 0.0).is_err()
        );
        assert!(
            graph_raycast_sdf_approx(&graph, [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], 1.0).is_err(),
            "zero-length ray must be rejected"
        );
        assert!(
            graph_raycast_sdf_approx(&graph, [f32::NAN, 0.0, -30.0], [0.0, 0.0, 30.0], 1.0)
                .is_err()
        );
    }

    #[test]
    fn generator_graph_debug_analyze_range_returns_constant_interval() {
        // Constant(2) → OutputSdf: the interval is exactly (2, 2) everywhere.
        let mut constant = Graph::new();
        let two = constant.push(NodeKind::Constant(2.0));
        constant.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(two)),
        });
        let (min, max) = graph_debug_analyze_range(&constant, [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
            .expect("constant graph analyses");
        assert_eq!((min, max), (2.0, 2.0));

        // Plane y = 0 straddling a box that crosses zero: min < 0 < max.
        let mut plane = Graph::new();
        let ny = plane.push(NodeKind::InputY);
        let zero = plane.push(NodeKind::Constant(0.0));
        let sdf = plane.push(NodeKind::SdfPlane {
            y: Some(GraphPort::new(ny)),
            height: Some(GraphPort::new(zero)),
        });
        plane.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(sdf)),
        });
        let (min, max) = graph_debug_analyze_range(&plane, [-5.0, -5.0, -5.0], [5.0, 5.0, 5.0])
            .expect("plane graph analyses");
        assert!(min < 0.0, "plane over a straddling box must reach negative");
        assert!(max > 0.0, "plane over a straddling box must reach positive");

        // Non-finite corners are rejected.
        assert!(
            graph_debug_analyze_range(&plane, [f32::INFINITY, 0.0, 0.0], [1.0, 1.0, 1.0]).is_err()
        );
    }

    #[test]
    fn generator_graph_waves_preset_compiles_and_produces_wavy_sdf() {
        let graph = waves_preset_graph();
        let compiled = CompiledGraph::compile(&graph).expect("waves preset compiles");
        let mut scratch = CompiledScratch::new();
        // Preset: sdf = sin(0.1 * x) + cos(0.1 * z).
        let cases = [
            (0.0f32, 0.0f32, 0.0f32),
            (10.0, 0.0, 0.0),
            (0.0, 42.0, 10.0),
            (25.0, -7.0, 40.0),
        ];
        for (x, y, z) in cases {
            let expected = (0.1 * x).sin() + (0.1 * z).cos();
            let actual = sample_compiled_sdf(&compiled, x, y, z, &mut scratch);
            assert!(
                (actual - expected).abs() < 1e-5,
                "sdf at ({x},{y},{z}): {actual} vs {expected}"
            );
        }
        // The output must actually vary along X and Z (it is wavy, not flat),
        // and must be independent of Y.
        let flat = sample_compiled_sdf(&compiled, 0.0, 3.0, 0.0, &mut scratch);
        assert!((sample_compiled_sdf(&compiled, 15.0, 3.0, 0.0, &mut scratch) - flat).abs() > 0.1);
        assert!((sample_compiled_sdf(&compiled, 0.0, 3.0, 15.0, &mut scratch) - flat).abs() > 0.1);
        assert!(
            (sample_compiled_sdf(&compiled, 7.0, 3.0, 9.0, &mut scratch)
                - sample_compiled_sdf(&compiled, 7.0, -8.0, 9.0, &mut scratch))
            .abs()
                < 1e-6
        );
    }

    #[test]
    fn generator_graph_waves_preset_goes_through_the_main_function() {
        // The preset is loaded into the generator's main function, and lowered
        // from there: what it makes is what the first model made.
        let function =
            GraphFunction::from_legacy_graph(&waves_preset_graph()).expect("the preset converts");
        let graph = lower_everything(&function, &NoFunctions).expect("the preset lowers");
        let compiled = CompiledGraph::compile(&graph).expect("waves preset compiles");
        let mut scratch = CompiledScratch::new();
        for (x, y, z) in [
            (0.0f32, 0.0f32, 0.0f32),
            (10.0, 0.0, 0.0),
            (0.0, 42.0, 10.0),
            (25.0, -7.0, 40.0),
        ] {
            let expected = (0.1 * x).sin() + (0.1 * z).cos();
            let actual = sample_compiled_sdf(&compiled, x, y, z, &mut scratch);
            assert!(
                (actual - expected).abs() < 1e-5,
                "sdf at ({x},{y},{z}): {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn generator_graph_texture_mode_constants_match_pinned_values() {
        assert_eq!(VoxelGeneratorGraphGD::TEXTURE_MODE_MIXEL4, 0);
        assert_eq!(VoxelGeneratorGraphGD::TEXTURE_MODE_SINGLE, 1);
        // The texture-mode validator accepts exactly those two values.
        assert_eq!(validate_graph_texture_mode(0), Ok(0));
        assert_eq!(validate_graph_texture_mode(1), Ok(1));
        assert!(validate_graph_texture_mode(2).is_err());
        assert!(validate_graph_texture_mode(-1).is_err());
    }

    #[test]
    fn generator_graph_property_round_trips() {
        // subdivision_size: powers of two >= 2 pass, everything else fails.
        for valid in [2_i64, 4, 8, 16, 32, 64] {
            assert_eq!(validate_graph_subdivision_size(valid), Ok(valid));
        }
        for invalid in [0_i64, 1, 3, 5, 12, -8] {
            assert!(
                validate_graph_subdivision_size(invalid).is_err(),
                "{invalid} must be rejected"
            );
        }
        // sdf_clip_threshold: any finite real.
        assert_eq!(validate_graph_finite_float(1.5), Ok(1.5));
        assert_eq!(validate_graph_finite_float(-3.0), Ok(-3.0));
        assert!(validate_graph_finite_float(f32::NAN).is_err());
        assert!(validate_graph_finite_float(f32::INFINITY).is_err());

        // The timing helper returns a positive value for a usable graph and
        // -1.0 for one without an SDF output.
        let waves = waves_preset_graph();
        let slice_mode = graph_measure_microseconds_per_voxel(&waves, false);
        assert!(
            slice_mode >= 0.0 && slice_mode.is_finite(),
            "slice timing should be a finite non-negative float, got {slice_mode}"
        );
        let singular_mode = graph_measure_microseconds_per_voxel(&waves, true);
        assert!(
            singular_mode >= 0.0 && singular_mode.is_finite(),
            "singular timing should be a finite non-negative float, got {singular_mode}"
        );
        let mut no_output = Graph::new();
        no_output.push(NodeKind::InputX);
        assert_eq!(
            graph_measure_microseconds_per_voxel(&no_output, false),
            -1.0
        );
        assert_eq!(graph_measure_microseconds_per_voxel(&no_output, true), -1.0);
    }
}
