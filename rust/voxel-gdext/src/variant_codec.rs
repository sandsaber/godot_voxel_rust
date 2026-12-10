//! Converts Godot Variants to and from the engine-independent
//! [`MetadataValue`] voxel-core stores as metadata.
//!
//! gdext 0.5 does not expose the engine's `var_to_bytes`, so this is a plain
//! type mapping over the port's own byte format. Only values are accepted:
//! objects, callables, signals, RIDs and other engine handles cannot be stored
//! as data.

use godot::prelude::*;
use voxel_core::storage::MetadataValue;

/// Encode a script value into its metadata blob. Returns `None` for values
/// that have no data representation.
pub(crate) fn encode_variant(value: &Variant) -> Option<Vec<u8>> {
    variant_to_value(value)?.to_bytes()
}

/// Decode a metadata blob into a script value. Returns `None` when the blob is
/// malformed.
pub(crate) fn decode_variant(bytes: &[u8]) -> Option<Variant> {
    MetadataValue::decode(bytes).map(|value| value_to_variant(&value))
}

/// Convert a script value into storable metadata data. Returns `None` for
/// values with no data representation.
pub(crate) fn variant_to_value(value: &Variant) -> Option<MetadataValue> {
    use MetadataValue as M;
    // Each conversion is exact: a Variant converts to at most one of these.
    if value.is_nil() {
        return Some(M::Nil);
    }
    macro_rules! try_conv {
        ($($ty:ty => |$v:ident| $body:expr),* $(,)?) => {
            $(
                if let Ok($v) = value.try_to::<$ty>() {
                    return Some($body);
                }
            )*
        };
    }
    try_conv!(
        bool => |v| M::Bool(v),
        i64 => |v| M::Int(v),
        f64 => |v| M::Float(v),
        GString => |v| M::Text(v.to_string()),
        StringName => |v| M::StringName(v.to_string()),
        NodePath => |v| M::NodePath(v.to_string()),
        Vector2 => |v| M::Vector2([v.x, v.y]),
        Vector2i => |v| M::Vector2i([v.x, v.y]),
        Vector3 => |v| M::Vector3([v.x, v.y, v.z]),
        Vector3i => |v| M::Vector3i([v.x, v.y, v.z]),
        Vector4 => |v| M::Vector4([v.x, v.y, v.z, v.w]),
        Vector4i => |v| M::Vector4i([v.x, v.y, v.z, v.w]),
        Color => |v| M::Color([v.r, v.g, v.b, v.a]),
        Rect2 => |v| M::Rect2([v.position.x, v.position.y, v.size.x, v.size.y]),
    );
    if let Ok(array) = value.try_to::<VarArray>() {
        let mut items = Vec::with_capacity(array.len());
        for item in array.iter_shared() {
            items.push(variant_to_value(&item)?);
        }
        return Some(M::Array(items));
    }
    if let Ok(dictionary) = value.try_to::<Dictionary<Variant, Variant>>() {
        let mut pairs = Vec::with_capacity(dictionary.len());
        for (key, item) in dictionary.iter_shared() {
            pairs.push((variant_to_value(&key)?, variant_to_value(&item)?));
        }
        return Some(M::Dictionary(pairs));
    }
    None
}

/// Convert metadata data back into a script value.
pub(crate) fn value_to_variant(value: &MetadataValue) -> Variant {
    use MetadataValue as M;
    match value {
        M::Nil => Variant::nil(),
        M::Bool(v) => v.to_variant(),
        M::Int(v) => v.to_variant(),
        M::Float(v) => v.to_variant(),
        M::Text(v) => GString::from(v).to_variant(),
        M::StringName(v) => StringName::from(v).to_variant(),
        M::NodePath(v) => NodePath::from(v).to_variant(),
        M::Vector2([x, y]) => Vector2::new(*x, *y).to_variant(),
        M::Vector2i([x, y]) => Vector2i::new(*x, *y).to_variant(),
        M::Vector3([x, y, z]) => Vector3::new(*x, *y, *z).to_variant(),
        M::Vector3i([x, y, z]) => Vector3i::new(*x, *y, *z).to_variant(),
        M::Vector4([x, y, z, w]) => Vector4::new(*x, *y, *z, *w).to_variant(),
        M::Vector4i([x, y, z, w]) => Vector4i::new(*x, *y, *z, *w).to_variant(),
        M::Color([r, g, b, a]) => Color::from_rgba(*r, *g, *b, *a).to_variant(),
        M::Rect2([x, y, w, h]) => {
            Rect2::new(Vector2::new(*x, *y), Vector2::new(*w, *h)).to_variant()
        }
        M::Array(items) => {
            let mut array = VarArray::new();
            for item in items {
                array.push(&value_to_variant(item));
            }
            array.to_variant()
        }
        M::Dictionary(pairs) => {
            let mut dictionary = Dictionary::new();
            for (key, item) in pairs {
                dictionary.set(&value_to_variant(key), &value_to_variant(item));
            }
            dictionary.to_variant()
        }
    }
}
