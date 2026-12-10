//! Engine-independent metadata values and their byte format.
//!
//! Block and voxel metadata are stored as opaque byte blobs in
//! [`super::voxel_buffer`]. This module defines the portable value model a host
//! engine converts its script values into before storing them, and the
//! self-describing format used to serialize that model. The format belongs to
//! this port: it is not the Godot engine's binary Variant format.

/// Deepest container nesting an encoded value may have. A decoded blob is only
/// trusted up to the same depth, so corrupt or hostile data cannot drive the
/// recursive decoder into unbounded stack use.
pub const MAX_DEPTH: usize = 128;

/// A metadata value that can cross the engine boundary as plain data.
///
/// Mirrors the subset of script value types that make sense as saved data.
/// Object handles, callables and signals have no representation here.
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    Nil,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
    StringName(String),
    NodePath(String),
    Vector2([f32; 2]),
    Vector2i([i32; 2]),
    Vector3([f32; 3]),
    Vector3i([i32; 3]),
    Vector4([f32; 4]),
    Vector4i([i32; 4]),
    Color([f32; 4]),
    Rect2([f32; 4]),
    Array(Vec<MetadataValue>),
    Dictionary(Vec<(MetadataValue, MetadataValue)>),
}

/// Value type tag at the start of every encoded value.
#[repr(u8)]
enum Tag {
    Nil = 0,
    Bool = 1,
    Int = 2,
    Float = 3,
    Text = 4,
    StringName = 5,
    NodePath = 6,
    Vector2 = 7,
    Vector2i = 8,
    Vector3 = 9,
    Vector3i = 10,
    Vector4 = 11,
    Vector4i = 12,
    Color = 13,
    Rect2 = 14,
    Array = 15,
    Dictionary = 16,
}

impl MetadataValue {
    /// Serialize this value to its byte blob. Returns `None` when nesting is
    /// deeper than [`MAX_DEPTH`].
    pub fn to_bytes(&self) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        self.encode(&mut out, 0).then_some(out)
    }

    /// Decode a blob produced by [`MetadataValue::to_bytes`]. Returns `None`
    /// when the blob is malformed, uses an unknown tag, nests too deep or has
    /// trailing bytes.
    pub fn decode(bytes: &[u8]) -> Option<MetadataValue> {
        let mut reader = Reader { bytes, position: 0 };
        let value = reader.read_value(0)?;
        reader.at_end().then_some(value)
    }

    fn encode(&self, out: &mut Vec<u8>, depth: usize) -> bool {
        if depth > MAX_DEPTH {
            return false;
        }
        // Writes the tag, then lets the arm write the payload and report success.
        macro_rules! tagged {
            ($tag:ident, $payload:expr) => {{
                out.push(Tag::$tag as u8);
                $payload;
                true
            }};
        }
        match self {
            MetadataValue::Nil => tagged!(Nil, {}),
            MetadataValue::Bool(v) => tagged!(Bool, out.push(u8::from(*v))),
            MetadataValue::Int(v) => tagged!(Int, out.extend_from_slice(&v.to_le_bytes())),
            MetadataValue::Float(v) => tagged!(Float, out.extend_from_slice(&v.to_le_bytes())),
            MetadataValue::Text(v) => tagged!(Text, push_str(v, out)),
            MetadataValue::StringName(v) => tagged!(StringName, push_str(v, out)),
            MetadataValue::NodePath(v) => tagged!(NodePath, push_str(v, out)),
            MetadataValue::Vector2(v) => tagged!(Vector2, push_f32s(v, out)),
            MetadataValue::Vector2i(v) => tagged!(Vector2i, push_i32s(v, out)),
            MetadataValue::Vector3(v) => tagged!(Vector3, push_f32s(v, out)),
            MetadataValue::Vector3i(v) => tagged!(Vector3i, push_i32s(v, out)),
            MetadataValue::Vector4(v) => tagged!(Vector4, push_f32s(v, out)),
            MetadataValue::Vector4i(v) => tagged!(Vector4i, push_i32s(v, out)),
            MetadataValue::Color(v) => tagged!(Color, push_f32s(v, out)),
            MetadataValue::Rect2(v) => tagged!(Rect2, push_f32s(v, out)),
            MetadataValue::Array(items) => {
                out.push(Tag::Array as u8);
                if !push_len(items.len(), out) {
                    return false;
                }
                items.iter().all(|item| item.encode(out, depth + 1))
            }
            MetadataValue::Dictionary(pairs) => {
                // Pairs are written sorted by their encoded key, so two
                // dictionaries built in different orders share one blob.
                let mut encoded: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(pairs.len());
                for (key, item) in pairs {
                    let mut key_bytes = Vec::new();
                    let mut item_bytes = Vec::new();
                    if !key.encode(&mut key_bytes, depth + 1)
                        || !item.encode(&mut item_bytes, depth + 1)
                    {
                        return false;
                    }
                    encoded.push((key_bytes, item_bytes));
                }
                encoded.sort_by(|a, b| a.0.cmp(&b.0));
                out.push(Tag::Dictionary as u8);
                if !push_len(encoded.len(), out) {
                    return false;
                }
                for (key_bytes, item_bytes) in encoded {
                    out.extend_from_slice(&key_bytes);
                    out.extend_from_slice(&item_bytes);
                }
                true
            }
        }
    }
}

fn push_str(text: &str, out: &mut Vec<u8>) {
    push_len(text.len(), out);
    out.extend_from_slice(text.as_bytes());
}

fn push_f32s(values: &[f32], out: &mut Vec<u8>) {
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

fn push_i32s(values: &[i32], out: &mut Vec<u8>) {
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

/// Lengths are `u32`; longer content cannot be encoded.
fn push_len(len: usize, out: &mut Vec<u8>) -> bool {
    match u32::try_from(len) {
        Ok(len) => {
            out.extend_from_slice(&len.to_le_bytes());
            true
        }
        Err(_) => false,
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl Reader<'_> {
    fn take(&mut self, count: usize) -> Option<&[u8]> {
        let end = self.position.checked_add(count)?;
        let slice = self.bytes.get(self.position..end)?;
        self.position = end;
        Some(slice)
    }

    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn i32(&mut self) -> Option<i32> {
        Some(i32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn f32(&mut self) -> Option<f32> {
        Some(f32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn f32s<const N: usize>(&mut self) -> Option<[f32; N]> {
        let mut values = [0.0; N];
        for value in &mut values {
            *value = self.f32()?;
        }
        Some(values)
    }

    fn i32s<const N: usize>(&mut self) -> Option<[i32; N]> {
        let mut values = [0; N];
        for value in &mut values {
            *value = self.i32()?;
        }
        Some(values)
    }

    fn len(&mut self) -> Option<usize> {
        let len = u32::from_le_bytes(self.take(4)?.try_into().ok()?);
        // Refuse lengths that cannot fit in what is left: at least one byte
        // per element keeps a corrupt blob from reserving gigabytes.
        let len = usize::try_from(len).ok()?;
        (len <= self.bytes.len() - self.position).then_some(len)
    }

    fn string(&mut self) -> Option<String> {
        let len = self.len()?;
        String::from_utf8(self.take(len)?.to_vec()).ok()
    }

    fn at_end(&self) -> bool {
        self.position == self.bytes.len()
    }

    fn read_value(&mut self, depth: usize) -> Option<MetadataValue> {
        if depth > MAX_DEPTH {
            return None;
        }
        Some(match self.u8()? {
            tag if tag == Tag::Nil as u8 => MetadataValue::Nil,
            tag if tag == Tag::Bool as u8 => MetadataValue::Bool(self.u8()? != 0),
            tag if tag == Tag::Int as u8 => {
                MetadataValue::Int(i64::from_le_bytes(self.take(8)?.try_into().ok()?))
            }
            tag if tag == Tag::Float as u8 => {
                MetadataValue::Float(f64::from_le_bytes(self.take(8)?.try_into().ok()?))
            }
            tag if tag == Tag::Text as u8 => MetadataValue::Text(self.string()?),
            tag if tag == Tag::StringName as u8 => MetadataValue::StringName(self.string()?),
            tag if tag == Tag::NodePath as u8 => MetadataValue::NodePath(self.string()?),
            tag if tag == Tag::Vector2 as u8 => MetadataValue::Vector2(self.f32s()?),
            tag if tag == Tag::Vector2i as u8 => MetadataValue::Vector2i(self.i32s()?),
            tag if tag == Tag::Vector3 as u8 => MetadataValue::Vector3(self.f32s()?),
            tag if tag == Tag::Vector3i as u8 => MetadataValue::Vector3i(self.i32s()?),
            tag if tag == Tag::Vector4 as u8 => MetadataValue::Vector4(self.f32s()?),
            tag if tag == Tag::Vector4i as u8 => MetadataValue::Vector4i(self.i32s()?),
            tag if tag == Tag::Color as u8 => MetadataValue::Color(self.f32s()?),
            tag if tag == Tag::Rect2 as u8 => MetadataValue::Rect2(self.f32s()?),
            tag if tag == Tag::Array as u8 => {
                let len = self.len()?;
                let mut items = Vec::with_capacity(len);
                for _ in 0..len {
                    items.push(self.read_value(depth + 1)?);
                }
                MetadataValue::Array(items)
            }
            tag if tag == Tag::Dictionary as u8 => {
                let len = self.len()?;
                // Every pair needs at least its two tags.
                if len > (self.bytes.len() - self.position) / 2 {
                    return None;
                }
                let mut pairs = Vec::with_capacity(len);
                for _ in 0..len {
                    let key = self.read_value(depth + 1)?;
                    let item = self.read_value(depth + 1)?;
                    pairs.push((key, item));
                }
                MetadataValue::Dictionary(pairs)
            }
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blob(bytes: &[u8]) -> Vec<u8> {
        bytes.to_vec()
    }

    #[test]
    fn decodes_scalars_from_the_documented_layout() {
        assert_eq!(MetadataValue::decode(&blob(&[0])), Some(MetadataValue::Nil));
        assert_eq!(
            MetadataValue::decode(&blob(&[1, 1])),
            Some(MetadataValue::Bool(true))
        );
        assert_eq!(
            MetadataValue::decode(&blob(&[2, 1, 0, 0, 0, 0, 0, 0, 0])),
            Some(MetadataValue::Int(1))
        );
        assert_eq!(
            MetadataValue::decode(&blob(&[4, 2, 0, 0, 0, b'h', b'i'])),
            Some(MetadataValue::Text("hi".to_string()))
        );
        assert_eq!(
            MetadataValue::decode(&blob(&[10, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0])),
            Some(MetadataValue::Vector3i([1, 2, 3]))
        );
    }

    #[test]
    fn decodes_nested_containers() {
        // [1, "a"] as an Array of two elements.
        let array = blob(&[
            15, 2, 0, 0, 0, //
            2, 1, 0, 0, 0, 0, 0, 0, 0, //
            4, 1, 0, 0, 0, b'a',
        ]);
        assert_eq!(
            MetadataValue::decode(&array),
            Some(MetadataValue::Array(vec![
                MetadataValue::Int(1),
                MetadataValue::Text("a".to_string()),
            ]))
        );
        // {"k": true}
        let dictionary = blob(&[
            16, 1, 0, 0, 0, //
            4, 1, 0, 0, 0, b'k', //
            1, 1,
        ]);
        assert_eq!(
            MetadataValue::decode(&dictionary),
            Some(MetadataValue::Dictionary(vec![(
                MetadataValue::Text("k".to_string()),
                MetadataValue::Bool(true),
            )]))
        );
    }

    #[test]
    fn every_variant_round_trips() {
        let values = vec![
            MetadataValue::Nil,
            MetadataValue::Bool(false),
            MetadataValue::Int(i64::MIN),
            MetadataValue::Int(i64::MAX),
            MetadataValue::Float(-2.5),
            MetadataValue::Text("voxel".to_string()),
            MetadataValue::StringName("wood".to_string()),
            MetadataValue::NodePath("/root/A/B".to_string()),
            MetadataValue::Vector2([1.0, 2.0]),
            MetadataValue::Vector2i([-1, 2]),
            MetadataValue::Vector3([1.0, 2.0, 3.0]),
            MetadataValue::Vector3i([-1, -2, 4]),
            MetadataValue::Vector4([1.0, 2.0, 3.0, 4.0]),
            MetadataValue::Vector4i([1, 2, 3, 4]),
            MetadataValue::Color([0.25, 0.5, 0.75, 1.0]),
            MetadataValue::Rect2([0.0, 0.0, 8.0, 4.0]),
            MetadataValue::Array(vec![
                MetadataValue::Int(7),
                MetadataValue::Array(vec![MetadataValue::Nil]),
            ]),
            MetadataValue::Dictionary(vec![(
                MetadataValue::Int(3),
                MetadataValue::Dictionary(vec![]),
            )]),
        ];
        for value in &values {
            let bytes = value.to_bytes().expect("shallow value encodes");
            assert_eq!(MetadataValue::decode(&bytes), Some(value.clone()));
        }
    }

    #[test]
    fn dictionary_blobs_ignore_insertion_order() {
        let a = (MetadataValue::Text("a".to_string()), MetadataValue::Int(1));
        let b = (MetadataValue::Text("b".to_string()), MetadataValue::Int(2));
        let forward = MetadataValue::Dictionary(vec![a.clone(), b.clone()]);
        let backward = MetadataValue::Dictionary(vec![b, a]);
        assert_eq!(forward.to_bytes(), backward.to_bytes());
    }

    #[test]
    fn rejects_malformed_and_unknown_blobs() {
        assert!(MetadataValue::decode(&[]).is_none(), "empty");
        assert!(MetadataValue::decode(&[17]).is_none(), "unknown tag");
        assert!(
            MetadataValue::decode(&[2, 1, 0]).is_none(),
            "truncated integer"
        );
        assert!(
            MetadataValue::decode(&[4, 9, 0, 0, 0, b'a']).is_none(),
            "length past the end"
        );
        assert!(
            MetadataValue::decode(&[15, 0xff, 0xff, 0xff, 0xff]).is_none(),
            "huge array length"
        );
        assert!(MetadataValue::decode(&[0, 0]).is_none(), "trailing bytes");
        assert!(
            MetadataValue::decode(&[4, 1, 0, 0, 0, 0xff]).is_none(),
            "invalid UTF-8"
        );
        assert!(
            MetadataValue::decode(&[15, 2, 0, 0, 0, 0]).is_none(),
            "array shorter than its length"
        );
        assert!(
            MetadataValue::decode(&[16, 9, 0, 0, 0, 0, 0]).is_none(),
            "dictionary longer than its bytes"
        );
        assert!(
            MetadataValue::decode(&[16, 1, 0, 0, 0, 0]).is_none(),
            "dictionary pair missing its value"
        );
        assert_eq!(
            MetadataValue::decode(&[16, 1, 0, 0, 0, 0, 0]),
            Some(MetadataValue::Dictionary(vec![(
                MetadataValue::Nil,
                MetadataValue::Nil
            )])),
            "a pair of nils is a valid entry"
        );
    }

    #[test]
    fn nesting_is_bounded_on_both_sides() {
        fn nested(depth: usize) -> MetadataValue {
            let mut value = MetadataValue::Nil;
            for _ in 0..depth {
                value = MetadataValue::Array(vec![value]);
            }
            value
        }
        let limit = nested(MAX_DEPTH);
        let bytes = limit.to_bytes().expect("the limit itself is allowed");
        assert_eq!(MetadataValue::decode(&bytes), Some(limit));
        assert!(
            nested(MAX_DEPTH + 1).to_bytes().is_none(),
            "deeper than the limit does not encode"
        );
        // The same shape built by hand must be refused on the way back in:
        // one single-element array per level, then the nil leaf.
        let mut hostile = Vec::new();
        for _ in 0..(MAX_DEPTH + 2) {
            hostile.push(Tag::Array as u8);
            hostile.extend_from_slice(&1u32.to_le_bytes());
        }
        hostile.push(Tag::Nil as u8);
        assert!(MetadataValue::decode(&hostile).is_none());
    }
}
