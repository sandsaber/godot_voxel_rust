//! Blocky types: the attributes a type has, the variants they make, and the
//! id map that tells which model index is "that type, with these attribute
//! values". Ported from `meshers/blocky/types` (upstream 44ef4bf1). The Godot
//! resources are in the binding; this is the logic they share.

use std::fmt;

use crate::math::ortho_basis::{
    get_index_from_ortho_basis, OrthoBasis, ORTHOGONAL_BASIS_COUNT,
    ORTHOGONAL_BASIS_IDENTITY_INDEX, ORTHO_BASES, ROTATION_NAMES,
};
use crate::math::Vector3f;

use super::baked_library::{BakedLibrary, BakedModel, MAX_MODELS};

/// Attributes a type may hold at most. `VoxelBlockyType.MAX_ATTRIBUTES`.
pub const MAX_ATTRIBUTES: usize = 4;
/// Variants a type may have at most. `VoxelBlockyType.MAX_EDITING_VARIANTS`.
pub const MAX_VARIANTS: usize = 256;
/// Types a library may hold at most. `VoxelBlockyTypeLibrary.MAX_TYPES`.
pub const MAX_TYPES: usize = 65536;
/// Distinct values an attribute may hold at most. `VoxelBlockyAttribute.MAX_VALUES`.
pub const MAX_VALUES: i32 = 256;

/// The name of the type that is no block. A voxel nobody wrote into holds
/// model index 0, which a type library keeps for this type.
pub const AIR_TYPE_NAME: &str = "air";

/// Why a type library could not be built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypeError {
    /// The attributes of a type make more variants than a type may have.
    TooManyVariants,
    /// A type library may not hold more models than [`MAX_MODELS`].
    TooManyModels,
}

impl fmt::Display for TypeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyVariants => write!(
                f,
                "too many attribute combinations: a type may have at most {MAX_VARIANTS} variants"
            ),
            Self::TooManyModels => write!(f, "a type library may hold at most {MAX_MODELS} models"),
        }
    }
}

impl std::error::Error for TypeError {}

/// One attribute of a type, as baking and lookups see it. Each Godot
/// attribute class describes itself with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attribute {
    /// What a variant key and the id map call the attribute.
    pub name: String,
    /// Name of each value: an attribute has as many values as names.
    pub value_names: Vec<String>,
    /// The value of a voxel whose writer named none.
    pub default_value: u8,
    /// Whether the values are orientations of one another. Such a type gets
    /// the variants without a model of their own by turning its model.
    pub is_rotation: bool,
    /// The values that make a variant of their own.
    pub used_values: Vec<u8>,
    /// The orthogonal rotation each value means.
    pub ortho_rotations: Vec<usize>,
}

/// Values of `VoxelBlockyAttributeAxis`: the axis a block lies along.
pub mod axis {
    pub const X: u8 = 0;
    pub const Y: u8 = 1;
    pub const Z: u8 = 2;
}

/// Values of `VoxelBlockyAttributeDirection`: the way a block faces.
pub mod direction {
    pub const NEGATIVE_X: u8 = 0;
    pub const POSITIVE_X: u8 = 1;
    pub const NEGATIVE_Y: u8 = 2;
    pub const POSITIVE_Y: u8 = 3;
    pub const NEGATIVE_Z: u8 = 4;
    pub const POSITIVE_Z: u8 = 5;

    /// The unit vector a direction points along.
    pub fn vector(value: u8) -> [i32; 3] {
        const VECTORS: [[i32; 3]; 6] = [
            [-1, 0, 0],
            [1, 0, 0],
            [0, -1, 0],
            [0, 1, 0],
            [0, 0, -1],
            [0, 0, 1],
        ];
        VECTORS[value as usize]
    }
}

/// The identity basis turned `steps` times by 90° about Y.
fn turned_y(steps: u32) -> OrthoBasis {
    let mut basis = OrthoBasis::default();
    for _ in 0..steps % 4 {
        basis.rotate_y_90_ccw();
    }
    basis
}

/// The identity basis turned by 90° about X, counter-clockwise or not.
fn turned_x(counterclockwise: bool) -> OrthoBasis {
    let mut basis = OrthoBasis::default();
    if counterclockwise {
        basis.rotate_x_90_ccw();
    } else {
        basis.rotate_x_90_cw();
    }
    basis
}

fn index_of(basis: &OrthoBasis) -> usize {
    get_index_from_ortho_basis(basis).unwrap_or(ORTHOGONAL_BASIS_IDENTITY_INDEX)
}

impl Attribute {
    /// The attribute of a `VoxelBlockyAttributeAxis`, with Y among its values
    /// unless `horizontal_only`.
    pub fn axis(horizontal_only: bool) -> Self {
        let mut used_values = vec![axis::X];
        if !horizontal_only {
            used_values.push(axis::Y);
        }
        used_values.push(axis::Z);
        Self {
            name: "axis".to_string(),
            value_names: ["x", "y", "z"]
                .iter()
                .map(|name| (*name).to_string())
                .collect(),
            default_value: axis::Z,
            is_rotation: true,
            used_values,
            ortho_rotations: [turned_y(1), turned_x(true), turned_y(0)]
                .iter()
                .map(index_of)
                .collect(),
        }
    }

    /// The attribute of a `VoxelBlockyAttributeRotation`: any of the 24
    /// orthogonal rotations, or only those that keep "up" up.
    pub fn rotation(horizontal_roll_enabled: bool) -> Self {
        let used_values = (0..ORTHOGONAL_BASIS_COUNT as u8)
            .filter(|&index| {
                horizontal_roll_enabled || {
                    let basis = &ORTHO_BASES[index as usize];
                    basis.y == crate::math::Vector3i::new(0, 1, 0) || basis.z.y != 0
                }
            })
            .collect();
        Self {
            name: "rotation".to_string(),
            value_names: ROTATION_NAMES
                .iter()
                .map(|name| (*name).to_string())
                .collect(),
            default_value: 0,
            is_rotation: true,
            used_values,
            ortho_rotations: (0..ORTHOGONAL_BASIS_COUNT).collect(),
        }
    }

    /// The attribute of a `VoxelBlockyAttributeDirection`, with the two
    /// vertical directions among its values unless `horizontal_only`.
    pub fn direction(horizontal_only: bool) -> Self {
        let mut used_values = vec![direction::NEGATIVE_X, direction::POSITIVE_X];
        if !horizontal_only {
            used_values.push(direction::NEGATIVE_Y);
            used_values.push(direction::POSITIVE_Y);
        }
        used_values.push(direction::NEGATIVE_Z);
        used_values.push(direction::POSITIVE_Z);
        Self {
            name: "direction".to_string(),
            value_names: ["-x", "+x", "-y", "+y", "-z", "+z"]
                .iter()
                .map(|name| (*name).to_string())
                .collect(),
            default_value: direction::NEGATIVE_Z,
            is_rotation: true,
            used_values,
            ortho_rotations: [
                turned_y(1),
                turned_y(3),
                turned_x(false),
                turned_x(true),
                turned_y(0),
                turned_y(2),
            ]
            .iter()
            .map(index_of)
            .collect(),
        }
    }

    /// The attribute of a `VoxelBlockyAttributeCustom`: `value_count` values
    /// (at least 2, as upstream clamps it), of which `value_names` names
    /// the first ones.
    pub fn custom(
        name: &str,
        value_count: i32,
        default_value: i32,
        value_names: Vec<String>,
    ) -> Self {
        let count = value_count.clamp(2, MAX_VALUES) as usize;
        let mut value_names = value_names;
        value_names.resize(count, String::new());
        Self {
            name: name.to_string(),
            value_names,
            default_value: default_value.clamp(0, MAX_VALUES - 1) as u8,
            is_rotation: false,
            used_values: (0..count).map(|value| value as u8).collect(),
            ortho_rotations: vec![ORTHOGONAL_BASIS_IDENTITY_INDEX; count],
        }
    }

    /// How many values the attribute has.
    pub fn value_count(&self) -> usize {
        self.value_names.len()
    }

    /// The value called `name`, when it has one.
    pub fn value_from_name(&self, name: &str) -> Option<u8> {
        self.value_names
            .iter()
            .position(|value_name| value_name == name)
            .and_then(|value| u8::try_from(value).ok())
    }

    /// The orthogonal rotation `value` means: the identity when it means none.
    pub fn ortho_rotation_from_value(&self, value: u8) -> usize {
        self.ortho_rotations
            .get(value as usize)
            .copied()
            .unwrap_or(ORTHOGONAL_BASIS_IDENTITY_INDEX)
    }

    /// The rotation turning the model of the default value into the model of
    /// `value`. Matches upstream `get_baking_rotation_ortho_basis`.
    pub fn rotation_from_default(&self, value: u8) -> OrthoBasis {
        let source = ORTHO_BASES[self.ortho_rotation_from_value(self.default_value)];
        let destination = ORTHO_BASES[self.ortho_rotation_from_value(value)];
        source.inverted().mul(destination)
    }
}

/// The axis of the longest component of `v`. A tie goes to the later axis: Y
/// over X, Z over both, so a zero vector is along Z. Matches upstream
/// `get_longest_axis`.
pub fn longest_axis(v: Vector3f) -> usize {
    let (x, y, z) = (v.x.abs(), v.y.abs(), v.z.abs());
    if x > y {
        if x > z {
            0
        } else {
            2
        }
    } else if y > z {
        1
    } else {
        2
    }
}

/// The value a lookup gives an attribute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AttributeValue<'a> {
    /// The name of the value, which the attribute must have.
    Name(String),
    /// The value itself; it cannot be negative.
    Number(i64),
    /// False is 0, true is 1.
    Boolean(bool),
    /// Anything else, named by its type for the error.
    Other(&'a str),
}

/// The value of `value` for `attribute`, as upstream `parse_attribute_value`
/// reads it. A name is refused when the attribute has none such.
pub fn parse_attribute_value(
    value: AttributeValue<'_>,
    attribute: Option<&Attribute>,
) -> Result<u8, String> {
    match value {
        AttributeValue::Name(name) => attribute
            .and_then(|attribute| attribute.value_from_name(&name))
            .ok_or_else(|| format!("no value named `{name}`")),
        AttributeValue::Number(number) => u8::try_from(number).map_err(|_| {
            format!(
                "an attribute value is a number from 0 to {}, not {number}",
                MAX_VALUES - 1
            )
        }),
        AttributeValue::Boolean(boolean) => Ok(u8::from(boolean)),
        AttributeValue::Other(type_name) => Err(format!(
            "an attribute value is a name, a number or a boolean, not a {type_name}"
        )),
    }
}

/// The attributes of a type as baking sees them: each name once (the first
/// one kept), in order of name. Matches `gather_and_sort_attributes`.
pub fn gather_attributes(attributes: &[Attribute]) -> Vec<Attribute> {
    let mut gathered: Vec<Attribute> = Vec::with_capacity(attributes.len());
    for attribute in attributes {
        if gathered.iter().all(|kept| kept.name != attribute.name) {
            gathered.push(attribute.clone());
        }
    }
    gathered.sort_by(|a, b| a.name.cmp(&b.name));
    gathered
}

/// The values of a type's attributes that pick one of its variants, in order
/// of attribute name. Matches `VoxelBlockyType::VariantKey`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct VariantKey(Vec<(String, u8)>);

impl VariantKey {
    /// The key of `pairs`, whatever their order. A name given twice is kept
    /// once, as the last one.
    pub fn from_pairs(pairs: impl IntoIterator<Item = (String, u8)>) -> Self {
        let mut pairs: Vec<(String, u8)> = pairs.into_iter().collect();
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        pairs.dedup_by(|a, b| a.0 == b.0);
        Self(pairs)
    }

    /// The key of one attribute.
    pub fn one(name: &str, value: u8) -> Self {
        Self(vec![(name.to_string(), value)])
    }

    /// The value of the attribute `name`, when the key names it.
    pub fn get(&self, name: &str) -> Option<u8> {
        self.0
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, value)| *value)
    }

    /// Whether the key names no attribute.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The attribute names and values of the key, in order of name.
    pub fn pairs(&self) -> &[(String, u8)] {
        &self.0
    }

    /// The key with attribute `name` set to `value`.
    pub fn with(&self, name: &str, value: u8) -> Self {
        Self::from_pairs(
            self.0
                .iter()
                .filter(|(n, _)| n != name)
                .cloned()
                .chain(std::iter::once((name.to_string(), value))),
        )
    }

    /// `name=value` joined with commas. Matches `VariantKey::to_string`.
    pub fn to_text(&self) -> String {
        self.0
            .iter()
            .map(|(name, value)| format!("{name}={value}"))
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// The variants a type has: every combination of the values its attributes
/// use, the first attribute (by name) varying fastest. A rotation attribute
/// contributes only its default value unless `include_rotations`.
pub fn generate_keys(
    attributes: &[Attribute],
    include_rotations: bool,
) -> Result<Vec<VariantKey>, TypeError> {
    let sorted = gather_attributes(attributes);
    let used: Vec<Vec<u8>> = sorted
        .iter()
        .map(|attribute| {
            if (!include_rotations && attribute.is_rotation) || attribute.used_values.is_empty() {
                vec![attribute.default_value]
            } else {
                attribute.used_values.clone()
            }
        })
        .collect();
    let mut count = 1usize;
    for values in &used {
        count = count.saturating_mul(values.len());
        if count >= MAX_VARIANTS {
            return Err(TypeError::TooManyVariants);
        }
    }
    let mut odometer = vec![0usize; sorted.len()];
    let mut keys = Vec::with_capacity(count);
    for _ in 0..count {
        keys.push(VariantKey(
            sorted
                .iter()
                .zip(&used)
                .zip(&odometer)
                .map(|((attribute, values), &digit)| (attribute.name.clone(), values[digit]))
                .collect(),
        ));
        for (digit, values) in odometer.iter_mut().zip(&used) {
            *digit += 1;
            if *digit < values.len() {
                break;
            }
            *digit = 0;
        }
    }
    Ok(keys)
}

/// A slot of the id map: which type, with which attribute values, a model
/// index is. A slot with no type name is free. Matches `VoxelID`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct VoxelId {
    pub type_name: String,
    pub variant: VariantKey,
}

impl VoxelId {
    /// The id of a type without attributes.
    pub fn of_type(type_name: &str) -> Self {
        Self {
            type_name: type_name.to_string(),
            variant: VariantKey::default(),
        }
    }

    /// Whether the slot is free.
    pub fn is_free(&self) -> bool {
        self.type_name.is_empty()
    }

    /// `stone`, or `stone[axis=2,rotation=5]`. Matches `VoxelID::to_string`.
    pub fn to_text(&self) -> String {
        if self.variant.is_empty() {
            self.type_name.clone()
        } else {
            format!("{}[{}]", self.type_name, self.variant.to_text())
        }
    }
}

/// One word of a line of the id map.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Token {
    Name(String),
    Integer(u32),
    Boolean(bool),
    OpenBracket,
    CloseBracket,
    Comma,
    Equals,
}

fn is_name_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_name_char(c: char) -> bool {
    is_name_start(c) || c.is_ascii_digit() || c == ':'
}

/// The next word of `text` from `position`, which moves past it. `None` at
/// the end of the text.
fn next_token(text: &str, position: &mut usize) -> Result<Option<Token>, String> {
    let chars: Vec<char> = text.chars().collect();
    while *position < chars.len() && chars[*position].is_whitespace() {
        *position += 1;
    }
    let Some(&c) = chars.get(*position) else {
        return Ok(None);
    };
    *position += 1;
    let token = match c {
        '[' => Token::OpenBracket,
        ']' => Token::CloseBracket,
        ',' => Token::Comma,
        '=' => Token::Equals,
        '0'..='9' => {
            let mut digits = String::new();
            digits.push(c);
            while chars.get(*position).is_some_and(|c| c.is_ascii_digit()) {
                digits.push(chars[*position]);
                *position += 1;
            }
            return digits
                .parse()
                .map(|integer| Some(Token::Integer(integer)))
                .map_err(|_| "a value is too large".to_string());
        }
        _ if is_name_start(c) => {
            let mut name = String::new();
            name.push(c);
            while chars.get(*position).is_some_and(|c| is_name_char(*c)) {
                name.push(chars[*position]);
                *position += 1;
            }
            // `true` and `false` are values, unless a name goes on after them.
            match name.as_str() {
                "true" => Token::Boolean(true),
                "false" => Token::Boolean(false),
                _ => Token::Name(name),
            }
        }
        _ => return Err(format!("`{c}` is not allowed here")),
    };
    Ok(Some(token))
}

impl VoxelId {
    /// The id a line of the id map spells: a type name, then optionally
    /// `[name=value,…]` where a value is a number or `true`/`false`. The
    /// attributes may come in any order; the key is sorted once read.
    pub fn parse(text: &str) -> Result<Self, String> {
        let invalid = |reason: &str| format!("`{text}` is not a type id: {reason}");
        let mut position = 0;
        let Some(Token::Name(type_name)) = next_token(text, &mut position)? else {
            return Err(invalid("a type name is missing"));
        };
        let mut pairs = Vec::new();
        if let Some(Token::OpenBracket) = next_token(text, &mut position)? {
            loop {
                let token = next_token(text, &mut position)?
                    .ok_or_else(|| invalid("the `[` is never closed"))?;
                if token == Token::CloseBracket {
                    break;
                }
                let name = if pairs.is_empty() {
                    token
                } else {
                    if token != Token::Comma {
                        return Err(invalid("attributes are separated with `,`"));
                    }
                    next_token(text, &mut position)?
                        .ok_or_else(|| invalid("an attribute name is missing"))?
                };
                let Token::Name(name) = name else {
                    return Err(invalid("an attribute name is missing"));
                };
                if !matches!(next_token(text, &mut position)?, Some(Token::Equals)) {
                    return Err(invalid("`=` is missing after an attribute name"));
                }
                let value = match next_token(text, &mut position)? {
                    Some(Token::Integer(value)) if value < MAX_VALUES as u32 => value as u8,
                    Some(Token::Integer(_)) => return Err(invalid("a value is 255 at most")),
                    Some(Token::Boolean(boolean)) => u8::from(boolean),
                    _ => return Err(invalid("a value is missing")),
                };
                pairs.push((name, value));
                if pairs.len() > MAX_ATTRIBUTES {
                    return Err(invalid("at most 4 attributes are allowed"));
                }
            }
        }
        if next_token(text, &mut position)?.is_some() {
            return Err(invalid("text follows the type id"));
        }
        Ok(Self {
            type_name,
            variant: VariantKey::from_pairs(pairs),
        })
    }
}

/// The slot `id` has in `id_map`, when it has one.
pub fn find_slot(id_map: &[Option<VoxelId>], id: &VoxelId) -> Option<usize> {
    id_map.iter().position(|slot| slot.as_ref() == Some(id))
}

/// Give `id` a slot: the one it has, else the first free one, else a new one
/// at the end. This is the assignment of upstream `bake` and `update_id_map`,
/// except that index 0 stays "air" until a type takes it: a voxel nobody
/// wrote into holds 0, and must stay empty.
pub fn take_slot(id_map: &mut Vec<Option<VoxelId>>, id: VoxelId) -> usize {
    if let Some(slot) = find_slot(id_map, &id) {
        return slot;
    }
    if id_map.is_empty() && id.type_name != AIR_TYPE_NAME {
        id_map.push(Some(VoxelId::of_type(AIR_TYPE_NAME)));
    }
    match id_map.iter().position(Option::is_none) {
        Some(slot) => {
            id_map[slot] = Some(id);
            slot
        }
        None => {
            id_map.push(Some(id));
            id_map.len() - 1
        }
    }
}

/// What a variant of a type is baked from. The choice of upstream
/// `VoxelBlockyType::bake`, where rotations are automatic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VariantSource {
    /// The model assigned to the variant.
    Assigned,
    /// The base model, as it is.
    Base,
    /// The model of the variant the default rotation names, when one is
    /// assigned, else the base model: turned by this rotation.
    Turned(OrthoBasis),
    /// Nothing: the variant is an empty model.
    None,
}

/// Which model the variant `key` of a type bakes from. `assigned` says
/// whether a model is assigned to the key, `rotation` is the type's rotation
/// attribute when it has one, and `has_base_model` whether a base model is
/// set.
///
/// A variant without a model of its own is the model of the variant the
/// default rotation names (when `reference_assigned`), else the base model,
/// turned so that it faces the variant's rotation. Without either there is
/// nothing to turn, and the variant is empty.
pub fn variant_source(
    key: &VariantKey,
    assigned: bool,
    rotation: Option<&Attribute>,
    has_base_model: bool,
    reference_assigned: bool,
) -> VariantSource {
    if assigned {
        return VariantSource::Assigned;
    }
    match rotation {
        Some(rotation) => {
            if !reference_assigned && !has_base_model {
                return VariantSource::None;
            }
            let value = key.get(&rotation.name).unwrap_or(rotation.default_value);
            VariantSource::Turned(rotation.rotation_from_default(value))
        }
        None => {
            if has_base_model {
                VariantSource::Base
            } else {
                VariantSource::None
            }
        }
    }
}

/// Put the baked `variants` of the type called `type_name` into `baked`, each
/// at the slot its id has in `id_map`. `baked.models` is made as long as the
/// id map first, so a slot without a model stays empty.
pub fn place_variants(
    baked: &mut BakedLibrary,
    id_map: &mut Vec<Option<VoxelId>>,
    type_name: &str,
    variants: Vec<(VariantKey, BakedModel)>,
) -> Result<(), TypeError> {
    if id_map.len() > MAX_MODELS {
        return Err(TypeError::TooManyModels);
    }
    baked.models.resize(id_map.len(), BakedModel::default());
    for (variant, model) in variants {
        let slot = take_slot(
            id_map,
            VoxelId {
                type_name: type_name.to_string(),
                variant,
            },
        );
        if slot >= MAX_MODELS {
            return Err(TypeError::TooManyModels);
        }
        if slot >= baked.models.len() {
            baked.models.resize(slot + 1, BakedModel::default());
        }
        baked.models[slot] = model;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(attributes: &[Attribute], rotations: bool) -> Vec<String> {
        generate_keys(attributes, rotations)
            .unwrap()
            .iter()
            .map(VariantKey::to_text)
            .collect()
    }

    #[test]
    fn type_ids_round_trip_through_text() {
        for text in ["stone", "stone[axis=2]", "stone[axis=2,rotation=5]"] {
            let id = VoxelId::parse(text).unwrap();
            assert_eq!(id.to_text(), text, "{text}");
            assert_eq!(VoxelId::parse(&format!(" {text} ")).unwrap(), id);
        }
        // Attributes sort by name, whatever the order they come in, and
        // booleans are the numbers they mean.
        let id = VoxelId::parse("lamp[size=3,on=true]").unwrap();
        assert_eq!(id.to_text(), "lamp[on=1,size=3]");
        assert!(VoxelId::of_type("").is_free());
        assert_eq!(
            VoxelId::parse("").unwrap_err(),
            "`` is not a type id: a type name is missing"
        );
    }

    #[test]
    fn malformed_type_ids_are_refused() {
        for text in [
            "",
            "1stone",
            "true",
            "stone[",
            "stone[axis]",
            "stone[axis=]",
            "stone[axis=256]",
            "stone[axis=1 rotation=2]",
            "stone[axis=1,b=2,c=3,d=4,e=5]",
            "stone axis=1",
            "stone[axis=1]x",
            "stone[axis=1]]",
        ] {
            assert!(VoxelId::parse(text).is_err(), "{text}");
        }
        // Four attributes fit, and none at all.
        assert!(VoxelId::parse("stone[axis=1,b=2,c=3,d=4]").is_ok());
        assert_eq!(
            VoxelId::parse("stone[]").unwrap(),
            VoxelId::of_type("stone")
        );
    }

    #[test]
    fn variants_are_every_combination_of_used_values() {
        let kinds = Attribute::custom("kind", 3, 0, vec![]);
        assert_eq!(
            keys(std::slice::from_ref(&kinds), false),
            ["kind=0", "kind=1", "kind=2"]
        );
        // A type without attributes has one variant, which names none.
        assert_eq!(keys(&[], true), [""]);

        // A rotation attribute makes a variant per rotation it uses, unless
        // rotations are left out: then it keeps its default value only.
        let rotation = Attribute::rotation(false);
        assert_eq!(rotation.used_values.len(), 12);
        assert_eq!(
            keys(&[kinds.clone(), rotation.clone()], false),
            [
                "kind=0,rotation=0",
                "kind=1,rotation=0",
                "kind=2,rotation=0"
            ]
        );
        let turned = keys(&[kinds, rotation.clone()], true);
        assert_eq!(turned.len(), 36);
        // `kind` sorts before `rotation`, so it varies fastest.
        assert_eq!(
            &turned[..4],
            [
                "kind=0,rotation=0",
                "kind=1,rotation=0",
                "kind=2,rotation=0",
                "kind=0,rotation=4"
            ]
        );
        assert_eq!(Attribute::rotation(true).used_values.len(), 24);

        // An axis is a rotation too, and loses Y when the block stays flat.
        assert_eq!(keys(&[Attribute::axis(true)], true), ["axis=0", "axis=2"]);
        assert_eq!(keys(&[Attribute::axis(false)], false), ["axis=2"]);

        // Two hundred and fifty-six combinations are one too many.
        let (a, b) = (
            Attribute::custom("a", 16, 0, vec![]),
            Attribute::custom("b", 16, 0, vec![]),
        );
        assert_eq!(
            generate_keys(&[a.clone(), b], true),
            Err(TypeError::TooManyVariants)
        );
        let b = Attribute::custom("b", 15, 0, vec![]);
        assert_eq!(generate_keys(&[a, b], true).unwrap().len(), 240);
    }

    #[test]
    fn attributes_keep_one_name_and_sort() {
        let first = Attribute::custom("b", 2, 1, vec![]);
        let same_name = Attribute::custom("b", 3, 0, vec![]);
        let other = Attribute::custom("a", 2, 0, vec![]);
        let gathered = gather_attributes(&[first.clone(), other.clone(), same_name]);
        assert_eq!(gathered, vec![other, first]);
    }

    #[test]
    fn rotation_values_turn_the_default_into_each_value() {
        // A block faces -Z by default; each direction turns it that way.
        let direction = Attribute::direction(false);
        assert_eq!(direction.default_value, direction::NEGATIVE_Z);
        for value in direction.used_values.clone() {
            let turned = direction
                .rotation_from_default(value)
                .xform(crate::math::Vector3i::new(0, 0, -1));
            assert_eq!(
                [turned.x, turned.y, turned.z],
                direction::vector(value),
                "direction {value}"
            );
        }
        // A block lies along Z by default; each axis turns it onto that axis.
        // An axis has no sign, so the block may end up either way along it.
        let axis = Attribute::axis(false);
        assert!(axis.is_rotation);
        for (value, vector) in [
            (axis::X, [1, 0, 0]),
            (axis::Y, [0, 1, 0]),
            (axis::Z, [0, 0, 1]),
        ] {
            let turned = axis
                .rotation_from_default(value)
                .xform(crate::math::Vector3i::new(0, 0, 1));
            assert_eq!(
                [turned.x.abs(), turned.y.abs(), turned.z.abs()],
                vector,
                "axis {value}"
            );
        }
        // A rotation value is a rotation of its own.
        let rotation = Attribute::rotation(true);
        assert_eq!(rotation.used_values.len(), 24);
        let identity = rotation.rotation_from_default(0);
        assert_eq!(identity, OrthoBasis::default());
        assert_eq!(
            rotation
                .rotation_from_default(16)
                .xform(crate::math::Vector3i::new(0, 0, -1)),
            crate::math::Vector3i::new(1, 0, 0),
            "turn right takes -Z to +X"
        );
    }

    #[test]
    fn values_read_from_names_numbers_and_booleans() {
        let size = Attribute::custom("size", 3, 1, vec!["small".to_string(), "big".to_string()]);
        assert_eq!(size.value_count(), 3);
        assert_eq!(size.value_from_name("big"), Some(1));
        assert_eq!(size.value_from_name(""), Some(2));
        assert_eq!(size.default_value, 1);
        assert_eq!(Attribute::custom("c", 1, 0, vec![]).value_count(), 2);
        assert_eq!(Attribute::custom("c", 999, 0, vec![]).value_count(), 256);
        assert_eq!(Attribute::custom("c", 2, 999, vec![]).default_value, 255);
        assert_eq!(
            parse_attribute_value(AttributeValue::Name("big".to_string()), Some(&size)),
            Ok(1)
        );
        assert_eq!(
            parse_attribute_value(AttributeValue::Name("huge".to_string()), Some(&size)),
            Err("no value named `huge`".into())
        );
        assert_eq!(
            parse_attribute_value(AttributeValue::Number(2), Some(&size)),
            Ok(2)
        );
        assert!(parse_attribute_value(AttributeValue::Number(-1), Some(&size)).is_err());
        assert!(parse_attribute_value(AttributeValue::Number(256), Some(&size)).is_err());
        assert_eq!(
            parse_attribute_value(AttributeValue::Boolean(true), None),
            Ok(1)
        );
        assert!(parse_attribute_value(AttributeValue::Other("Vector3"), Some(&size)).is_err());
    }

    #[test]
    fn longest_axis_matches_upstream() {
        assert_eq!(longest_axis(Vector3f::new(1.0, 1.0, 1.0)), 2);
        assert_eq!(longest_axis(Vector3f::new(0.0, 0.0, 0.0)), 2);
        assert_eq!(longest_axis(Vector3f::new(0.0, 1.0, 1.0)), 2);
        assert_eq!(longest_axis(Vector3f::new(1.0, 1.0, 0.0)), 1);
        assert_eq!(longest_axis(Vector3f::new(1.0, 2.0, 1.0)), 1);
        assert_eq!(longest_axis(Vector3f::new(-3.0, 2.0, 1.0)), 0);
    }

    #[test]
    fn ids_keep_their_slot_and_air_keeps_the_first() {
        let mut id_map = Vec::new();
        let stone = VoxelId::of_type("stone");
        assert_eq!(take_slot(&mut id_map, stone.clone()), 1);
        assert_eq!(
            id_map,
            vec![Some(VoxelId::of_type("air")), Some(stone.clone())]
        );
        assert_eq!(take_slot(&mut id_map, stone.clone()), 1);
        assert_eq!(id_map.len(), 2);
        // A free slot (a type that was removed) is used first.
        id_map[0] = None;
        let grass = VoxelId::of_type("grass");
        assert_eq!(take_slot(&mut id_map, grass.clone()), 0);
        assert_eq!(find_slot(&id_map, &grass), Some(0));
        assert_eq!(find_slot(&id_map, &VoxelId::of_type("dirt")), None);
        // A type called "air" takes the first slot of an empty map.
        let mut fresh = Vec::new();
        assert_eq!(take_slot(&mut fresh, VoxelId::of_type("air")), 0);
    }

    #[test]
    fn variants_are_placed_at_the_slot_of_their_id() {
        let mut id_map = vec![
            Some(VoxelId::of_type("air")),
            None,
            Some(VoxelId::of_type("grass")),
        ];
        let mut baked = BakedLibrary::default();
        let model = BakedModel {
            empty: false,
            ..BakedModel::default()
        };
        let variants = vec![
            (VariantKey::default(), model.clone()),
            (VariantKey::one("size", 1), model.clone()),
        ];
        place_variants(&mut baked, &mut id_map, "stone", variants).unwrap();
        assert_eq!(baked.models.len(), 4);
        assert!(baked.models[0].empty, "air stays empty");
        assert!(!baked.models[1].empty, "a free slot is used");
        assert!(
            baked.models[2].empty,
            "a model that was not baked stays empty"
        );
        assert!(!baked.models[3].empty);
        assert_eq!(
            id_map[3].as_ref().map(VoxelId::to_text).as_deref(),
            Some("stone[size=1]")
        );
        // The first type of an empty library does not take the place of air.
        let (mut baked, mut id_map) = (BakedLibrary::default(), Vec::new());
        place_variants(
            &mut baked,
            &mut id_map,
            "stone",
            vec![(VariantKey::default(), model)],
        )
        .unwrap();
        assert_eq!(id_map.len(), 2);
        assert!(baked.models[0].empty);
        assert!(!baked.models[1].empty);
        let mut too_long: Vec<Option<VoxelId>> = vec![None; MAX_MODELS + 1];
        assert_eq!(
            place_variants(&mut baked, &mut too_long, "stone", vec![]),
            Err(TypeError::TooManyModels)
        );
        too_long.truncate(MAX_MODELS);
        assert!(place_variants(&mut baked, &mut too_long, "stone", vec![]).is_ok());
    }

    #[test]
    fn variants_come_from_the_assigned_turned_or_base_model() {
        let rotation = Attribute::rotation(false);
        let key = VariantKey::one("rotation", 16);
        assert_eq!(
            variant_source(&key, true, Some(&rotation), false, false),
            VariantSource::Assigned
        );
        // Without a model of its own, a rotation variant is the model of the
        // default rotation, else the base model, turned.
        assert_eq!(
            variant_source(&key, false, Some(&rotation), false, true),
            VariantSource::Turned(rotation.rotation_from_default(16))
        );
        assert_eq!(
            variant_source(&key, false, Some(&rotation), true, false),
            VariantSource::Turned(rotation.rotation_from_default(16))
        );
        assert_eq!(
            variant_source(&key, false, Some(&rotation), false, false),
            VariantSource::None
        );
        // With no rotation attribute, a variant without a model is the base
        // model as it is.
        let plain = VariantKey::default();
        assert_eq!(
            variant_source(&plain, false, None, true, false),
            VariantSource::Base
        );
        assert_eq!(
            variant_source(&plain, false, None, false, false),
            VariantSource::None
        );
        // A type with no rotation attribute does the same for each of its
        // variants.
        assert_eq!(
            variant_source(&VariantKey::one("size", 1), false, None, true, false),
            VariantSource::Base
        );
    }
}
