//! Blocky types and their library. A `VoxelBlockyType` picks a model for each
//! combination of its attributes' values, and a `VoxelBlockyTypeLibrary`
//! gives each of them a model index, which is what a voxel stores. Port of
//! upstream `meshers/blocky/types` (44ef4bf1). The logic — the value tables
//! of the attributes, the variant keys, the id map and its text form — is in
//! `voxel_core::meshers::blocky::types`.
//!
//! Upstream's `VoxelBlockyAttribute` is the base of its four kinds. Classes
//! of this port cannot inherit each other, so the kinds are siblings of it
//! here, and each answers the base's questions itself.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use godot::builtin::{GString, PackedStringArray, StringName, VarArray, Variant, VariantType};
use godot::classes::{Json, Resource};
use godot::prelude::*;
use godot::register::info::PropertyInfo;
use voxel_core::math::ortho_basis::{get_index_from_ortho_basis, ORTHOGONAL_BASIS_IDENTITY_INDEX};
use voxel_core::meshers::blocky::types::{
    find_slot, gather_attributes, generate_keys, longest_axis, parse_attribute_value,
    place_variants, take_slot, variant_source, Attribute, AttributeValue, VariantKey,
    VariantSource, VoxelId, MAX_TYPES, MAX_VALUES,
};
use voxel_core::meshers::blocky::{
    bake_library, rotate_baked_model, BakedLibrary, BakedModel, MAX_MATERIALS, MAX_MODELS,
};

use crate::blocky_model::{
    bake_model_resource, is_blocky_model, to_core_vec3, BakedBlockyLibrary, FluidIndexer,
    MaterialIndexer, VoxelBlockyModelCubeGD,
};
use crate::resources::strip_tangents;

/// Most faults a library tells before it stays quiet, until its types or its
/// id map change again: a bake may be asked for many times a second.
const FAULT_REPORTS: u32 = 8;

// ---------------------------------------------------------------------------
// Attributes
// ---------------------------------------------------------------------------
/// What an attribute class tells a type about itself.
trait BlockyAttribute {
    fn attribute(&self) -> Attribute;
}

/// The functions upstream binds on `VoxelBlockyAttribute`. A kind of this
/// port answers them itself, since it is a sibling of the base. The items
/// that follow the type are the kind's own, so each class gets one `impl`.
macro_rules! blocky_attribute_api {
    ($ty:ty, $($own:tt)*) => {
        #[godot_api]
        impl $ty {
            /// Most values an attribute may have.
            #[constant]
            const MAX_VALUES: i64 = MAX_VALUES as i64;

            /// The name a variant key and the id map know the attribute by.
            #[func]
            fn get_attribute_name(&self) -> StringName {
                StringName::from(self.attribute().name.as_str())
            }

            /// The value of a voxel whose writer named none.
            #[func]
            fn get_default_value(&self) -> i32 {
                i32::from(self.attribute().default_value)
            }

            /// How many values the attribute has.
            #[func]
            fn get_value_count(&self) -> i32 {
                i32::try_from(self.attribute().value_count()).unwrap_or(i32::MAX)
            }

            /// Whether the values are orientations of one another.
            #[func]
            fn is_rotation(&self) -> bool {
                self.attribute().is_rotation
            }

            $($own)*
        }
    };
}

/// The attribute `resource` describes, when it is one.
pub(crate) fn attribute_of(resource: &Gd<Resource>) -> Option<Attribute> {
    macro_rules! read {
        ($ty:ty) => {
            resource
                .clone()
                .try_cast::<$ty>()
                .ok()
                .map(|typed| typed.bind().attribute())
        };
    }
    read!(VoxelBlockyAttributeAxisGD)
        .or_else(|| read!(VoxelBlockyAttributeRotationGD))
        .or_else(|| read!(VoxelBlockyAttributeDirectionGD))
        .or_else(|| read!(VoxelBlockyAttributeCustomGD))
        .or_else(|| read!(VoxelBlockyAttributeGD))
}

// ---------------------------------------------------------------------------
// VoxelBlockyAttributeGD — the base of the attributes
// ---------------------------------------------------------------------------
/// Base of the attributes of a blocky type: an attribute of any number of
/// values, named as the type's variant keys name it.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelBlockyAttribute)]
pub struct VoxelBlockyAttributeGD {
    base: Base<Resource>,
    attr_name: GString,
    default_value_value: i32,
    value_count_value: i32,
    is_rotation_value: bool,
}
#[godot_api]
impl IResource for VoxelBlockyAttributeGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            attr_name: "base".to_godot(),
            default_value_value: 0,
            value_count_value: 1,
            is_rotation_value: false,
        }
    }
}

impl BlockyAttribute for VoxelBlockyAttributeGD {
    fn attribute(&self) -> Attribute {
        let count = self.value_count_value.max(0) as usize;
        Attribute {
            name: self.attr_name.to_string(),
            value_names: vec![String::new(); count],
            default_value: self.default_value_value.clamp(0, MAX_VALUES - 1) as u8,
            is_rotation: self.is_rotation_value,
            used_values: (0..count).map(|value| value as u8).collect(),
            ortho_rotations: vec![ORTHOGONAL_BASIS_IDENTITY_INDEX; count],
        }
    }
}

blocky_attribute_api!(VoxelBlockyAttributeGD,);

// ---------------------------------------------------------------------------
// VoxelBlockyAttributeAxisGD
// ---------------------------------------------------------------------------
/// Which axis a block lies along: `x`, `y` or `z`. A rotation attribute: the
/// variants without a model of their own are the base model turned onto the
/// axis. `AXIS_Z` by default.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelBlockyAttributeAxis)]
pub struct VoxelBlockyAttributeAxisGD {
    base: Base<Resource>,
    horizontal_only_value: bool,
    /// The pinned GDScript-facing `horizontal_only` property.
    #[export]
    #[var(get = is_horizontal_only, set = set_horizontal_only)]
    horizontal_only: PhantomVar<bool>,
}
#[godot_api]
impl IResource for VoxelBlockyAttributeAxisGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            horizontal_only_value: false,
            horizontal_only: PhantomVar::default(),
        }
    }
}

impl BlockyAttribute for VoxelBlockyAttributeAxisGD {
    fn attribute(&self) -> Attribute {
        Attribute::axis(self.horizontal_only_value)
    }
}

#[rustfmt::skip]
blocky_attribute_api!(
    VoxelBlockyAttributeAxisGD,
    /// The X axis.
    #[constant]
    const AXIS_X: i64 = 0;
    /// The Y axis.
    #[constant]
    const AXIS_Y: i64 = 1;
    /// The Z axis.
    #[constant]
    const AXIS_Z: i64 = 2;
    /// How many axes there are.
    #[constant]
    const AXIS_COUNT: i64 = 3;
    /// The axis of the longest component of `v`: a tie goes to the later
    /// axis, so a zero vector is along Z. `horizontal_only` ignores Y.
    #[func]
    #[allow(clippy::wrong_self_convention)]
    fn from_vec3(&self, v: Vector3) -> i32 {
        let mut v = to_core_vec3(v);
        if self.horizontal_only_value {
            v.y = 0.0;
        }
        longest_axis(v) as i32
    }
    /// Whether Y is left out, so the block stays flat.
    #[func]
    fn is_horizontal_only(&self) -> bool {
        self.horizontal_only_value
    }
    /// Setter for the canonical `horizontal_only` property.
    #[func]
    fn set_horizontal_only(&mut self, enabled: bool) {
        self.set_horizontal_only_value(enabled);
    }
);

impl VoxelBlockyAttributeAxisGD {
    fn set_horizontal_only_value(&mut self, enabled: bool) {
        if enabled != self.horizontal_only_value {
            self.horizontal_only_value = enabled;
            self.base_mut().emit_changed();
        }
    }
}

// ---------------------------------------------------------------------------
// VoxelBlockyAttributeRotationGD
// ---------------------------------------------------------------------------
/// How a block is turned: any of the 24 rotations of 90° steps. A rotation
/// attribute: the variants without a model of their own are the base model,
/// turned. Rotation 0 (identity) by default.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelBlockyAttributeRotation)]
pub struct VoxelBlockyAttributeRotationGD {
    base: Base<Resource>,
    horizontal_only_value: bool,
    /// The pinned GDScript-facing `horizontal_only` property: true lets the
    /// block roll on its side, false keeps "up" up.
    #[export]
    #[var(get = is_horizontal_roll_enabled, set = set_horizontal_roll_enabled)]
    horizontal_only: PhantomVar<bool>,
}
#[godot_api]
impl IResource for VoxelBlockyAttributeRotationGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            horizontal_only_value: false,
            horizontal_only: PhantomVar::default(),
        }
    }
}

impl BlockyAttribute for VoxelBlockyAttributeRotationGD {
    fn attribute(&self) -> Attribute {
        Attribute::rotation(self.horizontal_only_value)
    }
}

#[rustfmt::skip]
blocky_attribute_api!(
    VoxelBlockyAttributeRotationGD,
    /// Whether the block may roll on its side (24 rotations rather than 12).
    #[func]
    fn is_horizontal_roll_enabled(&self) -> bool {
        self.horizontal_only_value
    }
    /// Setter for the canonical `horizontal_only` property.
    #[func]
    fn set_horizontal_roll_enabled(&mut self, enabled: bool) {
        if enabled != self.horizontal_only_value {
            self.horizontal_only_value = enabled;
            self.base_mut().emit_changed();
        }
    }
);

// ---------------------------------------------------------------------------
// VoxelBlockyAttributeDirectionGD
// ---------------------------------------------------------------------------
/// Which way a block faces, on six sides. A rotation attribute: the variants
/// without a model of their own are the base model turned that way. `-z`,
/// the forward of Godot, by default.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelBlockyAttributeDirection)]
pub struct VoxelBlockyAttributeDirectionGD {
    base: Base<Resource>,
    horizontal_only_value: bool,
    /// The pinned GDScript-facing `horizontal_only` property.
    #[export]
    #[var(get = is_horizontal_only, set = set_horizontal_only)]
    horizontal_only: PhantomVar<bool>,
}
#[godot_api]
impl IResource for VoxelBlockyAttributeDirectionGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            horizontal_only_value: false,
            horizontal_only: PhantomVar::default(),
        }
    }
}

impl BlockyAttribute for VoxelBlockyAttributeDirectionGD {
    fn attribute(&self) -> Attribute {
        Attribute::direction(self.horizontal_only_value)
    }
}

#[rustfmt::skip]
blocky_attribute_api!(
    VoxelBlockyAttributeDirectionGD,
    /// The -X side.
    #[constant]
    const DIR_NEGATIVE_X: i64 = 0;
    /// The +X side.
    #[constant]
    const DIR_POSITIVE_X: i64 = 1;
    /// The -Y side.
    #[constant]
    const DIR_NEGATIVE_Y: i64 = 2;
    /// The +Y side.
    #[constant]
    const DIR_POSITIVE_Y: i64 = 3;
    /// The -Z side, Godot's forward.
    #[constant]
    const DIR_NEGATIVE_Z: i64 = 4;
    /// The +Z side.
    #[constant]
    const DIR_POSITIVE_Z: i64 = 5;
    /// How many sides there are.
    #[constant]
    const DIR_COUNT: i64 = 6;
    /// The side `v` points at: that of its longest component (a tie goes to
    /// the later axis). `horizontal_only` ignores Y.
    #[func]
    #[allow(clippy::wrong_self_convention)]
    fn from_vec3(&self, v: Vector3) -> i32 {
        let mut v = to_core_vec3(v);
        if self.horizontal_only_value {
            v.y = 0.0;
        }
        match longest_axis(v) {
            0 if v.x < 0.0 => Self::DIR_NEGATIVE_X as i32,
            0 => Self::DIR_POSITIVE_X as i32,
            1 if v.y < 0.0 => Self::DIR_NEGATIVE_Y as i32,
            1 => Self::DIR_POSITIVE_Y as i32,
            _ if v.z < 0.0 => Self::DIR_NEGATIVE_Z as i32,
            _ => Self::DIR_POSITIVE_Z as i32,
        }
    }
    /// Whether the two vertical sides are left out.
    #[func]
    fn is_horizontal_only(&self) -> bool {
        self.horizontal_only_value
    }
    /// Setter for the canonical `horizontal_only` property.
    #[func]
    fn set_horizontal_only(&mut self, enabled: bool) {
        if enabled != self.horizontal_only_value {
            self.horizontal_only_value = enabled;
            self.base_mut().emit_changed();
        }
    }
);

// ---------------------------------------------------------------------------
// VoxelBlockyAttributeCustomGD
// ---------------------------------------------------------------------------
/// An attribute of a kind of your own: as many values as `value_count`, each
/// with a name, which tells a variant of a type apart. Not a rotation.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelBlockyAttributeCustom)]
pub struct VoxelBlockyAttributeCustomGD {
    base: Base<Resource>,
    attribute_name_value: StringName,
    value_count_value: i32,
    default_value_value: i32,
    /// Name of each value; one property `values/<i>/name` shows each.
    value_names: Vec<StringName>,
    /// The pinned GDScript-facing `attribute_name` property.
    #[export]
    #[var(get = get_attribute_name, set = set_attribute_name)]
    attribute_name: PhantomVar<StringName>,
    /// The pinned GDScript-facing `value_count` property.
    #[export]
    #[var(get = get_value_count, set = set_value_count)]
    value_count: PhantomVar<i32>,
    /// The pinned GDScript-facing `default_value` property.
    #[export]
    #[var(get = get_default_value, set = set_default_value)]
    default_value: PhantomVar<i32>,
}
#[godot_api]
impl IResource for VoxelBlockyAttributeCustomGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            attribute_name_value: StringName::default(),
            value_count_value: 2,
            default_value_value: 0,
            value_names: vec![StringName::default(); 2],
            attribute_name: PhantomVar::default(),
            value_count: PhantomVar::default(),
            default_value: PhantomVar::default(),
        }
    }

    fn on_get_property_list(&mut self) -> Vec<PropertyInfo> {
        (0..self.value_names.len())
            .map(|index| PropertyInfo::new_export::<StringName>(&format!("values/{index}/name")))
            .collect()
    }

    fn on_get(&self, property: StringName) -> Option<Variant> {
        value_name_index(&property.to_string())
            .and_then(|index| self.value_names.get(index))
            .map(|name| name.to_variant())
    }

    fn on_set(&mut self, property: StringName, value: Variant) -> bool {
        let Some(index) = value_name_index(&property.to_string()) else {
            return false;
        };
        let Ok(name) = value.try_to::<StringName>() else {
            godot_error!("VoxelBlockyAttributeCustom: the name of a value is a StringName");
            return true;
        };
        if index >= self.value_names.len() {
            // A name beyond the count grows the attribute, as upstream does.
            self.value_names.resize(index + 1, StringName::default());
            self.value_count_value = self.value_names.len() as i32;
            self.base_mut().notify_property_list_changed();
        }
        self.value_names[index] = name;
        self.base_mut().emit_changed();
        true
    }
}

impl BlockyAttribute for VoxelBlockyAttributeCustomGD {
    fn attribute(&self) -> Attribute {
        Attribute::custom(
            &self.attribute_name_value.to_string(),
            self.value_count_value,
            self.default_value_value,
            self.value_names
                .iter()
                .map(|name| name.to_string())
                .collect(),
        )
    }
}

/// The `i` of a `values/<i>/name` property.
fn value_name_index(property: &str) -> Option<usize> {
    property
        .strip_prefix("values/")?
        .strip_suffix("/name")?
        .parse()
        .ok()
}

#[rustfmt::skip]
blocky_attribute_api!(
    VoxelBlockyAttributeCustomGD,
    /// Setter for the canonical `attribute_name` property.
    #[func]
    fn set_attribute_name(&mut self, name: StringName) {
        if name != self.attribute_name_value {
            self.attribute_name_value = name;
            self.base_mut().emit_changed();
        }
    }
    /// Setter for the canonical `value_count` property: at least 2 and at
    /// most 256, as upstream clamps it.
    #[func]
    fn set_value_count(&mut self, count: i32) {
        let count = count.clamp(2, MAX_VALUES);
        if count != self.value_count_value {
            self.value_count_value = count;
            self.value_names
                .resize(count as usize, StringName::default());
            self.base_mut().notify_property_list_changed();
            self.base_mut().emit_changed();
        }
    }
    /// Setter for the canonical `default_value` property: from 0 to 255.
    #[func]
    fn set_default_value(&mut self, value: i32) {
        let value = value.clamp(0, MAX_VALUES - 1);
        if value != self.default_value_value {
            self.default_value_value = value;
            self.base_mut().emit_changed();
        }
    }
    /// Names one value of the attribute (canonical `set_value_name`).
    #[func]
    fn set_value_name(&mut self, value: i32, value_name: StringName) {
        match usize::try_from(value) {
            Ok(index) if index < self.value_names.len() => {
                self.value_names[index] = value_name;
                self.base_mut().emit_changed();
            }
            _ => {
                godot_error!(
    "VoxelBlockyAttributeCustom.set_value_name: {value} is not one of its {} values",
    self.value_names.len()
    );
            },
        }
    }
);

// ---------------------------------------------------------------------------
// VoxelBlockyTypeGD — one blocky type
// ---------------------------------------------------------------------------
/// One blocky type: a model, and the attributes that give it variants. The
/// model of a variant is the one assigned to it (`set_variant_model`), else
/// the base model, turned when the attribute is a rotation.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelBlockyType)]
pub struct VoxelBlockyTypeGD {
    base: Base<Resource>,
    unique_name_value: StringName,
    /// Any blocky model fits: the concrete kinds are siblings of
    /// `VoxelBlockyModel` here.
    base_model_value: Option<Gd<Resource>>,
    attributes_value: Vec<Gd<Resource>>,
    /// The model of a variant that has one of its own, by key.
    variants: Vec<(VariantKey, Gd<Resource>)>,
    /// The pinned GDScript-facing `unique_name` property.
    #[export]
    #[var(get = get_unique_name, set = set_unique_name)]
    unique_name: PhantomVar<StringName>,
    /// The pinned GDScript-facing `base_model` property.
    #[export]
    #[var(get = get_base_model, set = set_base_model)]
    base_model: PhantomVar<Option<Gd<Resource>>>,
    /// The pinned GDScript-facing `attributes` property. Untyped, so
    /// GDScript's array literals convert; each entry must be an attribute.
    #[export]
    #[var(get = get_attributes, set = set_attributes)]
    attributes: PhantomVar<VarArray>,
    /// The pinned GDScript-facing `_variant_models_data` property.
    #[export]
    #[var(get = _get_variant_models_data, set = _set_variant_models_data)]
    _variant_models_data: PhantomVar<VarArray>,
}
#[godot_api]
impl IResource for VoxelBlockyTypeGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            unique_name_value: StringName::from("unnamed"),
            base_model_value: None,
            attributes_value: Vec::new(),
            variants: Vec::new(),
            unique_name: PhantomVar::default(),
            base_model: PhantomVar::default(),
            attributes: PhantomVar::default(),
            _variant_models_data: PhantomVar::default(),
        }
    }
}

impl VoxelBlockyTypeGD {
    /// The attributes of the type, those still alive, each as a class
    /// describes itself.
    pub(crate) fn attributes(&self) -> Vec<Attribute> {
        self.attributes_value
            .iter()
            .filter(|attribute| attribute.is_instance_valid())
            .filter_map(attribute_of)
            .collect()
    }

    /// The base model, when one is assigned and alive.
    pub(crate) fn base_model(&self) -> Option<Gd<Resource>> {
        self.base_model_value
            .clone()
            .filter(|model| model.is_instance_valid())
    }

    /// The model assigned to the variant `key`, when there is one.
    fn variant(&self, key: &VariantKey) -> Option<Gd<Resource>> {
        self.variants
            .iter()
            .find(|(assigned, _)| assigned == key)
            .map(|(_, model)| model.clone())
            .filter(|model| model.is_instance_valid())
    }

    /// Whether any variant has a model of its own.
    fn has_variant_models(&self) -> bool {
        !self.variants.is_empty()
    }

    /// Listen for the `changed` signal of a model or an attribute the type
    /// depends on, so the type announces their changes as its own.
    fn watch(&mut self, dependency: &Gd<Resource>) {
        let callable = self.to_gd().callable("_on_dependency_changed");
        let mut object = dependency.clone();
        if !object.is_connected("changed", &callable) {
            let _ = object.connect("changed", &callable);
        }
    }
}

#[godot_api]
impl VoxelBlockyTypeGD {
    /// Most attributes a type may hold.
    #[constant]
    const MAX_ATTRIBUTES: i64 = 4;

    /// Setter for the canonical `unique_name` property: the name the id map
    /// and the lookups of the library know the type by.
    #[func]
    fn set_unique_name(&mut self, name: StringName) {
        if name != self.unique_name_value {
            self.unique_name_value = name.clone();
            // Upstream also gives the resource that name.
            let mut resource: Gd<Resource> = self.to_gd().upcast();
            let resource_name = name.to_string().to_godot().to_variant();
            resource.set("resource_name", &resource_name);
            self.base_mut().emit_changed();
        }
    }

    /// Getter for the canonical `unique_name` property.
    #[func]
    fn get_unique_name(&self) -> StringName {
        self.unique_name_value.clone()
    }

    /// Setter for the canonical `base_model` property: the model of every
    /// variant that has none of its own.
    #[func]
    fn set_base_model(&mut self, model: Option<Gd<Resource>>) {
        if model.as_ref().is_some_and(|model| !is_blocky_model(model)) {
            godot_error!("VoxelBlockyType.set_base_model: the model must be a VoxelBlockyModel");
            return;
        }
        if let Some(model) = &model {
            self.watch(model);
        }
        self.base_model_value = model;
        self.base_mut().emit_changed();
    }

    /// Getter for the canonical `base_model` property.
    #[func]
    fn get_base_model(&self) -> Option<Gd<Resource>> {
        self.base_model()
    }

    /// Setter for the canonical `attributes` property. Every entry must be
    /// an attribute with a name; a `null` entry is skipped.
    #[func]
    fn set_attributes(&mut self, attributes: VarArray) {
        if attributes.len() as i64 > Self::MAX_ATTRIBUTES {
            godot_error!("VoxelBlockyType.set_attributes: a type holds at most 4 attributes");
            return;
        }
        let mut valid = Vec::with_capacity(attributes.len());
        for attribute in attributes.iter_shared() {
            if attribute.is_nil() {
                continue;
            }
            let Ok(resource) = attribute.try_to::<Gd<Resource>>() else {
                godot_error!(
                    "VoxelBlockyType.set_attributes: every entry must be a VoxelBlockyAttribute"
                );
                return;
            };
            match attribute_of(&resource) {
                Some(known) if known.name.is_empty() => {
                    godot_error!(
                        "VoxelBlockyType.set_attributes: every attribute needs a name before it goes into a type"
                    );
                    return;
                }
                Some(_) => valid.push(resource),
                None => {
                    godot_error!(
                        "VoxelBlockyType.set_attributes: every entry must be a VoxelBlockyAttribute"
                    );
                    return;
                }
            }
        }
        for attribute in &valid {
            self.watch(attribute);
        }
        self.attributes_value = valid;
        self.base_mut().emit_changed();
    }

    /// Getter for the canonical `attributes` property.
    #[func]
    fn get_attributes(&self) -> VarArray {
        self.attributes_value
            .iter()
            .map(|attribute| {
                if attribute.is_instance_valid() {
                    attribute.to_variant()
                } else {
                    Variant::nil()
                }
            })
            .collect()
    }

    /// The first of the type's rotation attributes, in order of name, or
    /// `null` when it has none (canonical `get_rotation_attribute`).
    #[func]
    fn get_rotation_attribute(&self) -> Option<Gd<Resource>> {
        let rotation = gather_attributes(&self.attributes())
            .into_iter()
            .find(|attribute| attribute.is_rotation)?;
        self.attributes_value
            .iter()
            .find(|attribute| {
                attribute.is_instance_valid()
                    && attribute_of(attribute).is_some_and(|known| known.name == rotation.name)
            })
            .cloned()
    }

    /// Assign `model` to the variant `key` names (canonical
    /// `set_variant_model`). The key is a flat array `name, value, …` of the
    /// attributes that pick the variant.
    #[func]
    fn set_variant_model(&mut self, key: VarArray, model: Gd<Resource>) {
        let key = match variant_key_from_array(&key) {
            Ok(key) => key,
            Err(message) => {
                godot_error!("VoxelBlockyType.set_variant_model: {message}");
                return;
            }
        };
        if !is_blocky_model(&model) {
            godot_error!("VoxelBlockyType.set_variant_model: the model must be a VoxelBlockyModel");
            return;
        }
        self.watch(&model);
        match self
            .variants
            .iter_mut()
            .find(|(assigned, _)| *assigned == key)
        {
            Some((_, assigned)) => *assigned = model,
            None => self.variants.push((key, model)),
        }
        self.base_mut().emit_changed();
    }

    /// Getter for the canonical `_variant_models_data` property: the model
    /// of each variant that has one, as `[key, model]` pairs.
    #[func]
    fn _get_variant_models_data(&self) -> VarArray {
        let mut data = VarArray::new();
        for (key, model) in &self.variants {
            let mut pair = VarArray::new();
            pair.push(&key_array(key).to_variant());
            pair.push(&model.to_variant());
            data.push(&pair.to_variant());
        }
        data
    }

    /// Setter for the canonical `_variant_models_data` property. An entry
    /// that is no `[key, model]` pair is reported and left out.
    #[func]
    fn _set_variant_models_data(&mut self, data: VarArray) {
        let mut variants = Vec::new();
        for entry in data.iter_shared() {
            let invalid = |reason: &str| {
                godot_error!(
                    "VoxelBlockyType._variant_models_data: {reason}; the entry is left out"
                );
            };
            let Ok(pair) = entry.try_to::<VarArray>() else {
                invalid("every entry is a `[key, model]` pair");
                continue;
            };
            if pair.len() != 2 {
                invalid("every entry is a `[key, model]` pair");
                continue;
            }
            let items: Vec<Variant> = pair.iter_shared().collect();
            let (Some(key_value), Some(model_value)) = (items.first(), items.get(1)) else {
                invalid("every entry is a `[key, model]` pair");
                continue;
            };
            let Ok(key_array) = key_value.try_to::<VarArray>() else {
                invalid("the key is an array of `name, value` pairs");
                continue;
            };
            let key = match variant_key_from_array(&key_array) {
                Ok(key) => key,
                Err(message) => {
                    invalid(&message);
                    continue;
                }
            };
            let Ok(model) = model_value.try_to::<Gd<Resource>>() else {
                invalid("the model is a VoxelBlockyModel");
                continue;
            };
            if !is_blocky_model(&model) {
                invalid("the model is a VoxelBlockyModel");
                continue;
            }
            self.watch(&model);
            variants.push((key, model));
        }
        self.variants = variants;
        self.base_mut().emit_changed();
    }

    /// Announces a change of a model or an attribute the type uses. Connected
    /// to their `changed` signals.
    #[func]
    fn _on_dependency_changed(&mut self) {
        self.base_mut().emit_changed();
    }
}

/// The text of a String or a StringName.
fn text_of(value: &Variant) -> Option<String> {
    match value.get_type() {
        VariantType::STRING_NAME => value
            .try_to::<StringName>()
            .ok()
            .map(|name| name.to_string()),
        VariantType::STRING => value.try_to::<GString>().ok().map(|name| name.to_string()),
        _ => None,
    }
}

/// The key a flat array `name, value, …` spells, whatever the order.
fn variant_key_from_array(key: &VarArray) -> Result<VariantKey, String> {
    if !key.len().is_multiple_of(2) {
        return Err("the key lists `name, value` pairs".to_string());
    }
    let items: Vec<Variant> = key.iter_shared().collect();
    let mut pairs = Vec::with_capacity(items.len() / 2);
    for pair in items.chunks(2) {
        let name =
            text_of(&pair[0]).ok_or_else(|| "an attribute name is a StringName".to_string())?;
        let value = pair[1]
            .try_to::<i64>()
            .ok()
            .filter(|value| (0..MAX_VALUES as i64).contains(value))
            .ok_or_else(|| "an attribute value is a number from 0 to 255".to_string())?;
        pairs.push((name, value as u8));
    }
    Ok(VariantKey::from_pairs(pairs))
}

/// The flat array `name, value, …` that spells `key`.
fn key_array(key: &VariantKey) -> VarArray {
    let mut array = VarArray::new();
    for (name, value) in key.pairs() {
        array.push(&StringName::from(name.as_str()).to_variant());
        array.push(&i64::from(*value).to_variant());
    }
    array
}

// ---------------------------------------------------------------------------
// VoxelBlockyTypeLibraryGD
// ---------------------------------------------------------------------------
/// A library of blocky types. Each type, with each combination of its
/// attribute values, is one model: the mesher draws a voxel with the model
/// its value names. A type with a rotation attribute gets a model per
/// rotation, baked from its base model unless it has one of its own.
///
/// The model index of each variant is kept in an id map, saved with the
/// library as `_id_map_data`, so it stays the same however the types change.
/// Index 0 is the type `air`: a voxel nobody wrote into stays empty.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelBlockyTypeLibrary)]
pub struct VoxelBlockyTypeLibraryGD {
    base: Base<Resource>,
    bake_tangents_value: bool,
    types_value: Vec<Gd<VoxelBlockyTypeGD>>,
    /// What each model index is; `None` is a free slot, which a new variant
    /// takes first.
    id_map: RefCell<Vec<Option<VoxelId>>>,
    /// The last bake, dropped when a type, a model or an attribute changes.
    baked: RefCell<Option<Rc<BakedBlockyLibrary>>>,
    /// Faults told since the types or the id map last changed.
    reports: Cell<u32>,
    /// The canonical `bake_tangents` property of upstream's base class.
    #[export]
    #[var(get = get_bake_tangents, set = set_bake_tangents)]
    bake_tangents: PhantomVar<bool>,
    /// The pinned GDScript-facing `types` property. Untyped, so GDScript's
    /// array literals convert; each entry must be a `VoxelBlockyType`.
    #[export]
    #[var(hint = ARRAY_TYPE, hint_string = "VoxelBlockyType", get = get_types, set = set_types)]
    types: PhantomVar<VarArray>,
    /// The pinned GDScript-facing `_id_map_data` property: the id map, one
    /// line per model index, as `type` or `type[attr=value,…]`.
    #[export]
    #[var(usage_flags = [STORAGE], get = _get_id_map_data, set = _set_id_map_data)]
    _id_map_data: PhantomVar<PackedStringArray>,
}
#[godot_api]
impl IResource for VoxelBlockyTypeLibraryGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            bake_tangents_value: true,
            types_value: Vec::new(),
            id_map: RefCell::new(Vec::new()),
            baked: RefCell::new(None),
            reports: Cell::new(0),
            bake_tangents: PhantomVar::default(),
            types: PhantomVar::default(),
            _id_map_data: PhantomVar::default(),
        }
    }
}

impl VoxelBlockyTypeLibraryGD {
    /// Tell a fault, until [`FAULT_REPORTS`] are told.
    fn report(&self, message: String) {
        if self.reports.get() < FAULT_REPORTS {
            self.reports.set(self.reports.get() + 1);
            godot_error!("{message}");
        }
    }

    /// The type called `name`, the first of that name.
    fn type_from_name(&self, name: &StringName) -> Option<Gd<VoxelBlockyTypeGD>> {
        let wanted = name.to_string();
        self.types_value
            .iter()
            .find(|typed| {
                typed.is_instance_valid() && typed.bind().unique_name_value.to_string() == wanted
            })
            .cloned()
    }

    /// Give every variant of every type that has none yet a slot in the id
    /// map, so a lookup or a bake finds it.
    fn update_id_map(&self) {
        let mut id_map = self.id_map.borrow_mut();
        for (index, typed) in self.types_value.iter().enumerate() {
            let Some(ty) = typed.is_instance_valid().then(|| typed.bind()) else {
                continue;
            };
            let name = ty.unique_name_value.to_string();
            if name.is_empty() {
                self.report(format!(
                    "VoxelBlockyTypeLibrary: the type at index {index} has no unique_name; it is left out"
                ));
                continue;
            }
            match generate_keys(&ty.attributes(), true) {
                Ok(keys) => {
                    for key in keys {
                        take_slot(
                            &mut id_map,
                            VoxelId {
                                type_name: name.clone(),
                                variant: key,
                            },
                        );
                    }
                }
                Err(error) => self.report(format!("VoxelBlockyTypeLibrary: `{name}` has {error}")),
            }
        }
    }

    /// The slot of `id` in the id map, once every variant has one.
    fn slot_of(&self, id: &VoxelId) -> Option<usize> {
        self.update_id_map();
        find_slot(&self.id_map.borrow(), id)
    }

    /// Bake every type into the model table the mesher reads.
    fn build(&self) -> BakedBlockyLibrary {
        self.update_id_map();
        let mut id_map = self.id_map.borrow().clone();
        let mut materials = MaterialIndexer::default();
        let mut fluids = FluidIndexer::default();
        let mut library = BakedLibrary::default();
        library.models.resize(id_map.len(), BakedModel::default());
        for typed in &self.types_value {
            let Some(ty) = typed.is_instance_valid().then(|| typed.bind()) else {
                continue;
            };
            let name = ty.unique_name_value.to_string();
            if name.is_empty() {
                continue;
            }
            let attributes = ty.attributes();
            let keys = match generate_keys(&attributes, true) {
                Ok(keys) => keys,
                Err(error) => {
                    self.report(format!("VoxelBlockyTypeLibrary: `{name}` has {error}"));
                    continue;
                }
            };
            let rotation = gather_attributes(&attributes)
                .into_iter()
                .find(|attribute| attribute.is_rotation);
            let base = ty.base_model();
            // What the base model adds to each of the type's variants.
            let base_baked = base.as_ref().map(|model| {
                bake_model_resource(
                    Some(model),
                    &mut MaterialIndexer::default(),
                    &mut FluidIndexer::default(),
                )
            });
            let mut variants = Vec::with_capacity(keys.len());
            for key in keys {
                let assigned = ty.variant(&key);
                let reference = rotation.as_ref().and_then(|attribute| {
                    ty.variant(&key.with(&attribute.name, attribute.default_value))
                });
                let source = variant_source(
                    &key,
                    assigned.is_some(),
                    rotation.as_ref(),
                    base.is_some(),
                    reference.is_some(),
                );
                let (model, turn) = match source {
                    VariantSource::Assigned => (assigned, None),
                    VariantSource::Base => (base.clone(), None),
                    VariantSource::Turned(basis) => {
                        (reference.or_else(|| base.clone()), Some(basis))
                    }
                    VariantSource::None => (None, None),
                };
                if model.is_none() && ty.has_variant_models() {
                    self.report(format!(
                        "VoxelBlockyTypeLibrary: `{name}` has no model for its variant `{}`; it is empty",
                        key.to_text()
                    ));
                }
                let mut baked = bake_model_resource(model.as_ref(), &mut materials, &mut fluids);
                if let Some(basis) = turn {
                    rotate_baked_model(
                        &mut baked,
                        get_index_from_ortho_basis(&basis)
                            .unwrap_or(ORTHOGONAL_BASIS_IDENTITY_INDEX),
                    );
                }
                if let Some(base_baked) = &base_baked {
                    baked.color = voxel_core::math::Color::new(
                        baked.color.r * base_baked.color.r,
                        baked.color.g * base_baked.color.g,
                        baked.color.b * base_baked.color.b,
                        baked.color.a * base_baked.color.a,
                    );
                    baked.transparency_index = base_baked.transparency_index;
                    baked.box_collision_mask |= base_baked.box_collision_mask;
                    baked.is_random_tickable |= base_baked.is_random_tickable;
                }
                variants.push((key, baked));
            }
            if let Err(error) = place_variants(&mut library, &mut id_map, &name, variants) {
                self.report(format!("VoxelBlockyTypeLibrary: {error}"));
                break;
            }
        }
        for fluid in fluids.fluids() {
            library.fluids.push(fluid.bind().bake(&mut materials));
        }
        // The mesher assumes there is at least one material.
        library.indexed_materials_count = (materials.len() as u32).max(1);
        bake_library(&mut library);
        if !self.bake_tangents_value {
            strip_tangents(&mut library);
        }
        *self.id_map.borrow_mut() = id_map;
        BakedBlockyLibrary {
            library: std::sync::Arc::new(library),
            materials: materials.into_list(),
        }
    }

    /// The baked library, baking first if a type changed since the last
    /// bake. Used by the mesher resource that holds this library.
    pub fn baked(&self) -> Rc<BakedBlockyLibrary> {
        if let Some(baked) = self.baked.borrow().as_ref() {
            return baked.clone();
        }
        let fresh = Rc::new(self.build());
        *self.baked.borrow_mut() = Some(fresh.clone());
        fresh
    }

    /// Listen for the `changed` signal of a type, which drops the bake.
    fn watch(&mut self, typed: &Gd<VoxelBlockyTypeGD>) {
        let callable = self.to_gd().callable("_on_dependency_changed");
        let mut object: Gd<Resource> = typed.clone().upcast();
        if !object.is_connected("changed", &callable) {
            let _ = object.connect("changed", &callable);
        }
    }
}

#[godot_api]
impl VoxelBlockyTypeLibraryGD {
    /// Most models a library may bake.
    #[constant]
    const MAX_MODELS: i64 = MAX_MODELS as i64;
    /// Most materials a library may index.
    #[constant]
    const MAX_MATERIALS: i64 = MAX_MATERIALS as i64;

    /// Setter for the canonical `bake_tangents` property.
    #[func]
    fn set_bake_tangents(&mut self, enabled: bool) {
        self.bake_tangents_value = enabled;
        *self.baked.borrow_mut() = None;
        self.base_mut().emit_changed();
    }

    /// Getter for the canonical `bake_tangents` property.
    #[func]
    fn get_bake_tangents(&self) -> bool {
        self.bake_tangents_value
    }

    /// Bake every type now. A bake also happens on first use and after any
    /// change, so this only makes it happen right away.
    #[func]
    fn bake(&mut self) {
        *self.baked.borrow_mut() = Some(Rc::new(self.build()));
    }

    /// The material of each index the models refer to; `null` is the
    /// terrain's own. Bakes first when none was baked yet.
    #[func]
    fn get_materials(&mut self) -> VarArray {
        let baked = self.baked();
        let mut array = VarArray::new();
        for material in baked.materials.iter() {
            array.push(
                &material
                    .as_ref()
                    .map_or_else(Variant::nil, |material| material.to_variant()),
            );
        }
        array
    }

    /// Getter for the canonical `types` property.
    #[func]
    fn get_types(&self) -> VarArray {
        self.types_value
            .iter()
            .map(|typed| {
                if typed.is_instance_valid() {
                    typed.to_variant()
                } else {
                    Variant::nil()
                }
            })
            .collect()
    }

    /// Setter for the canonical `types` property. Every entry must be a
    /// `VoxelBlockyType`; a library holds at most 65536 of them.
    #[func]
    fn set_types(&mut self, types: VarArray) {
        if types.len() > MAX_TYPES {
            godot_error!(
                "VoxelBlockyTypeLibrary.set_types: a library holds at most {MAX_TYPES} types; the rest is left out"
            );
        }
        let mut valid = Vec::with_capacity(types.len());
        for entry in types.iter_shared() {
            match entry.try_to::<Gd<VoxelBlockyTypeGD>>() {
                Ok(typed) if typed.is_instance_valid() => {
                    self.watch(&typed);
                    valid.push(typed);
                }
                _ => {
                    godot_error!(
                        "VoxelBlockyTypeLibrary.set_types: every entry must be a VoxelBlockyType"
                    );
                    return;
                }
            }
        }
        valid.truncate(MAX_TYPES);
        self.types_value = valid;
        self.reports.set(0);
        *self.baked.borrow_mut() = None;
        self.base_mut().emit_changed();
    }

    /// The model index of a type whose attributes all have their default
    /// value (canonical `get_model_index_default`), or -1 when there is no
    /// such type.
    #[func]
    fn get_model_index_default(&self, type_name: StringName) -> i32 {
        let Some(ty) = self.type_from_name(&type_name) else {
            return -1;
        };
        let key = VariantKey::from_pairs(
            gather_attributes(&ty.bind().attributes())
                .into_iter()
                .map(|attribute| (attribute.name, attribute.default_value)),
        );
        self.slot_of(&VoxelId {
            type_name: type_name.to_string(),
            variant: key,
        })
        .map_or(-1, |slot| slot as i32)
    }

    /// The model index of a type with one attribute set (canonical
    /// `get_model_index_single_attribute`): the type's first attribute. The
    /// value is the name of one of its values, a number, or a boolean.
    #[func]
    fn get_model_index_single_attribute(
        &self,
        type_name: StringName,
        attrib_value: Variant,
    ) -> i32 {
        let Some(ty) = self.type_from_name(&type_name) else {
            return -1;
        };
        let attributes = ty.bind().attributes();
        let Some(attribute) = attributes.first() else {
            godot_error!("VoxelBlockyTypeLibrary.get_model_index_single_attribute: the requested type has no attribute");
            return -1;
        };
        match parse_attribute_value(attribute_value_of(&attrib_value), Some(attribute)) {
            Ok(value) => {
                let key = VariantKey::one(&attribute.name, value);
                self.slot_of(&VoxelId {
                    type_name: type_name.to_string(),
                    variant: key,
                })
                .map_or(-1, |slot| slot as i32)
            }
            Err(message) => {
                godot_error!("VoxelBlockyTypeLibrary.get_model_index_single_attribute: {message}");
                -1
            }
        }
    }

    /// The model index of a type with the attributes of `attribs_dict` set
    /// (canonical `get_model_index_with_attributes`). Each value is the name
    /// of one of the attribute's values, a number, or a boolean.
    #[func]
    fn get_model_index_with_attributes(
        &self,
        type_name: StringName,
        attribs_dict: VarDictionary,
    ) -> i32 {
        let Some(ty) = self.type_from_name(&type_name) else {
            return -1;
        };
        let attributes = ty.bind().attributes();
        let mut pairs = Vec::with_capacity(attribs_dict.len());
        for (name, value) in attribs_dict.iter_shared() {
            let Some(name) = text_of(&name) else {
                godot_error!(
                    "VoxelBlockyTypeLibrary.get_model_index_with_attributes: an attribute name is a StringName"
                );
                return -1;
            };
            let attribute = attributes.iter().find(|attribute| attribute.name == name);
            match parse_attribute_value(attribute_value_of(&value), attribute) {
                Ok(value) => pairs.push((name, value)),
                Err(message) => {
                    godot_error!(
                        "VoxelBlockyTypeLibrary.get_model_index_with_attributes: {message}"
                    );
                    return -1;
                }
            }
        }
        self.slot_of(&VoxelId {
            type_name: type_name.to_string(),
            variant: VariantKey::from_pairs(pairs),
        })
        .map_or(-1, |slot| slot as i32)
    }

    /// The type called `type_name` (canonical `get_type_from_name`), or
    /// `null`.
    #[func]
    fn get_type_from_name(&self, type_name: StringName) -> Option<Gd<VoxelBlockyTypeGD>> {
        self.type_from_name(&type_name)
    }

    /// What the model index `model_index` is (canonical
    /// `get_type_name_and_attributes_from_model_index`): `[type_name,
    /// {attribute: value, …}]`. Empty when the index is out of range or
    /// names a free slot.
    #[func]
    fn get_type_name_and_attributes_from_model_index(&self, model_index: i32) -> VarArray {
        let mut result = VarArray::new();
        let Ok(index) = usize::try_from(model_index) else {
            return result;
        };
        let id_map = self.id_map.borrow();
        let Some(Some(id)) = id_map.get(index) else {
            return result;
        };
        result.push(&StringName::from(id.type_name.as_str()).to_variant());
        let mut attributes = VarDictionary::new();
        for (name, value) in id.variant.pairs() {
            let (key, value) = (
                StringName::from(name.as_str()).to_variant(),
                i64::from(*value).to_variant(),
            );
            attributes.set(&key, &value);
        }
        result.push(&attributes.to_variant());
        result
    }

    /// Replace the id map from `str_array`, one line per model index
    /// (canonical `load_id_map_from_string_array`). The current map must be
    /// empty: this is not meant to overwrite ids in use.
    #[func]
    fn load_id_map_from_string_array(&mut self, str_array: PackedStringArray) -> bool {
        if !self.id_map.borrow().is_empty() {
            godot_error!(
                "VoxelBlockyTypeLibrary.load_id_map_from_string_array: the current ID map isn't empty; clear the library first, so no ids in use are overwritten"
            );
            return false;
        }
        let mut parsed = Vec::with_capacity(str_array.len());
        for line in str_array.as_slice() {
            if line.is_empty() {
                parsed.push(None);
                continue;
            }
            match VoxelId::parse(&line.to_string()) {
                Ok(id) => parsed.push(Some(id)),
                Err(message) => {
                    godot_error!("VoxelBlockyTypeLibrary.load_id_map_from_string_array: {message}");
                    return false;
                }
            }
        }
        *self.id_map.borrow_mut() = parsed;
        self.reports.set(0);
        *self.baked.borrow_mut() = None;
        self.base_mut().emit_changed();
        true
    }

    /// The id map as one line per model index (canonical
    /// `serialize_id_map_to_string_array`); a free slot is an empty line.
    #[func]
    fn serialize_id_map_to_string_array(&self) -> PackedStringArray {
        serialize_id_map(&self.id_map.borrow())
    }

    /// Replace the id map from `json`, `{"map": ["stone", "stone[axis=2]",
    /// null, …]}` (canonical `load_id_map_from_json`): `null` is a free
    /// slot.
    #[func]
    fn load_id_map_from_json(&mut self, json: GString) -> bool {
        let data = Json::parse_string(&json);
        let Ok(root) = data.try_to::<VarDictionary>() else {
            godot_error!("VoxelBlockyTypeLibrary.load_id_map_from_json: the JSON is no object");
            return false;
        };
        let Some(map) = root.get("map") else {
            godot_error!(
                "VoxelBlockyTypeLibrary.load_id_map_from_json: the JSON has no `map` array"
            );
            return false;
        };
        let Ok(lines) = map.try_to::<VarArray>() else {
            godot_error!("VoxelBlockyTypeLibrary.load_id_map_from_json: `map` is an array");
            return false;
        };
        let mut array = PackedStringArray::new();
        for line in lines.iter_shared() {
            let text = if line.is_nil() {
                GString::default()
            } else {
                match line.get_type() {
                    VariantType::STRING => line.try_to::<GString>(),
                    VariantType::STRING_NAME => {
                        line.try_to::<StringName>().map(|name| name.to_string().to_godot())
                    }
                    _ => {
                        godot_error!(
                            "VoxelBlockyTypeLibrary.load_id_map_from_json: `map` holds strings and null"
                        );
                        return false;
                    }
                }
                .unwrap_or_default()
            };
            array.push(&text);
        }
        self.load_id_map_from_string_array(array)
    }

    /// The id map as JSON, `{"map": […]}` (canonical
    /// `serialize_id_map_to_json`).
    #[func]
    fn serialize_id_map_to_json(&self) -> GString {
        let mut root = VarDictionary::new();
        let map = self.serialize_id_map_to_string_array().to_variant();
        root.set("map", &map);
        Json::stringify_ex(&root.to_variant())
            .indent("\t")
            .sort_keys(true)
            .done()
    }

    /// Getter for the canonical `_id_map_data` property. Variants that have
    /// no slot yet get one first, as upstream does, so a library saves with
    /// an id map even if nothing asked for an index before.
    #[func]
    fn _get_id_map_data(&self) -> PackedStringArray {
        self.update_id_map();
        self.serialize_id_map_to_string_array()
    }

    /// Setter for the canonical `_id_map_data` property.
    #[func]
    fn _set_id_map_data(&mut self, data: PackedStringArray) {
        self.load_id_map_from_string_array(data);
    }

    /// How many types the library holds. This port's convenience.
    #[func]
    fn get_type_count(&self) -> i32 {
        i32::try_from(self.types_value.len()).unwrap_or(i32::MAX)
    }

    /// Whether the model index `id` bakes to a model, rather than to no
    /// block. This port's convenience.
    #[func]
    fn has_type(&self, id: i32) -> bool {
        let baked = self.baked();
        usize::try_from(id)
            .ok()
            .and_then(|index| baked.library.models.get(index))
            .is_some_and(|model| !model.empty)
    }

    /// Append a type that is a cube of `color`, and return its model index.
    /// This port's convenience: it names the type `color_<n>`.
    #[func]
    fn add_color_type(&mut self, r: f32, g: f32, b: f32, a: f32) -> i32 {
        if ![r, g, b, a].iter().all(|value| value.is_finite()) {
            godot_error!("VoxelBlockyTypeLibrary.add_color_type: colors must be finite");
            return -1;
        }
        let name = format!("color_{}", self.types_value.len());
        let cube: Gd<Resource> = Gd::from_init_fn(|base| {
            let mut model = VoxelBlockyModelCubeGD::init(base);
            model.set_color_rgba(r, g, b, a);
            model
        })
        .upcast();
        let new_type = Gd::from_init_fn(|base| {
            let mut ty = VoxelBlockyTypeGD::init(base);
            ty.set_unique_name(StringName::from(name.as_str()));
            ty.set_base_model(Some(cube));
            ty
        });
        self.watch(&new_type);
        self.types_value.push(new_type);
        self.reports.set(0);
        *self.baked.borrow_mut() = None;
        self.base_mut().emit_changed();
        self.slot_of(&VoxelId::of_type(&name))
            .map_or(-1, |slot| slot as i32)
    }

    /// Drops the bake when a type changes. Connected to the `changed` signal
    /// of each type.
    #[func]
    fn _on_dependency_changed(&mut self) {
        *self.baked.borrow_mut() = None;
    }
}

/// The id map as text, a free slot an empty line.
fn serialize_id_map(id_map: &[Option<VoxelId>]) -> PackedStringArray {
    PackedStringArray::from(
        id_map
            .iter()
            .map(|slot| {
                slot.as_ref()
                    .map_or_else(GString::default, |id| id.to_text().to_godot())
            })
            .collect::<Vec<GString>>()
            .as_slice(),
    )
}

/// How a lookup gives the value of an attribute.
fn attribute_value_of(value: &Variant) -> AttributeValue<'_> {
    match value.get_type() {
        VariantType::STRING_NAME => match value.try_to::<StringName>() {
            Ok(name) => AttributeValue::Name(name.to_string()),
            Err(_) => AttributeValue::Other("StringName"),
        },
        VariantType::STRING => match value.try_to::<GString>() {
            Ok(name) => AttributeValue::Name(name.to_string()),
            Err(_) => AttributeValue::Other("String"),
        },
        VariantType::INT => match value.try_to::<i64>() {
            Ok(number) => AttributeValue::Number(number),
            Err(_) => AttributeValue::Other("int"),
        },
        VariantType::BOOL => match value.try_to::<bool>() {
            Ok(boolean) => AttributeValue::Boolean(boolean),
            Err(_) => AttributeValue::Other("bool"),
        },
        _ => AttributeValue::Other("another kind of value"),
    }
}
