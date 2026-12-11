//! Blocky models: the `VoxelBlockyModel` family.
//!
//! gdext 0.5 cannot make one custom class inherit another, and upstream's
//! model classes all derive from `VoxelBlockyModel`. So each class here holds
//! a [`BlockyModelCommon`] with the base class' settings, and
//! [`blocky_model_items!`] generates the whole canonical base surface on it,
//! the way [`crate::voxel_tool`] shares the `VoxelTool` surface between its
//! classes. A resource saved by upstream loads with every property it had,
//! down to the dynamic `material_override_*`, `collision_enabled_*` and
//! `tile_*` ones.

use godot::builtin::{Aabb, Color, StringName, Variant, Vector2i};
use godot::classes::{Material, Mesh};
use godot::prelude::*;
use godot::register::info::PropertyInfo;
use std::sync::Arc;
use voxel_core::math::ortho_basis::ORTHOGONAL_BASIS_COUNT;
use voxel_core::math::{Color as CoreColor, Vector3f};
use voxel_core::meshers::blocky::{Aabb as CoreAabb, BakedLibrary, BakedModel, MAX_SURFACES};

/// The canonical `VoxelBlockyModel` surface (upstream 44ef4bf1), as items
/// over the class' `common` field. The class declares the matching `#[var]`
/// members itself.
macro_rules! blocky_model_items {
    ($ty:ty, $($own:tt)*) => {
        #[godot_api]
        impl $ty {
            /// Normal of the +X face, the value `set_tile` and `get_tile` take for it.
            #[constant]
            const SIDE_POSITIVE_X: i64 = 0;
            /// Normal of the -X face, the value `set_tile` and `get_tile` take for it.
            #[constant]
            const SIDE_NEGATIVE_X: i64 = 1;
            /// Normal of the -Y (bottom) face, the value `set_tile` and `get_tile` take for it.
            #[constant]
            const SIDE_NEGATIVE_Y: i64 = 2;
            /// Normal of the +Y (top) face, the value `set_tile` and `get_tile` take for it.
            #[constant]
            const SIDE_POSITIVE_Y: i64 = 3;
            /// Normal of the -Z face, the value `set_tile` and `get_tile` take for it.
            #[constant]
            const SIDE_NEGATIVE_Z: i64 = 4;
            /// Normal of the +Z face, the value `set_tile` and `get_tile` take for it.
            #[constant]
            const SIDE_POSITIVE_Z: i64 = 5;
            /// Number of faces of a cube.
            #[constant]
            const SIDE_COUNT: i64 = 6;

            /// Boxes, in voxel units, the model collides with. The box mover
            /// and the raycasts of blocky terrain use them in place of the
            /// voxel's full cube.
            #[func]
            fn get_collision_aabbs(&self) -> Array<Aabb> {
                self.common.collision_aabbs.clone()
            }

            #[func]
            fn set_collision_aabbs(&mut self, aabbs: Array<Aabb>) {
                self.common.collision_aabbs = aabbs;
                self.base_mut().emit_changed();
            }

            /// Bits the model matches collision queries with: it only counts
            /// for a query whose mask shares one of them.
            #[func]
            fn get_collision_mask(&self) -> i32 {
                self.common.collision_mask
            }

            #[func]
            fn set_collision_mask(&mut self, mask: i32) {
                self.common.collision_mask = mask;
            }

            /// Tint of the model's vertices, as the vertex color the mesher writes.
            #[func]
            fn get_color(&self) -> Color {
                self.common.color
            }

            #[func]
            fn set_color(&mut self, color: Color) {
                if color != self.common.color {
                    self.common.color = color;
                    self.base_mut().emit_changed();
                }
            }

            /// Whether a face of a neighboring model that touches this one is
            /// culled. Turn it off for a model that does not fill its voxel.
            #[func]
            fn get_culls_neighbors(&self) -> bool {
                self.common.culls_neighbors
            }

            #[func]
            fn set_culls_neighbors(&mut self, enabled: bool) {
                self.common.culls_neighbors = enabled;
            }

            /// Whether LOD skirts are added below the faces of this model.
            #[func]
            fn get_lod_skirts_enabled(&self) -> bool {
                self.common.lod_skirts_enabled
            }

            #[func]
            fn set_lod_skirts_enabled(&mut self, enabled: bool) {
                self.common.lod_skirts_enabled = enabled;
            }

            /// Whether random ticks pick voxels of this model.
            #[func]
            fn is_random_tickable(&self) -> bool {
                self.common.random_tickable
            }

            #[func]
            fn set_random_tickable(&mut self, enabled: bool) {
                self.common.random_tickable = enabled;
            }

            /// Bits gameplay queries can select the model by.
            #[func]
            fn get_tags_mask(&self) -> i32 {
                self.common.tags_mask
            }

            #[func]
            fn set_tags_mask(&mut self, mask: i32) {
                self.common.tags_mask = mask;
            }

            /// Group of transparency the model sorts with: models of the same
            /// group do not cull each other's faces. 0 is opaque.
            #[func]
            fn get_transparency_index(&self) -> i32 {
                self.common.transparency_index
            }

            #[func]
            fn set_transparency_index(&mut self, index: i32) {
                self.common.transparency_index = index.clamp(0, 255);
            }

            /// The material that replaces surface `index`'s own, or `None`.
            #[func]
            fn get_material_override(&self, index: i32) -> Option<Gd<Material>> {
                self.common
                    .surfaces
                    .get(usize::try_from(index).unwrap_or(usize::MAX))
                    .and_then(|surface| surface.material_override.clone())
            }

            #[func]
            fn set_material_override(&mut self, index: i32, material: Option<Gd<Material>>) {
                match usize::try_from(index).ok().and_then(|index| self.common.surfaces.get_mut(index)) {
                    Some(surface) => {
                        surface.material_override = material;
                        self.base_mut().emit_changed();
                    }
                    None => godot_error!(
                        "VoxelBlockyModel.set_material_override: surface {index} is out of range"
                    ),
                }
            }

            /// Whether surface `index` takes part in mesh collision.
            #[func]
            fn is_mesh_collision_enabled(&self, surface_index: i32) -> bool {
                self.common
                    .surfaces
                    .get(usize::try_from(surface_index).unwrap_or(usize::MAX))
                    .is_some_and(|surface| surface.collision_enabled)
            }

            #[func]
            fn set_mesh_collision_enabled(&mut self, surface_index: i32, enabled: bool) {
                match usize::try_from(surface_index).ok().and_then(|index| self.common.surfaces.get_mut(index)) {
                    Some(surface) => surface.collision_enabled = enabled,
                    None => godot_error!(
                        "VoxelBlockyModel.set_mesh_collision_enabled: surface {surface_index} is out of range"
                    ),
                }
            }

            /// Which of the 24 orthogonal rotations turns the model when the
            /// library bakes it.
            #[func]
            fn get_mesh_ortho_rotation_index(&self) -> i32 {
                self.common.mesh_ortho_rotation_index
            }

            #[func]
            fn set_mesh_ortho_rotation_index(&mut self, i: i32) {
                match usize::try_from(i) {
                    Ok(index) if index < voxel_core::math::ortho_basis::ORTHOGONAL_BASIS_COUNT => {
                        self.common.mesh_ortho_rotation_index = i;
                    }
                    _ => godot_error!(
                        "VoxelBlockyModel.set_mesh_ortho_rotation_index: {i} is not one of the 24 rotations"
                    ),
                }
            }

            /// Turn the model a quarter around `axis` (0 = X, 1 = Y, 2 = Z).
            /// The collision boxes turn with it.
            #[func]
            fn rotate_90(&mut self, axis: i32, clockwise: bool) {
                let Some(axis) = u8::try_from(axis).ok().filter(|axis| *axis < 3) else {
                    godot_error!("VoxelBlockyModel.rotate_90: axis must be 0, 1 or 2");
                    return;
                };
                let axis = match axis {
                    0 => voxel_core::math::constants::Axis::X,
                    1 => voxel_core::math::constants::Axis::Y,
                    _ => voxel_core::math::constants::Axis::Z,
                };
                let current = usize::try_from(self.common.mesh_ortho_rotation_index)
                    .unwrap_or(0)
                    .min(voxel_core::math::ortho_basis::ORTHOGONAL_BASIS_COUNT - 1);
                let mut turn = voxel_core::math::ortho_basis::get_ortho_basis_from_index(current);
                turn.rotate_90(axis, clockwise);
                let Some(index) = voxel_core::math::ortho_basis::get_index_from_ortho_basis(&turn) else {
                    return;
                };
                self.common.mesh_ortho_rotation_index = index as i32;
                // The quarter turn itself, not the accumulated rotation.
                let mut turn = voxel_core::math::ortho_basis::get_ortho_basis_from_index(0);
                turn.rotate_90(axis, clockwise);
                for index in 0..self.common.collision_aabbs.len() {
                    if let Some(box_min) = self.common.collision_aabbs.get(index).and_then($crate::blocky_model::to_core_aabb) {
                        self.common
                            .collision_aabbs
                            .set(index, $crate::blocky_model::to_godot_aabb(box_min.rotated_around_voxel_center(&turn)));
                    }
                }
                self.base_mut().emit_changed();
            }

            $($own)*
        }
    };
}

pub(crate) use blocky_model_items;

/// Material and collision settings of one surface of a model. Matches
/// upstream `SurfaceParams`.
#[derive(Clone)]
pub(crate) struct SurfaceParams {
    pub material_override: Option<Gd<Material>>,
    pub collision_enabled: bool,
}

/// The `VoxelBlockyModel` base settings every model class carries.
pub(crate) struct BlockyModelCommon {
    pub collision_aabbs: Array<Aabb>,
    pub collision_mask: i32,
    pub color: Color,
    pub culls_neighbors: bool,
    pub lod_skirts_enabled: bool,
    pub random_tickable: bool,
    pub tags_mask: i32,
    pub transparency_index: i32,
    pub mesh_ortho_rotation_index: i32,
    /// A material override and a mesh-collision switch for each surface a
    /// model can have. Always [`MAX_SURFACES`] of them: a scene may set
    /// `material_override_1` before the mesh that has a second surface.
    pub surfaces: Vec<SurfaceParams>,
    /// How many surfaces the model has, which decides which of them the
    /// inspector lists.
    pub surface_count: usize,
}

impl BlockyModelCommon {
    /// Upstream defaults: white, opaque, culling its neighbors, one collision
    /// bit, and no box until the model class adds one.
    pub(crate) fn new() -> Self {
        Self {
            collision_aabbs: Array::new(),
            collision_mask: 1,
            color: Color::from_rgba(1.0, 1.0, 1.0, 1.0),
            culls_neighbors: true,
            lod_skirts_enabled: true,
            random_tickable: false,
            tags_mask: 1,
            transparency_index: 0,
            mesh_ortho_rotation_index: 0,
            surfaces: vec![
                SurfaceParams {
                    material_override: None,
                    collision_enabled: true,
                };
                MAX_SURFACES
            ],
            surface_count: 0,
        }
    }

    /// The same, colliding with its whole voxel. The default of cubes.
    pub(crate) fn with_unit_box() -> Self {
        let mut common = Self::new();
        common.collision_aabbs = Array::from(&[Aabb::new(Vector3::ZERO, Vector3::splat(1.0))]);
        common
    }

    /// Note that the model has `count` surfaces. Settings of a surface that
    /// comes and goes are kept, as upstream keeps them.
    pub(crate) fn set_surface_count(&mut self, count: usize) {
        self.surface_count = count;
    }

    /// The properties upstream lists dynamically: one `material_override_i`
    /// and one `collision_enabled_i` per surface.
    pub(crate) fn property_list(&self) -> Vec<PropertyInfo> {
        let mut list = Vec::new();
        if self.surface_count == 0 {
            return list;
        }
        list.push(PropertyInfo::new_group(
            "Material overrides",
            "material_override_",
        ));
        for surface in 0..self.surface_count {
            list.push(PropertyInfo::new_export::<Option<Gd<Material>>>(&format!(
                "material_override_{surface}"
            )));
        }
        list.push(PropertyInfo::new_group(
            "Mesh collision",
            "collision_enabled_",
        ));
        for surface in 0..self.surface_count {
            list.push(PropertyInfo::new_export::<bool>(&format!(
                "collision_enabled_{surface}"
            )));
        }
        list
    }

    pub(crate) fn get_property(&self, property: &StringName) -> Option<Variant> {
        let property = property.to_string();
        if let Some(surface) = dynamic_index(&property, "material_override_")
            .and_then(|index| self.surfaces.get(index))
        {
            return Some(surface.material_override.clone().to_variant());
        }
        if let Some(surface) = dynamic_index(&property, "collision_enabled_")
            .and_then(|index| self.surfaces.get(index))
        {
            return Some(surface.collision_enabled.to_variant());
        }
        None
    }

    /// Handles one of the dynamic properties. Reports a value of the wrong
    /// type instead of storing it.
    pub(crate) fn set_property(&mut self, property: &StringName, value: Variant) -> bool {
        let property = property.to_string();
        if let Some(index) = dynamic_index(&property, "material_override_") {
            match Option::<Gd<Material>>::try_from_variant(&value) {
                Ok(material) => {
                    if let Some(surface) = self.surfaces.get_mut(index) {
                        surface.material_override = material;
                        return true;
                    }
                    godot_error!("VoxelBlockyModel: surface {index} is out of range");
                }
                Err(_) => godot_error!("VoxelBlockyModel: {property} must be a Material"),
            }
            return true;
        }
        if let Some(index) = dynamic_index(&property, "collision_enabled_") {
            match bool::try_from_variant(&value) {
                Ok(enabled) => {
                    if let Some(surface) = self.surfaces.get_mut(index) {
                        surface.collision_enabled = enabled;
                        return true;
                    }
                    godot_error!("VoxelBlockyModel: surface {index} is out of range");
                }
                Err(_) => godot_error!("VoxelBlockyModel: {property} must be a bool"),
            }
            return true;
        }
        false
    }

    /// Copy every setting into the model being baked. Matches the second half
    /// of upstream `VoxelBlockyModel::bake`, which runs after the class' own.
    pub(crate) fn bake_into(&self, baked: &mut BakedModel, materials: &mut MaterialIndexer) {
        baked.color = CoreColor::new(self.color.r, self.color.g, self.color.b, self.color.a);
        baked.transparency_index = self.transparency_index.clamp(0, 255) as u8;
        baked.culls_neighbors = self.culls_neighbors;
        baked.is_random_tickable = self.random_tickable;
        baked.box_collision_mask = self.collision_mask as u32;
        baked.tags_mask = self.tags_mask as u32;
        baked.lod_skirts = self.lod_skirts_enabled;
        baked.box_collision_aabbs = self
            .collision_aabbs
            .iter_shared()
            .filter_map(to_core_aabb)
            .collect();

        let surface_count = (baked.model.surface_count as usize).min(MAX_SURFACES);
        for surface_index in 0..surface_count {
            let surface = &self.surfaces[surface_index];
            if let Some(material) = &surface.material_override {
                baked.model.surfaces[surface_index].material_id =
                    materials.get_or_create_index(Some(material.clone()));
            }
            baked.model.surfaces[surface_index].collision_enabled = surface.collision_enabled;
        }
    }
}

/// The number at the end of `property` when it starts with `prefix`.
fn dynamic_index(property: &str, prefix: &str) -> Option<usize> {
    property.strip_prefix(prefix)?.parse().ok()
}

/// A Godot AABB (position, size) as a core box (min, max), or `None` when a
/// component is not finite.
pub(crate) fn to_core_aabb(aabb: Aabb) -> Option<CoreAabb> {
    let (min, size) = (aabb.position, aabb.size);
    let is_finite = |v: Vector3| v.x.is_finite() && v.y.is_finite() && v.z.is_finite();
    (is_finite(min) && is_finite(size))
        .then(|| CoreAabb::new(to_core_vec3(min), to_core_vec3(min + size)))
}

pub(crate) fn to_godot_aabb(aabb: CoreAabb) -> Aabb {
    Aabb::new(
        Vector3::new(aabb.min.x, aabb.min.y, aabb.min.z),
        Vector3::new(
            aabb.max.x - aabb.min.x,
            aabb.max.y - aabb.min.y,
            aabb.max.z - aabb.min.z,
        ),
    )
}

pub(crate) fn to_core_vec3(v: Vector3) -> Vector3f {
    Vector3f::new(v.x, v.y, v.z)
}

/// Gives each distinct material of a library an index, by object. Matches
/// upstream `MaterialIndexer`.
#[derive(Default)]
pub(crate) struct MaterialIndexer {
    materials: Vec<Option<Gd<Material>>>,
}

impl MaterialIndexer {
    pub(crate) fn len(&self) -> usize {
        self.materials.len()
    }

    pub(crate) fn get_or_create_index(&mut self, material: Option<Gd<Material>>) -> u32 {
        let id = material.as_ref().map(Gd::instance_id);
        if let Some(index) = self
            .materials
            .iter()
            .position(|known| known.as_ref().map(Gd::instance_id) == id)
        {
            return index as u32;
        }
        self.materials.push(material);
        (self.materials.len() - 1) as u32
    }

    pub(crate) fn into_list(self) -> Vec<Option<Gd<Material>>> {
        self.materials
    }
}

/// Gives each distinct fluid of a library an index, by object.
#[derive(Default)]
pub(crate) struct FluidIndexer {
    fluids: Vec<Gd<VoxelBlockyFluidGD>>,
}

impl FluidIndexer {
    /// The index of `fluid`, or `None` when the library is full.
    pub(crate) fn get_or_create_index(&mut self, fluid: &Gd<VoxelBlockyFluidGD>) -> Option<u8> {
        if let Some(index) = self
            .fluids
            .iter()
            .position(|known| known.instance_id() == fluid.instance_id())
        {
            return Some(index as u8);
        }
        // Index 255 means "no fluid".
        if self.fluids.len() >= u8::MAX as usize {
            return None;
        }
        self.fluids.push(fluid.clone());
        Some((self.fluids.len() - 1) as u8)
    }

    pub(crate) fn fluids(&self) -> &[Gd<VoxelBlockyFluidGD>] {
        &self.fluids
    }
}

// ---------------------------------------------------------------------------
// VoxelBlockyModelCubeGD
// ---------------------------------------------------------------------------

/// A cube model: a voxel-sized cube whose six faces each show a tile of a
/// texture atlas. Shorter than a voxel with `height`.
///
/// Besides its own members, it carries the whole `VoxelBlockyModel` surface
/// upstream's classes inherit (see the module docs). The six tiles are also
/// the dynamic properties `tile_left`, `tile_right`, `tile_bottom`,
/// `tile_top`, `tile_back` and `tile_front`, which upstream saves in scenes.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelBlockyModelCube)]
pub struct VoxelBlockyModelCubeGD {
    base: Base<Resource>,
    common: BlockyModelCommon,
    /// Reference size of the texture atlas, in tiles (upstream default 16x16).
    atlas_size_in_tiles_value: Vector2i,
    /// Height of the cube within its voxel (upstream default 1.0).
    height_value: f32,
    /// The atlas cell of each face, in `Side` order.
    tiles: [Vector2i; 6],
    #[export]
    #[var(get = get_color, set = set_color)]
    color: PhantomVar<Color>,
    #[export]
    #[var(get = get_transparency_index, set = set_transparency_index)]
    transparency_index: PhantomVar<i32>,
    #[export]
    #[var(get = get_culls_neighbors, set = set_culls_neighbors)]
    culls_neighbors: PhantomVar<bool>,
    #[export]
    #[var(get = is_random_tickable, set = set_random_tickable)]
    random_tickable: PhantomVar<bool>,
    #[export]
    #[var(hint = LAYERS_3D_PHYSICS, get = get_tags_mask, set = set_tags_mask)]
    tags_mask: PhantomVar<i32>,
    #[export]
    #[var(get = get_lod_skirts_enabled, set = set_lod_skirts_enabled)]
    lod_skirts_enabled: PhantomVar<bool>,
    #[export_group(name = "Box collision")]
    #[export]
    #[var(get = get_collision_aabbs, set = set_collision_aabbs)]
    collision_aabbs: PhantomVar<Array<Aabb>>,
    #[export]
    #[var(hint = LAYERS_3D_PHYSICS, get = get_collision_mask, set = set_collision_mask)]
    collision_mask: PhantomVar<i32>,
    #[export]
    #[var(hint = RANGE, hint_string = "0.001,1,0.001", get = get_height, set = set_height)]
    height: PhantomVar<f32>,
    #[export]
    #[var(get = get_atlas_size_in_tiles, set = set_atlas_size_in_tiles)]
    atlas_size_in_tiles: PhantomVar<Vector2i>,
    #[export]
    #[var(hint = RANGE, hint_string = "0,24", get = get_mesh_ortho_rotation_index, set = set_mesh_ortho_rotation_index)]
    mesh_ortho_rotation_index: PhantomVar<i32>,
}

#[godot_api]
impl IResource for VoxelBlockyModelCubeGD {
    fn init(base: Base<Resource>) -> Self {
        let mut common = BlockyModelCommon::with_unit_box();
        common.set_surface_count(1);
        Self {
            base,
            common,
            atlas_size_in_tiles_value: Vector2i::new(16, 16),
            height_value: 1.0,
            tiles: [Vector2i::ZERO; 6],
            collision_aabbs: PhantomVar::default(),
            collision_mask: PhantomVar::default(),
            color: PhantomVar::default(),
            culls_neighbors: PhantomVar::default(),
            lod_skirts_enabled: PhantomVar::default(),
            random_tickable: PhantomVar::default(),
            tags_mask: PhantomVar::default(),
            transparency_index: PhantomVar::default(),
            atlas_size_in_tiles: PhantomVar::default(),
            height: PhantomVar::default(),
            mesh_ortho_rotation_index: PhantomVar::default(),
        }
    }

    fn on_get_property_list(&mut self) -> Vec<PropertyInfo> {
        let mut list = vec![
            PropertyInfo::new_group("Cube tiles", "tile_"),
            PropertyInfo::new_export::<Vector2i>("tile_left"),
            PropertyInfo::new_export::<Vector2i>("tile_right"),
            PropertyInfo::new_export::<Vector2i>("tile_bottom"),
            PropertyInfo::new_export::<Vector2i>("tile_top"),
            PropertyInfo::new_export::<Vector2i>("tile_back"),
            PropertyInfo::new_export::<Vector2i>("tile_front"),
        ];
        list.extend(self.common.property_list());
        list
    }

    fn on_get(&self, property: StringName) -> Option<Variant> {
        match tile_side(&property) {
            Some(side) => Some(self.tiles[side].to_variant()),
            None => self.common.get_property(&property),
        }
    }

    fn on_set(&mut self, property: StringName, value: Variant) -> bool {
        match tile_side(&property) {
            Some(side) => {
                match Vector2i::try_from_variant(&value) {
                    // Upstream clamps, rather than refuses, a tile outside the atlas.
                    Ok(position) => self.tiles[side] = nonnegative_tile(position),
                    Err(_) => godot_error!("VoxelBlockyModelCube: {property} must be a Vector2i"),
                }
                true
            }
            None => self.common.set_property(&property, value),
        }
    }
}

/// A tile moved into the atlas when it lies outside it: upstream clamps each
/// coordinate to zero rather than refusing it.
fn nonnegative_tile(position: Vector2i) -> Vector2i {
    Vector2i::new(position.x.max(0), position.y.max(0))
}

/// The face a `tile_*` property names, in `Side` order.
fn tile_side(property: &StringName) -> Option<usize> {
    match property.to_string().as_str() {
        "tile_left" => Some(0),
        "tile_right" => Some(1),
        "tile_bottom" => Some(2),
        "tile_top" => Some(3),
        "tile_back" => Some(4),
        "tile_front" => Some(5),
        _ => None,
    }
}

#[rustfmt::skip]
blocky_model_items!(
    VoxelBlockyModelCubeGD,
    /// The atlas cell `side` shows (one of the `SIDE_*` constants). An
    /// unknown side reads as the first tile of the atlas.
    #[func]
    fn get_tile(&self, side: i32) -> Vector2i {
        usize::try_from(side)
            .ok()
            .filter(|side| *side < 6)
            .map_or(Vector2i::ZERO, |side| self.tiles[side])
    }
    /// Show atlas cell `position` on `side` (one of the `SIDE_*` constants).
    #[func]
    fn set_tile(&mut self, side: i32, position: Vector2i) {
        let Some(side) = usize::try_from(side).ok().filter(|side| *side < 6) else {
            godot_error!("VoxelBlockyModelCube.set_tile: side must be one of the SIDE_* constants");
            return;
        };
        // Upstream clamps, rather than refuses, a tile outside the atlas.
        let position = nonnegative_tile(position);
        if self.tiles[side] != position {
            self.tiles[side] = position;
            self.base_mut().emit_changed();
        }
    }
    /// Reference size of the texture atlas, in tiles. It decides the texture
    /// coordinates the faces get from their tiles. Use (1, 1) when every
    /// face shows the same whole texture.
    #[func]
    fn get_atlas_size_in_tiles(&self) -> Vector2i {
        self.atlas_size_in_tiles_value
    }
    #[func]
    fn set_atlas_size_in_tiles(&mut self, size: Vector2i) {
        if size.x < 1 || size.y < 1 {
            godot_error!(
                "VoxelBlockyModelCube.set_atlas_size_in_tiles: the atlas must have at least one tile on each axis"
            );
            return;
        }
        self.atlas_size_in_tiles_value = size;
        self.base_mut().emit_changed();
    }
    /// Height of the cube within its voxel, in `0.01..=1.0`. The first
    /// collision box follows it.
    #[func]
    fn get_height(&self) -> f32 {
        self.height_value
    }
    #[func]
    fn set_height(&mut self, height: f32) {
        // Upstream clamps the same way. A height that is not a number could
        // not be clamped, so it restores the default.
        let height = if height.is_finite() {
            height.clamp(0.01, 1.0)
        } else {
            1.0
        };
        self.height_value = height;
        if !self.common.collision_aabbs.is_empty() {
            // The collision box matches the cube.
            self.common
                .collision_aabbs
                .set(0, Aabb::new(Vector3::ZERO, Vector3::new(1.0, height, 1.0)));
        }
        self.base_mut().emit_changed();
    }
);

impl VoxelBlockyModelCubeGD {
    /// Set the color from Rust, as `color` does. Used by
    /// `VoxelBlockyLibrary.add_solid_model`.
    pub(crate) fn set_color_rgba(&mut self, r: f32, g: f32, b: f32, a: f32) {
        self.common.color = Color::from_rgba(r, g, b, a);
    }

    /// Bake the cube: one surface, each face on its tile of the atlas.
    fn bake(&self, materials: &mut MaterialIndexer) -> BakedModel {
        let color = CoreColor::new(
            self.common.color.r,
            self.common.color.g,
            self.common.color.b,
            self.common.color.a,
        );
        let tiles: [(i32, i32); 6] =
            std::array::from_fn(|side| (self.tiles[side].x, self.tiles[side].y));
        let atlas = self.atlas_size_in_tiles_value;
        let mut cube = voxel_core::meshers::blocky::make_cube_model(
            color,
            &tiles,
            (atlas.x.max(1), atlas.y.max(1)),
            self.height_value,
        );
        // The only way to give a cube a material is an override, since it has
        // no mesh: index it even when there is none, so the slot exists.
        let material = self
            .common
            .surfaces
            .first()
            .and_then(|surface| surface.material_override.clone());
        cube.model.surfaces[0].material_id = materials.get_or_create_index(material);
        voxel_core::meshers::blocky::rotate_model_ortho(
            &mut cube.model,
            usize::try_from(self.common.mesh_ortho_rotation_index)
                .ok()
                .filter(|index| *index < ORTHOGONAL_BASIS_COUNT)
                .unwrap_or(0),
        );
        self.common.bake_into(&mut cube, materials);
        cube
    }
}

// ---------------------------------------------------------------------------
// VoxelBlockyModelEmptyGD
// ---------------------------------------------------------------------------

/// The empty model: the air other models are placed in. Conventionally the
/// first model of a `VoxelBlockyLibrary`. It carries the whole
/// `VoxelBlockyModel` surface upstream's classes inherit.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelBlockyModelEmpty)]
pub struct VoxelBlockyModelEmptyGD {
    base: Base<Resource>,
    common: BlockyModelCommon,
    #[export]
    #[var(get = get_color, set = set_color)]
    color: PhantomVar<Color>,
    #[export]
    #[var(get = get_transparency_index, set = set_transparency_index)]
    transparency_index: PhantomVar<i32>,
    #[export]
    #[var(get = get_culls_neighbors, set = set_culls_neighbors)]
    culls_neighbors: PhantomVar<bool>,
    #[export]
    #[var(get = is_random_tickable, set = set_random_tickable)]
    random_tickable: PhantomVar<bool>,
    #[export]
    #[var(hint = LAYERS_3D_PHYSICS, get = get_tags_mask, set = set_tags_mask)]
    tags_mask: PhantomVar<i32>,
    #[export]
    #[var(get = get_lod_skirts_enabled, set = set_lod_skirts_enabled)]
    lod_skirts_enabled: PhantomVar<bool>,
    #[export_group(name = "Box collision")]
    #[export]
    #[var(get = get_collision_aabbs, set = set_collision_aabbs)]
    collision_aabbs: PhantomVar<Array<Aabb>>,
    #[export]
    #[var(hint = LAYERS_3D_PHYSICS, get = get_collision_mask, set = set_collision_mask)]
    collision_mask: PhantomVar<i32>,
}

#[godot_api]
impl IResource for VoxelBlockyModelEmptyGD {
    fn init(base: Base<Resource>) -> Self {
        Self::with_common(base, BlockyModelCommon::new())
    }

    fn on_get_property_list(&mut self) -> Vec<PropertyInfo> {
        self.common.property_list()
    }

    fn on_get(&self, property: StringName) -> Option<Variant> {
        self.common.get_property(&property)
    }

    fn on_set(&mut self, property: StringName, value: Variant) -> bool {
        self.common.set_property(&property, value)
    }
}

#[rustfmt::skip]
blocky_model_items!(VoxelBlockyModelEmptyGD,);

impl VoxelBlockyModelEmptyGD {
    fn with_common(base: Base<Resource>, common: BlockyModelCommon) -> Self {
        Self {
            base,
            common,
            collision_aabbs: PhantomVar::default(),
            collision_mask: PhantomVar::default(),
            color: PhantomVar::default(),
            culls_neighbors: PhantomVar::default(),
            lod_skirts_enabled: PhantomVar::default(),
            random_tickable: PhantomVar::default(),
            tags_mask: PhantomVar::default(),
            transparency_index: PhantomVar::default(),
        }
    }

    /// Bake the empty model: no geometry and no collision.
    fn bake(&self) -> BakedModel {
        BakedModel::default()
    }
}

// ---------------------------------------------------------------------------
// VoxelBlockyModelMeshGD
// ---------------------------------------------------------------------------

/// A model baked from a mesh: triangles on the faces of the voxel become
/// faces that cull their neighbors, the rest is interior geometry. Without a
/// mesh it is an empty model.
///
/// It carries the whole `VoxelBlockyModel` surface upstream's classes inherit
/// (see the module docs).
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelBlockyModelMesh)]
pub struct VoxelBlockyModelMeshGD {
    base: Base<Resource>,
    common: BlockyModelCommon,
    /// The mesh, `None` until assigned.
    mesh_resource: Option<Gd<Mesh>>,
    /// Whether occluded side geometry is cut away (upstream default false).
    side_cutout_enabled_value: bool,
    /// Margin below which a vertex counts as lying on a voxel side (upstream
    /// default 0.001).
    side_vertex_tolerance_value: f32,
    #[export]
    #[var(get = get_color, set = set_color)]
    color: PhantomVar<Color>,
    #[export]
    #[var(get = get_transparency_index, set = set_transparency_index)]
    transparency_index: PhantomVar<i32>,
    #[export]
    #[var(get = get_culls_neighbors, set = set_culls_neighbors)]
    culls_neighbors: PhantomVar<bool>,
    #[export]
    #[var(get = is_random_tickable, set = set_random_tickable)]
    random_tickable: PhantomVar<bool>,
    #[export]
    #[var(hint = LAYERS_3D_PHYSICS, get = get_tags_mask, set = set_tags_mask)]
    tags_mask: PhantomVar<i32>,
    #[export]
    #[var(get = get_lod_skirts_enabled, set = set_lod_skirts_enabled)]
    lod_skirts_enabled: PhantomVar<bool>,
    #[export_group(name = "Box collision")]
    #[export]
    #[var(get = get_collision_aabbs, set = set_collision_aabbs)]
    collision_aabbs: PhantomVar<Array<Aabb>>,
    #[export]
    #[var(hint = LAYERS_3D_PHYSICS, get = get_collision_mask, set = set_collision_mask)]
    collision_mask: PhantomVar<i32>,
    #[export]
    #[var(hint = RESOURCE_TYPE, hint_string = "Mesh", get = get_mesh, set = set_mesh)]
    mesh: PhantomVar<Option<Gd<Mesh>>>,
    #[export]
    #[var(hint = RANGE, hint_string = "0,24", get = get_mesh_ortho_rotation_index, set = set_mesh_ortho_rotation_index)]
    mesh_ortho_rotation_index: PhantomVar<i32>,
    #[export]
    #[var(hint = RANGE, hint_string = "0,1,0.0001", get = get_side_vertex_tolerance, set = set_side_vertex_tolerance)]
    side_vertex_tolerance: PhantomVar<f32>,
    #[export]
    #[var(get = is_side_cutout_enabled, set = set_side_cutout_enabled)]
    side_cutout_enabled: PhantomVar<bool>,
}

#[godot_api]
impl IResource for VoxelBlockyModelMeshGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            common: BlockyModelCommon::new(),
            mesh_resource: None,
            side_cutout_enabled_value: false,
            side_vertex_tolerance_value: voxel_core::meshers::blocky::DEFAULT_SIDE_VERTEX_TOLERANCE,
            collision_aabbs: PhantomVar::default(),
            collision_mask: PhantomVar::default(),
            color: PhantomVar::default(),
            culls_neighbors: PhantomVar::default(),
            lod_skirts_enabled: PhantomVar::default(),
            random_tickable: PhantomVar::default(),
            tags_mask: PhantomVar::default(),
            transparency_index: PhantomVar::default(),
            mesh: PhantomVar::default(),
            mesh_ortho_rotation_index: PhantomVar::default(),
            side_cutout_enabled: PhantomVar::default(),
            side_vertex_tolerance: PhantomVar::default(),
        }
    }

    fn on_get_property_list(&mut self) -> Vec<PropertyInfo> {
        self.common.property_list()
    }

    fn on_get(&self, property: StringName) -> Option<Variant> {
        self.common.get_property(&property)
    }

    fn on_set(&mut self, property: StringName, value: Variant) -> bool {
        self.common.set_property(&property, value)
    }
}

/// Most vertices a baked mesh may have, over all of its surfaces.
const MAX_BAKED_MESH_VERTICES: usize = 65_536;

/// Read the surfaces of `mesh` as geometry to bake, with the material of each
/// (upstream bakes at most [`MAX_SURFACES`]). Reports what cannot be baked
/// and leaves it out, as upstream does.
fn mesh_surfaces(
    mesh: &Gd<Mesh>,
) -> Vec<(
    voxel_core::meshers::blocky::MeshGeometry,
    Option<Gd<Material>>,
)> {
    use godot::classes::mesh::ArrayType;
    let surface_count = mesh.get_surface_count();
    if surface_count as usize > MAX_SURFACES {
        godot_warn!(
            "VoxelBlockyModelMesh: the mesh has more than {MAX_SURFACES} surfaces; the extra ones are not baked"
        );
    }
    let mut surfaces = Vec::new();
    for surface_index in 0..surface_count.min(MAX_SURFACES as i32) {
        let arrays = mesh.surface_get_arrays(surface_index);
        let array_index = |kind: ArrayType| usize::try_from(kind.ord()).unwrap_or(0);
        let Some(vertices) = arrays
            .get(array_index(ArrayType::VERTEX))
            .and_then(|value| value.try_to::<PackedVector3Array>().ok())
        else {
            godot_error!("VoxelBlockyModelMesh: surface {surface_index} has no vertex array; it is not baked");
            continue;
        };
        let Some(indices) = arrays
            .get(array_index(ArrayType::INDEX))
            .and_then(|value| value.try_to::<PackedInt32Array>().ok())
            .filter(|indices| !indices.is_empty())
        else {
            godot_error!(
                "VoxelBlockyModelMesh: surface {surface_index} has no index buffer; indexed meshes are expected, it is not baked"
            );
            continue;
        };
        let Some(normals) = arrays
            .get(array_index(ArrayType::NORMAL))
            .and_then(|value| value.try_to::<PackedVector3Array>().ok())
            .filter(|normals| normals.len() == vertices.len())
        else {
            godot_error!(
                "VoxelBlockyModelMesh: surface {surface_index} is missing normals, which baking does not support; it is not baked"
            );
            continue;
        };
        if vertices.is_empty() {
            godot_error!(
                "VoxelBlockyModelMesh: surface {surface_index} is empty; use VoxelBlockyModelEmpty for an empty model"
            );
            continue;
        }
        if vertices.len() > MAX_BAKED_MESH_VERTICES || indices.len() % 3 != 0 {
            godot_error!(
                "VoxelBlockyModelMesh: surface {surface_index} is too large or its index count is not a multiple of 3; it is not baked"
            );
            continue;
        }
        if indices
            .as_slice()
            .iter()
            .any(|index| *index < 0 || *index as usize >= vertices.len())
        {
            godot_error!("VoxelBlockyModelMesh: surface {surface_index} has an index outside its vertices; it is not baked");
            continue;
        }
        let uvs = arrays
            .get(array_index(ArrayType::TEX_UV))
            .and_then(|value| value.try_to::<PackedVector2Array>().ok())
            .filter(|uvs| uvs.len() == vertices.len())
            .unwrap_or_default();
        let tangents = arrays
            .get(array_index(ArrayType::TANGENT))
            .and_then(|value| value.try_to::<PackedFloat32Array>().ok())
            .filter(|tangents| tangents.len() == vertices.len() * 4)
            .unwrap_or_default();
        let mut geometry = voxel_core::meshers::blocky::MeshGeometry::default();
        for index in 0..vertices.len() {
            let (vertex, normal, uv) = (vertices[index], normals[index], uvs[index]);
            geometry
                .positions
                .push(Vector3f::new(vertex.x, vertex.y, vertex.z));
            geometry
                .normals
                .push(Vector3f::new(normal.x, normal.y, normal.z));
            geometry
                .uvs
                .push(voxel_core::math::Vector2f::new(uv.x, uv.y));
        }
        geometry.indices.extend_from_slice(indices.as_slice());
        geometry.tangents.extend_from_slice(tangents.as_slice());
        surfaces.push((geometry, mesh.surface_get_material(surface_index)));
    }
    surfaces
}

#[rustfmt::skip]
blocky_model_items!(
    VoxelBlockyModelMeshGD,
    /// The mesh the model is baked from. Its triangles within the unit cube
    /// become the model; `None` makes the model empty.
    #[func]
    fn get_mesh(&self) -> Option<Gd<Mesh>> {
        self.mesh_resource.clone()
    }
    #[func]
    fn set_mesh(&mut self, mesh: Option<Gd<Mesh>>) {
        // One material override and one collision switch per surface.
        self.common.set_surface_count(
            mesh.as_ref()
                .map_or(0, |mesh| mesh.get_surface_count() as usize),
        );
        self.mesh_resource = mesh;
        self.base_mut().emit_changed();
    }
    /// Whether geometry hidden by a neighboring model is cut away (upstream
    /// default false).
    #[func]
    fn is_side_cutout_enabled(&self) -> bool {
        self.side_cutout_enabled_value
    }
    #[func]
    fn set_side_cutout_enabled(&mut self, enabled: bool) {
        self.side_cutout_enabled_value = enabled;
        self.base_mut().emit_changed();
    }
    /// Margin below which a vertex counts as lying on a voxel side (upstream
    /// default 0.001).
    #[func]
    fn get_side_vertex_tolerance(&self) -> f32 {
        self.side_vertex_tolerance_value
    }
    #[func]
    fn set_side_vertex_tolerance(&mut self, tolerance: f32) {
        if !tolerance.is_finite() || !(0.0..0.5).contains(&tolerance) {
            godot_error!(
                "VoxelBlockyModelMesh.set_side_vertex_tolerance: the tolerance must be in 0.0..0.5, a voxel is 1 wide"
            );
            return;
        }
        self.side_vertex_tolerance_value = tolerance;
        self.base_mut().emit_changed();
    }
);

impl VoxelBlockyModelMeshGD {
    /// Bake the mesh. Each surface keeps its own material unless overridden.
    fn bake(&self, materials: &mut MaterialIndexer) -> BakedModel {
        let Some(mesh) = self.mesh_resource.as_ref() else {
            // No mesh: an empty model.
            return BakedModel::default();
        };
        let surfaces = mesh_surfaces(mesh);
        let geometries: Vec<&voxel_core::meshers::blocky::MeshGeometry> =
            surfaces.iter().map(|(geometry, _)| geometry).collect();
        let ortho_rotation = usize::try_from(self.common.mesh_ortho_rotation_index)
            .ok()
            .filter(|index| *index < ORTHOGONAL_BASIS_COUNT)
            .unwrap_or(0);
        let mut baked = voxel_core::meshers::blocky::bake_mesh_surfaces(
            &geometries,
            ortho_rotation,
            self.side_vertex_tolerance_value,
            self.side_cutout_enabled_value,
        );
        for (surface_index, (_, material)) in surfaces.iter().enumerate() {
            // An empty material is "the default material", which gets a slot too.
            baked.model.surfaces[surface_index].material_id =
                materials.get_or_create_index(material.clone());
        }
        self.common.bake_into(&mut baked, materials);
        baked
    }
}

// ---------------------------------------------------------------------------
// VoxelBlockyModelFluidGD
// ---------------------------------------------------------------------------

/// One state of a fluid: a `VoxelBlockyFluid` at a level. Fluids are not
/// meshed in this port yet, so the model bakes its data without geometry.
///
/// It carries the whole `VoxelBlockyModel` surface upstream's classes inherit
/// (see the module docs).
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelBlockyModelFluid)]
pub struct VoxelBlockyModelFluidGD {
    base: Base<Resource>,
    common: BlockyModelCommon,
    /// The fluid this model is a state of, `None` until assigned.
    fluid_resource: Option<Gd<VoxelBlockyFluidGD>>,
    /// How much of the voxel the fluid fills (upstream default 0).
    level_value: i32,
    #[export]
    #[var(get = get_color, set = set_color)]
    color: PhantomVar<Color>,
    #[export]
    #[var(get = get_transparency_index, set = set_transparency_index)]
    transparency_index: PhantomVar<i32>,
    #[export]
    #[var(get = get_culls_neighbors, set = set_culls_neighbors)]
    culls_neighbors: PhantomVar<bool>,
    #[export]
    #[var(get = is_random_tickable, set = set_random_tickable)]
    random_tickable: PhantomVar<bool>,
    #[export]
    #[var(hint = LAYERS_3D_PHYSICS, get = get_tags_mask, set = set_tags_mask)]
    tags_mask: PhantomVar<i32>,
    #[export]
    #[var(get = get_lod_skirts_enabled, set = set_lod_skirts_enabled)]
    lod_skirts_enabled: PhantomVar<bool>,
    #[export_group(name = "Box collision")]
    #[export]
    #[var(get = get_collision_aabbs, set = set_collision_aabbs)]
    collision_aabbs: PhantomVar<Array<Aabb>>,
    #[export]
    #[var(hint = LAYERS_3D_PHYSICS, get = get_collision_mask, set = set_collision_mask)]
    collision_mask: PhantomVar<i32>,
    #[export]
    #[var(hint = RESOURCE_TYPE, hint_string = "VoxelBlockyFluid", get = get_fluid, set = set_fluid)]
    fluid: PhantomVar<Option<Gd<VoxelBlockyFluidGD>>>,
    #[export]
    #[var(get = get_level, set = set_level)]
    level: PhantomVar<i32>,
}

#[godot_api]
impl IResource for VoxelBlockyModelFluidGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            common: BlockyModelCommon::new(),
            fluid_resource: None,
            level_value: 0,
            collision_aabbs: PhantomVar::default(),
            collision_mask: PhantomVar::default(),
            color: PhantomVar::default(),
            culls_neighbors: PhantomVar::default(),
            lod_skirts_enabled: PhantomVar::default(),
            random_tickable: PhantomVar::default(),
            tags_mask: PhantomVar::default(),
            transparency_index: PhantomVar::default(),
            fluid: PhantomVar::default(),
            level: PhantomVar::default(),
        }
    }

    fn on_get_property_list(&mut self) -> Vec<PropertyInfo> {
        self.common.property_list()
    }

    fn on_get(&self, property: StringName) -> Option<Variant> {
        self.common.get_property(&property)
    }

    fn on_set(&mut self, property: StringName, value: Variant) -> bool {
        self.common.set_property(&property, value)
    }
}

/// Amount of fluid levels a model can have.
pub(crate) const MAX_FLUID_LEVELS: i64 = 256;

#[rustfmt::skip]
blocky_model_items!(
    VoxelBlockyModelFluidGD,
    /// Most fluid levels a model can have.
    #[constant]
    const MAX_LEVELS: i64 = MAX_FLUID_LEVELS;
    /// The fluid this model is a state of, or `None`.
    #[func]
    fn get_fluid(&self) -> Option<Gd<VoxelBlockyFluidGD>> {
        self.fluid_resource.clone()
    }
    #[func]
    fn set_fluid(&mut self, fluid: Option<Gd<VoxelBlockyFluidGD>>) {
        self.fluid_resource = fluid;
        self.base_mut().emit_changed();
    }
    /// How much of the voxel the fluid fills: usually how much fluid it
    /// contains, from 0 to `MAX_LEVELS` - 1 (upstream default 0).
    #[func]
    fn get_level(&self) -> i32 {
        self.level_value
    }
    #[func]
    fn set_level(&mut self, level: i32) {
        self.level_value = level.clamp(0, MAX_FLUID_LEVELS as i32 - 1);
        self.base_mut().emit_changed();
    }
);

impl VoxelBlockyModelFluidGD {
    /// Bake the fluid model. Matches upstream `bake_fluid_model`, without
    /// the geometry: the top side stays open for the fluid's surface.
    fn bake(&self, materials: &mut MaterialIndexer, fluids: &mut FluidIndexer) -> BakedModel {
        let mut baked = BakedModel::default();
        let Some(fluid) = self.fluid_resource.clone() else {
            godot_error!("VoxelBlockyModelFluid: the model has no fluid assigned");
            return baked;
        };
        let Some(index) = fluids.get_or_create_index(&fluid) else {
            godot_error!("VoxelBlockyLibrary: it cannot hold more fluids");
            return baked;
        };
        baked.fluid_index = index;
        baked.empty = false;
        baked.fluid_level = self.level_value.clamp(0, MAX_FLUID_LEVELS as i32 - 1) as u8;
        // The top side is decided at meshing time.
        baked.model.empty_sides_mask = 1 << 3;
        baked.model.surface_count = 1;
        baked.model.surfaces[0].material_id =
            materials.get_or_create_index(fluid.bind().material_resource.clone());
        // Mesh colliders are for solid stuff.
        baked.model.surfaces[0].collision_enabled = false;
        self.common.bake_into(&mut baked, materials);
        baked
    }
}

// ---------------------------------------------------------------------------
// VoxelBlockyFluidGD
// ---------------------------------------------------------------------------

/// A fluid: the material its models share and how they flow.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelBlockyFluid)]
pub struct VoxelBlockyFluidGD {
    base: Base<Resource>,
    /// Whether fluid flowing downwards takes a pushed-down shape (upstream
    /// default false).
    dip_when_flowing_down_value: bool,
    /// The material of every state of the fluid, `None` until assigned.
    pub(crate) material_resource: Option<Gd<Material>>,
    #[export]
    #[var(hint = RESOURCE_TYPE, hint_string = "BaseMaterial3D,ShaderMaterial", get = get_material, set = set_material)]
    material: PhantomVar<Option<Gd<Material>>>,
    #[export]
    #[var(get = get_dip_when_flowing_down, set = set_dip_when_flowing_down)]
    dip_when_flowing_down: PhantomVar<bool>,
}

#[godot_api]
impl IResource for VoxelBlockyFluidGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            dip_when_flowing_down_value: false,
            material_resource: None,
            dip_when_flowing_down: PhantomVar::default(),
            material: PhantomVar::default(),
        }
    }
}

#[godot_api]
impl VoxelBlockyFluidGD {
    /// Whether fluid flowing downwards takes a pushed-down shape, with
    /// steeper slopes (upstream default false).
    #[func]
    fn get_dip_when_flowing_down(&self) -> bool {
        self.dip_when_flowing_down_value
    }

    #[func]
    fn set_dip_when_flowing_down(&mut self, enabled: bool) {
        self.dip_when_flowing_down_value = enabled;
        self.base_mut().emit_changed();
    }

    /// The material of every state of the fluid, or `None`.
    #[func]
    fn get_material(&self) -> Option<Gd<Material>> {
        self.material_resource.clone()
    }

    #[func]
    fn set_material(&mut self, material: Option<Gd<Material>>) {
        self.material_resource = material;
        self.base_mut().emit_changed();
    }
}

impl VoxelBlockyFluidGD {
    /// Bake the fluid's own settings. Matches upstream `VoxelBlockyFluid::bake`,
    /// without the geometry.
    pub(crate) fn bake(
        &self,
        materials: &mut MaterialIndexer,
    ) -> voxel_core::meshers::blocky::BakedFluid {
        voxel_core::meshers::blocky::BakedFluid {
            material_id: materials.get_or_create_index(self.material_resource.clone()),
            dip_when_flowing_down: self.dip_when_flowing_down_value,
            ..Default::default()
        }
    }
}

// ---------------------------------------------------------------------------
// Baking a library
// ---------------------------------------------------------------------------

/// Bake one entry of a `VoxelBlockyLibrary`. A `None` or freed entry is the
/// empty model, which keeps the indices of the others. An entry that is no
/// blocky model is reported and baked as empty.
pub(crate) fn bake_model_resource(
    model: Option<&Gd<Resource>>,
    materials: &mut MaterialIndexer,
    fluids: &mut FluidIndexer,
) -> BakedModel {
    let Some(model) = model.filter(|model| model.is_instance_valid()) else {
        return BakedModel::default();
    };
    let model = model.clone();
    if let Ok(cube) = model.clone().try_cast::<VoxelBlockyModelCubeGD>() {
        return cube.bind().bake(materials);
    }
    if let Ok(mesh) = model.clone().try_cast::<VoxelBlockyModelMeshGD>() {
        return mesh.bind().bake(materials);
    }
    if let Ok(fluid) = model.clone().try_cast::<VoxelBlockyModelFluidGD>() {
        return fluid.bind().bake(materials, fluids);
    }
    if let Ok(empty) = model.clone().try_cast::<VoxelBlockyModelEmptyGD>() {
        return empty.bind().bake();
    }
    if let Ok(base) = model
        .clone()
        .try_cast::<crate::resources2::VoxelBlockyModelGD>()
    {
        // The bare base class has no geometry.
        let mut baked = BakedModel::default();
        base.bind().bake_into(&mut baked, materials);
        return baked;
    }
    godot_error!(
        "VoxelBlockyLibrary: every model must be a VoxelBlockyModel; this one is baked as empty"
    );
    BakedModel::default()
}

/// The registered classes a blocky model can have. The concrete kinds are
/// siblings of the base here rather than its subclasses, so a property taking
/// "a model" is typed `Resource` and checks the class instead.
pub(crate) const BLOCKY_MODEL_CLASSES: [&str; 5] = [
    "VoxelBlockyModel",
    "VoxelBlockyModelCube",
    "VoxelBlockyModelEmpty",
    "VoxelBlockyModelMesh",
    "VoxelBlockyModelFluid",
];
/// The same for the attributes of a `VoxelBlockyType`.
pub(crate) const BLOCKY_ATTRIBUTE_CLASSES: [&str; 5] = [
    "VoxelBlockyAttribute",
    "VoxelBlockyAttributeAxis",
    "VoxelBlockyAttributeCustom",
    "VoxelBlockyAttributeDirection",
    "VoxelBlockyAttributeRotation",
];

/// Whether `resource` is of one of `classes`, or of a script extending one.
fn is_one_of(resource: &Gd<Resource>, classes: &[&str]) -> bool {
    let class = resource.get_class().to_string();
    classes.iter().any(|base| {
        class == *base
            || godot::classes::ClassDb::singleton().is_parent_class(*base, class.as_str())
    })
}

pub(crate) fn is_blocky_model(resource: &Gd<Resource>) -> bool {
    is_one_of(resource, &BLOCKY_MODEL_CLASSES)
}

pub(crate) fn is_blocky_attribute(resource: &Gd<Resource>) -> bool {
    is_one_of(resource, &BLOCKY_ATTRIBUTE_CLASSES)
}

pub(crate) struct BakedBlockyLibrary {
    pub library: Arc<BakedLibrary>,
    /// `None` where a surface uses the terrain's own material.
    pub materials: Vec<Option<Gd<Material>>>,
}
