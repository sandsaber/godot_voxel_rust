//! Godot `VoxelTool` class family: `VoxelTool`, `VoxelToolBuffer`,
//! `VoxelToolTerrain` and `VoxelToolLodTerrain`.
//!
//! gdext 0.5 cannot make one custom class inherit another, so the four
//! canonical names register as sibling `RefCounted` classes instead of a
//! Godot-side `is-a` chain. They share the whole canonical `VoxelTool`
//! surface: [`voxel_tool_api`] generates it over a per-class
//! [`ToolOpsHost`], which binds the core `VoxelToolOps` engine to the class'
//! target (a buffer, a `VoxelTerrain` or a `VoxelLodTerrain`).

use godot::builtin::{
    Aabb, Color as ColorGd, Transform3D as Transform3DGd, Vector3i as Vector3iGd,
    Vector4i as Vector4iGd,
};
use godot::classes::{Material, RefCounted, ShaderMaterial};
use godot::prelude::*;
use std::sync::Arc;
use voxel_core::edition::voxel_tool::{
    color_to_u16, color_to_u16_weights, color_to_u32, normalize_color, u16_indices_to_vec4i,
    u16_weights_to_color, vec4i_to_u16_indices, BufferToolAccess, ToolInputError, ToolMode,
    VoxelToolOps, VoxelToolState,
};
use voxel_core::edition::voxel_tool::{raycast_sdf, raycast_world, RaycastTarget, SdfRayHit};
use voxel_core::edition::voxel_tool_terrain::{
    run_blocky_random_tick, ToolRandom, VoxelTerrainToolAccess,
};
use voxel_core::math::vector3::math as v3;
use voxel_core::math::{Basis3f, Box3i, Color, Transform3f, Vector3f, Vector3i, Vector4i};
use voxel_core::meshers::blocky::BakedLibrary;
use voxel_core::storage::voxel_buffer::MAX_CHANNELS;

use crate::resources2::{VoxelLodTerrainGD, VoxelMeshSDFGD};
use crate::terrain::VoxelTerrain;
use crate::voxel_buffer::{VoxelBufferGD, VoxelRaycastResultGD};

/// Why a tool could not reach its target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolBindingError {
    /// The base class, which edits nothing.
    NoTarget,
    /// The bound terrain node is gone or not ready yet.
    TerrainUnavailable,
    /// The terrain does not use `VoxelMesherBlocky` with a library.
    NoBlockyLibrary,
}

fn report_binding_error(error: ToolBindingError) {
    match error {
        ToolBindingError::NoTarget => {
            godot_error!("VoxelTool: not implemented; get a tool from a buffer or terrain");
        }
        ToolBindingError::TerrainUnavailable => {
            godot_error!("VoxelTool: the bound terrain is not in the tree or not ready");
        }
        ToolBindingError::NoBlockyLibrary => {
            godot_error!(
                "VoxelTool: this requires a terrain using VoxelMesherBlocky with a library"
            );
        }
    }
}

/// What the voxels of a terrain collide as, which its mesher decides.
pub(crate) enum TerrainCollision {
    /// Blocky models: the collision boxes each model lists.
    Blocky(Arc<BakedLibrary>),
    /// A full unit cube for every voxel whose channel is not zero.
    FullCubes { channel: usize },
    /// A smooth surface, which has no box to give: it moves freely and stops
    /// rays at its surface.
    Smooth,
}

impl TerrainCollision {
    /// What the voxels of `resource`, the mesher a terrain uses, collide as.
    pub(crate) fn of_mesher(resource: Option<&Gd<Resource>>) -> TerrainCollision {
        use crate::resources::{VoxelMesherBlockyGD, VoxelMesherCubesGD};
        if let Some(resource) = resource {
            if let Ok(mesher) = resource.clone().try_cast::<VoxelMesherBlockyGD>() {
                // Without a library nothing can be hit, as without a mesher.
                return mesher
                    .bind()
                    .blocky_bake()
                    .map_or(TerrainCollision::Smooth, |bake| {
                        TerrainCollision::Blocky(bake.library.clone())
                    });
            }
            if let Ok(mesher) = resource.clone().try_cast::<VoxelMesherCubesGD>() {
                return TerrainCollision::FullCubes {
                    channel: mesher.bind().color_channel(),
                };
            }
        }
        TerrainCollision::Smooth
    }

    pub(crate) fn raycast_target(&self) -> RaycastTarget<'_> {
        match self {
            TerrainCollision::Blocky(library) => RaycastTarget::Blocky(library),
            TerrainCollision::FullCubes { channel } => {
                RaycastTarget::FullCubes { channel: *channel }
            }
            TerrainCollision::Smooth => RaycastTarget::Smooth,
        }
    }
}

/// Why a query against a terrain node could not run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TerrainQueryError {
    /// The node is neither a `VoxelTerrain` nor a `VoxelLodTerrain`.
    NotATerrain,
    /// The terrain is not in the tree yet, or has left it.
    NotReady,
}

/// Run `query` against the terrain `node`: read access to its voxels, what
/// they collide as, and the transform from its voxel space to the world.
pub(crate) fn with_terrain_query<R>(
    node: &Gd<Node>,
    query: impl FnOnce(
        &mut dyn voxel_core::edition::voxel_tool::VoxelToolAccess,
        TerrainCollision,
        &Transform3f,
    ) -> R,
) -> Result<R, TerrainQueryError> {
    use crate::resources2::VoxelLodTerrainGD;
    macro_rules! against {
        ($terrain:expr) => {{
            let mut terrain = $terrain;
            let to_world =
                to_core_transform(terrain.clone().upcast::<Node3D>().get_global_transform());
            let mut node = terrain.bind_mut();
            // The mesher decides what counts as a box.
            let collision = node.collision();
            node.read_voxels(|access| query(access, collision, &to_world))
                .ok_or(TerrainQueryError::NotReady)
        }};
    }
    if let Ok(terrain) = node.clone().try_cast::<VoxelTerrain>() {
        return against!(terrain);
    }
    if let Ok(terrain) = node.clone().try_cast::<VoxelLodTerrainGD>() {
        return against!(terrain);
    }
    Err(TerrainQueryError::NotATerrain)
}

/// The material of one floating chunk. The terrain's, unless its shader
/// takes the position of the voxels (`u_block_local_transform`): each chunk
/// then needs its own copy, placed where the chunk was.
fn chunk_material(
    material: Option<&Gd<Material>>,
    chunk_position: Vector3i,
) -> Option<Gd<Material>> {
    let material = material?;
    let Ok(shader_material) = material.clone().try_cast::<ShaderMaterial>() else {
        return Some(material.clone());
    };
    let takes_position = shader_material.get_shader().is_some_and(|shader| {
        shader
            .get_shader_uniform_list()
            .iter_shared()
            .any(|uniform| {
                uniform
                    .try_to::<VarDictionary>()
                    .ok()
                    .and_then(|uniform| uniform.get("name"))
                    == Some("u_block_local_transform".to_variant())
            })
    });
    if !takes_position {
        return Some(material.clone());
    }
    let mut own = shader_material.duplicate_resource();
    own.set_shader_parameter(
        "u_block_local_transform",
        &Transform3D::new(
            Basis::IDENTITY,
            Vector3::new(
                chunk_position.x as f32,
                chunk_position.y as f32,
                chunk_position.z as f32,
            ),
        )
        .to_variant(),
    );
    Some(own.upcast())
}

fn report_input_error(error: ToolInputError) {
    match error {
        ToolInputError::AreaNotEditable => {
            godot_warn!("VoxelTool: area not editable");
        }
        ToolInputError::RequiresSdfChannel => {
            godot_error!("VoxelTool: this operation requires `channel` to be SDF");
        }
        ToolInputError::InvalidChannel => {
            godot_error!("VoxelTool: invalid channel");
        }
        ToolInputError::NonFiniteInput => {
            godot_error!("VoxelTool: arguments must be finite");
        }
        ToolInputError::InvalidTextureIndex => {
            godot_error!("VoxelTool: texture index must be in 0..16");
        }
        ToolInputError::InvalidBlurRadius => {
            godot_error!("VoxelTool: blur radius must be in 1..=64");
        }
        ToolInputError::InvalidSphereRadius => {
            godot_error!("VoxelTool: sphere radius must be at least 0.01");
        }
        ToolInputError::TooFewPathPoints => {
            godot_error!("VoxelTool: a path needs 2 points");
        }
        ToolInputError::MismatchedPathLengths => {
            godot_error!("VoxelTool: `points` and `radii` must have the same length");
        }
        ToolInputError::InvalidMaskChannel => {
            godot_error!("VoxelTool: invalid mask channel");
        }
        ToolInputError::InvalidWritableValue => {
            godot_error!("VoxelTool: writable list values must be in 0..=65535");
        }
        ToolInputError::AreaSmallerThanBlurRadius => {
            godot_error!("VoxelTool: the area is smaller than twice the blur radius");
        }
        ToolInputError::EmptyStamp => {
            godot_error!("VoxelTool: the stamp buffer is empty");
        }
        ToolInputError::InvalidTickBatchCount => {
            godot_error!("VoxelTool: `batch_count` must be positive");
        }
        ToolInputError::InvalidTickVoxelCount => {
            godot_error!("VoxelTool: `voxel_count` must be non-negative");
        }
        ToolInputError::InvalidAreaSize => {
            godot_error!("VoxelTool: the area has a negative size");
        }
        ToolInputError::AllocationFailed => {
            godot_error!("VoxelTool: out of memory");
        }
        ToolInputError::EditFailed => {
            godot_error!("VoxelTool: the terrain could not apply the edit");
        }
        ToolInputError::MetadataUnsupported => {
            godot_error!("VoxelTool: this target cannot hold voxel metadata yet");
        }
        ToolInputError::InvalidTransform => {
            godot_error!("VoxelTool: the brush transform must be finite and invertible");
        }
        ToolInputError::BrushTooLarge => {
            godot_error!("VoxelTool: the brush covers too many voxels for one operation");
        }
        ToolInputError::GraphWithoutOutput => {
            godot_error!("VoxelTool: the graph has no SDF output, so it cannot be a brush");
        }
    }
}

/// A Godot AABB rounded outwards to the integer voxel box it covers.
fn core_area(area: Aabb) -> Box3i {
    let min = area.position;
    let max = area.position + area.size;
    Box3i::from_min_max(
        Vector3i::new(
            min.x.floor() as i32,
            min.y.floor() as i32,
            min.z.floor() as i32,
        ),
        Vector3i::new(
            max.x.ceil() as i32,
            max.y.ceil() as i32,
            max.z.ceil() as i32,
        ),
    )
}

fn to_core_vec3i(v: Vector3iGd) -> Vector3i {
    Vector3i::new(v.x, v.y, v.z)
}

pub(crate) fn to_core_vec3(v: Vector3) -> Vector3f {
    Vector3f::new(v.x, v.y, v.z)
}

/// A tool class that can bind the core brush engine to its target.
trait ToolOpsHost {
    fn tool_state(&self) -> &VoxelToolState;
    fn tool_state_mut(&mut self) -> &mut VoxelToolState;

    /// Run `operation` with the brush bound to this tool's target.
    fn with_tool_ops<R>(
        &mut self,
        operation: impl FnOnce(&mut VoxelToolOps<'_>) -> R,
    ) -> Result<R, ToolBindingError>;

    /// March a ray through the target. `origin` and `direction` are in voxel
    /// space. A buffer has no mesher to choose from, so its ray always walks
    /// the SDF channel.
    fn tool_raycast(
        &mut self,
        origin: Vector3f,
        direction: Vector3f,
        max_distance: f32,
        _collision_mask: u32,
        binary_search_iterations: u8,
        normal_enabled: bool,
    ) -> Option<SdfRayHit> {
        self.with_tool_ops(|ops| {
            raycast_sdf(
                ops.access(),
                origin,
                direction,
                max_distance,
                binary_search_iterations,
                normal_enabled,
            )
        })
        .ok()
        .flatten()
    }

    /// Steps of bisection refining each raycast hit.
    fn binary_search_iterations(&self) -> u8 {
        0
    }

    /// Data block size and the blocky library a terrain-backed tool edits
    /// with, when the terrain uses `VoxelMesherBlocky`.
    fn blocky_context(&mut self) -> Result<(i32, Arc<BakedLibrary>), ToolBindingError> {
        Err(ToolBindingError::NoBlockyLibrary)
    }
}

/// The canonical `VoxelTool` surface (upstream 5828cbeb: VoxelTool.xml) as
/// `#[func]` items. Since custom classes cannot inherit each other in gdext,
/// every concrete tool includes it. Hands the items to `$continue`, a macro
/// that wraps them in the class' single `#[godot_api]` block.
macro_rules! voxel_tool_funcs {
    ($ty:ty, $continue:ident) => {
        $continue!($ty, {
        /// How the brush combines with existing voxels: union.
        #[constant]
        const MODE_ADD: i64 = 0;
        /// How the brush combines with existing voxels: difference.
        #[constant]
        const MODE_REMOVE: i64 = 1;
        /// How the brush combines with existing voxels: replace.
        #[constant]
        const MODE_SET: i64 = 2;
        /// How the brush combines with existing voxels: paint a material.
        #[constant]
        const MODE_TEXTURE_PAINT: i64 = 3;

        // -------------------------------------------------------------
        // Properties
        // -------------------------------------------------------------

        /// Voxel value used by brushes on non-SDF channels.
        #[func]
        fn set_value(&mut self, v: i64) {
            self.tool_state_mut().value = v as u64;
        }

        #[func]
        fn get_value(&self) -> i64 {
            self.tool_state().value as i64
        }

        /// Edited channel, as a `VoxelBuffer.ChannelId` value.
        #[func]
        fn set_channel(&mut self, v: i32) {
            let result = usize::try_from(v)
                .map_err(|_| ToolInputError::InvalidChannel)
                .and_then(|channel| self.tool_state_mut().set_channel(channel));
            if let Err(error) = result {
                report_input_error(error);
            }
        }

        #[func]
        fn get_channel(&self) -> i32 {
            self.tool_state().channel_index() as i32
        }

        #[func]
        fn set_mode(&mut self, m: i32) {
            match ToolMode::from_index(m) {
                Some(mode) => self.tool_state_mut().set_mode(mode),
                None => {
                    godot_error!("VoxelTool.set_mode: unknown mode {m}");
                },
            }
        }

        #[func]
        fn get_mode(&self) -> i32 {
            self.tool_state().mode().index()
        }

        /// Value written by brushes in Remove mode on non-SDF channels.
        #[func]
        fn set_eraser_value(&mut self, v: i64) {
            self.tool_state_mut().eraser_value = v as u64;
        }

        #[func]
        fn get_eraser_value(&self) -> i64 {
            self.tool_state().eraser_value as i64
        }

        /// Multiplier applied to every shape's signed distance.
        #[func]
        fn set_sdf_scale(&mut self, scale: f32) {
            if let Err(error) = self.tool_state_mut().set_sdf_scale(scale) {
                report_input_error(error);
            }
        }

        #[func]
        fn get_sdf_scale(&self) -> f32 {
            self.tool_state().sdf_scale()
        }

        /// Blend factor of SDF brushes, in `0.0..=1.0`.
        #[func]
        fn set_sdf_strength(&mut self, strength: f32) {
            if let Err(error) = self.tool_state_mut().set_sdf_strength(strength) {
                report_input_error(error);
            }
        }

        #[func]
        fn get_sdf_strength(&self) -> f32 {
            self.tool_state().sdf_strength()
        }

        /// Material index painted by `MODE_TEXTURE_PAINT`, in `0..16`.
        #[func]
        fn set_texture_index(&mut self, index: i32) {
            if let Err(error) = self.tool_state_mut().set_texture_index(index) {
                report_input_error(error);
            }
        }

        #[func]
        fn get_texture_index(&self) -> i32 {
            self.tool_state().texture_index() as i32
        }

        #[func]
        fn set_texture_opacity(&mut self, opacity: f32) {
            if let Err(error) = self.tool_state_mut().set_texture_opacity(opacity) {
                report_input_error(error);
            }
        }

        #[func]
        fn get_texture_opacity(&self) -> f32 {
            self.tool_state().texture_opacity()
        }

        #[func]
        fn set_texture_falloff(&mut self, falloff: f32) {
            if let Err(error) = self.tool_state_mut().set_texture_falloff(falloff) {
                report_input_error(error);
            }
        }

        #[func]
        fn get_texture_falloff(&self) -> f32 {
            self.tool_state().texture_falloff()
        }

        // -------------------------------------------------------------
        // Voxel access and brushes
        // -------------------------------------------------------------

        #[func]
        fn get_voxel(&mut self, pos: Vector3iGd) -> i64 {
            self.read_tool(|ops| ops.get_voxel(to_core_vec3i(pos)), 0) as i64
        }

        #[func]
        fn get_voxel_f(&mut self, pos: Vector3iGd) -> f32 {
            self.read_tool(|ops| ops.get_voxel_f(to_core_vec3i(pos)), 0.0)
        }

        #[func]
        fn set_voxel(&mut self, pos: Vector3iGd, v: i64) {
            let position = to_core_vec3i(pos);
            self.run_tool_checked(|ops| ops.set_voxel(position, v as u64));
        }

        #[func]
        fn set_voxel_f(&mut self, pos: Vector3iGd, v: f32) {
            let position = to_core_vec3i(pos);
            self.run_tool_checked(|ops| ops.set_voxel_f(position, v));
        }

        /// Apply the brush mode at a single voxel.
        #[func]
        fn do_point(&mut self, pos: Vector3iGd) {
            let position = to_core_vec3i(pos);
            self.run_tool_checked(|ops| ops.do_point(position));
        }

        /// Attach `value` to the voxel at `pos`, or remove it when `value`
        /// is `null`. Values the storage cannot hold (objects, callables) are
        /// rejected.
        #[func]
        fn set_voxel_metadata(&mut self, pos: Vector3iGd, meta: Variant) {
            let position = to_core_vec3i(pos);
            match crate::voxel_buffer::metadata_from_variant(&meta) {
                Ok(value) => {
                    self.run_tool_checked(|ops| {
                        ops.set_voxel_metadata(position, (!value.is_nil()).then_some(value))
                    });
                }
                Err(error) => {
                    godot_error!("VoxelTool.set_voxel_metadata: {error}");
                },
            }
        }

        #[func]
        fn get_voxel_metadata(&mut self, pos: Vector3iGd) -> Variant {
            self.read_tool(
                |ops| {
                    ops.get_voxel_metadata(to_core_vec3i(pos))
                        .map(|value| crate::voxel_buffer::metadata_to_variant(&value))
                        .unwrap_or_else(Variant::nil)
                },
                Variant::nil(),
            )
        }

        /// Call `callback(position: Vector3i, metadata)` for every voxel of
        /// `voxel_area` (in voxels) holding metadata. Areas past
        /// 262 144 voxels are refused, so one call stays bounded.
        #[func]
        fn for_each_voxel_metadata_in_area(&mut self, voxel_area: Aabb, callback: Callable) {
            const MAX_VOXELS: i64 = 262_144;
            let cell = |component: f32| -> Option<i64> {
                let floored = (component as f64).floor();
                let in_range = f64::from(i32::MIN)..=f64::from(i32::MAX);
                in_range.contains(&floored).then(|| floored as i64)
            };
            let end = voxel_area.position + voxel_area.size;
            let bounds = (
                cell(voxel_area.position.x),
                cell(voxel_area.position.y),
                cell(voxel_area.position.z),
                cell(end.x),
                cell(end.y),
                cell(end.z),
            );
            let (min_x, min_y, min_z, end_x, end_y, end_z) = match bounds {
                (Some(min_x), Some(min_y), Some(min_z), Some(end_x), Some(end_y), Some(end_z)) => {
                    (min_x, min_y, min_z, end_x, end_y, end_z)
                }
                _ => {
                    godot_error!(
                        "VoxelTool.for_each_voxel_metadata_in_area: the area must be finite and within the voxel range"
                    );
                    return;
                }
            };
            let volume = (end_x - min_x)
                .saturating_mul(end_y - min_y)
                .saturating_mul(end_z - min_z);
            if !(0..=MAX_VOXELS).contains(&volume) {
                godot_error!(
                    "VoxelTool.for_each_voxel_metadata_in_area: the area exceeds {MAX_VOXELS} voxels or is empty"
                );
                return;
            }
            for x in min_x..end_x {
                for y in min_y..end_y {
                    for z in min_z..end_z {
                        let (Ok(x), Ok(y), Ok(z)) = (
                            i32::try_from(x),
                            i32::try_from(y),
                            i32::try_from(z),
                        ) else {
                            continue;
                        };
                        let position = Vector3iGd::new(x, y, z);
                        let metadata = self.get_voxel_metadata(position);
                        if !metadata.is_nil() {
                            callback.callv(&Array::from_iter([position.to_variant(), metadata]));
                        }
                    }
                }
            }
        }

        #[func]
        fn do_sphere(&mut self, center: Vector3, radius: f32) {
            let center = to_core_vec3(center);
            self.run_tool_checked(|ops| ops.do_sphere(center, radius));
        }

        /// Apply the brush within the box spanning `begin` to `end`, both
        /// inclusive.
        #[func]
        fn do_box(&mut self, begin: Vector3iGd, end: Vector3iGd) {
            let (begin, end) = (to_core_vec3i(begin), to_core_vec3i(end));
            self.run_tool_checked(|ops| ops.do_box(begin, end));
        }

        /// Apply the brush along a polyline, with a radius per point.
        #[func]
        fn do_path(&mut self, points: PackedVector3Array, radii: PackedFloat32Array) {
            let positions: Vec<Vector3f> = points
                .as_slice()
                .iter()
                .map(|point| Vector3f::new(point.x, point.y, point.z))
                .collect();
            let radii = radii.as_slice().to_vec();
            self.run_tool_checked(|ops| ops.do_path(&positions, &radii));
        }

        /// Apply the brush with the baked `mesh_sdf`, placed by `transform`
        /// (voxel space for a buffer tool, the terrain's local space
        /// otherwise). Requires `channel` SDF. The brush surface is where the
        /// mesh's distance equals `isolevel`; scaling the transform scales
        /// the distances too, so the shape stays smooth.
        #[func]
        fn do_mesh(
            &mut self,
            mesh_sdf: Gd<VoxelMeshSDFGD>,
            transform: Transform3DGd,
            #[opt(default = 0.0)] isolevel: f32,
        ) {
            let Some(mesh_sdf) = mesh_sdf.bind().baked_sdf() else {
                godot_error!("VoxelTool.do_mesh: the VoxelMeshSDF is not baked");
                return;
            };
            self.run_tool_checked(|ops| ops.do_mesh(mesh_sdf, to_core_transform(transform), isolevel));
        }

        /// Average the SDF around a sphere to soften its surface.
        /// `blur_radius` is in `1..=64`.
        #[func]
        fn smooth_sphere(&mut self, sphere_center: Vector3, sphere_radius: f32, blur_radius: i32) {
            let center = to_core_vec3(sphere_center);
            self.run_tool_checked(|ops| ops.smooth_sphere(center, sphere_radius, blur_radius));
        }

        /// Offset the SDF within a sphere to grow (`strength > 0`) or
        /// shrink it.
        #[func]
        fn grow_sphere(&mut self, sphere_center: Vector3, sphere_radius: f32, strength: f32) {
            let center = to_core_vec3(sphere_center);
            self.run_tool_checked(|ops| ops.grow_sphere(center, sphere_radius, strength));
        }

        /// Copy voxels at `src_pos` into `dst_buffer`, which keeps its
        /// size. `channels_mask` 0 selects the edited channel. With
        /// `with_metadata`, the values of the copied voxels come along.
        #[func]
        fn copy(
            &mut self,
            src_pos: Vector3iGd,
            mut dst_buffer: Gd<VoxelBufferGD>,
            #[opt(default = 255)] channels_mask: i32,
            #[opt(default = true)] with_metadata: bool,
        ) {
            let position = to_core_vec3i(src_pos);
            if dst_buffer.bind().core_buffer().size().volume_u64() == 0 {
                godot_warn!("VoxelTool.copy: the passed buffer has an empty size, nothing will be copied");
                return;
            }
            // Work on a copy so the destination may be the tool's own buffer.
            let mut scratch = dst_buffer.bind().core_buffer().copy_to_owned();
            self.run_tool(|ops| {
                ops.copy(position, &mut scratch, mask_from_i32(channels_mask), with_metadata)
            });
            *dst_buffer.bind_mut().core_buffer_mut() = scratch;
        }

        /// Paste `src_buffer` at `dst_pos`. `channels_mask` 0 selects the
        /// edited channel.
        #[func]
        fn paste(
            &mut self,
            dst_pos: Vector3iGd,
            src_buffer: Gd<VoxelBufferGD>,
            #[opt(default = 255)] channels_mask: i32,
        ) {
            let position = to_core_vec3i(dst_pos);
            if src_buffer.bind().core_buffer().size().volume_u64() == 0 {
                godot_warn!("VoxelTool.paste: the passed buffer has an empty size, nothing will be pasted");
                return;
            }
            // Copy so the source may be the tool's own buffer.
            let src = src_buffer.bind().core_buffer().copy_to_owned();
            self.run_tool(|ops| ops.paste(position, &src, mask_from_i32(channels_mask)));
        }

        /// Paste `src_buffer` at `dst_pos` where its `mask_channel`
        /// differs from `mask_value`.
        #[func]
        fn paste_masked(
            &mut self,
            dst_pos: Vector3iGd,
            src_buffer: Gd<VoxelBufferGD>,
            channels_mask: i32,
            mask_channel: i32,
            mask_value: i64,
        ) {
            let position = to_core_vec3i(dst_pos);
            if src_buffer.bind().core_buffer().size().volume_u64() == 0 {
                return;
            }
            let src = src_buffer.bind().core_buffer().copy_to_owned();
            let Some(mask_channel) = mask_channel_u8(mask_channel) else {
                report_input_error(ToolInputError::InvalidMaskChannel);
                return;
            };
            self.run_tool_checked(|ops| {
                ops.paste_masked(
                    position,
                    &src,
                    mask_from_i32(channels_mask),
                    mask_channel,
                    mask_value as u64,
                )
            });
        }

        /// Paste `src_buffer` at `position` where its `src_mask_channel`
        /// differs from `src_mask_value` and the destination's
        /// `dst_mask_channel` value is listed in `dst_writable_list`.
        #[func]
        #[allow(clippy::too_many_arguments)]
        fn paste_masked_writable_list(
            &mut self,
            position: Vector3iGd,
            voxels: Gd<VoxelBufferGD>,
            channels_mask: i32,
            src_mask_channel: i32,
            src_mask_value: i64,
            dst_mask_channel: i32,
            dst_writable_list: PackedInt32Array,
        ) {
            let position = to_core_vec3i(position);
            let src = voxels.bind().core_buffer().copy_to_owned();
            let (Some(src_mask_channel), Some(dst_mask_channel)) = (
                mask_channel_u8(src_mask_channel),
                mask_channel_u8(dst_mask_channel),
            ) else {
                report_input_error(ToolInputError::InvalidMaskChannel);
                return;
            };
            let writable: Vec<i32> = dst_writable_list.as_slice().to_vec();
            self.run_tool_checked(|ops| {
                ops.paste_masked_writable_list(
                    position,
                    &src,
                    mask_from_i32(channels_mask),
                    src_mask_channel,
                    src_mask_value as u64,
                    dst_mask_channel,
                    &writable,
                )
            });
        }

        /// March a ray from `origin` along `direction` (world space for
        /// terrain tools) and return the first solid voxel, or `null`.
        #[func]
        fn raycast(
            &mut self,
            origin: Vector3,
            direction: Vector3,
            #[opt(default = 10.0)] max_distance: f32,
            #[opt(default = 4294967295)] collision_mask: i64,
        ) -> Option<Gd<VoxelRaycastResultGD>> {
            let (origin, direction) = (to_core_vec3(origin), to_core_vec3(direction));
            if !origin.x.is_finite()
                || !origin.y.is_finite()
                || !origin.z.is_finite()
                || !direction.x.is_finite()
                || !direction.y.is_finite()
                || !direction.z.is_finite()
                || !max_distance.is_finite()
            {
                godot_error!("VoxelTool.raycast: arguments must be finite");
                return None;
            }
            if v3::length_squared(direction) == 0.0 {
                godot_error!("VoxelTool.raycast: direction must not be zero");
                return None;
            }
            let hit = self.tool_raycast(
                origin,
                v3::normalized(direction),
                max_distance,
                // A negative int from a script means "every bit", as in C++.
                collision_mask as u32,
                self.binary_search_iterations(),
                self.tool_state().raycast_normal_enabled,
            )?;
            Some(Gd::from_init_fn(|base| {
                VoxelRaycastResultGD::from_hit(base, hit)
            }))
        }

        #[func]
        fn set_raycast_normal_enabled(&mut self, enabled: bool) {
            self.tool_state_mut().raycast_normal_enabled = enabled;
        }

        /// Whether an edit affecting the whole `box` can be applied.
        #[func]
        fn is_area_editable(&mut self, box_: Aabb) -> bool {
            let area = core_area(box_);
            self.read_tool(|ops| ops.is_area_editable(&area), false)
        }

        // -------------------------------------------------------------
        // Encoding helpers
        // -------------------------------------------------------------

        /// Pack a color lossily into `rrrrggggbbbbaaaa`.
        #[func]
        fn color_to_u16(color: ColorGd) -> i32 {
            i32::from(color_to_u16(to_core_color_v(color)))
        }

        /// Pack a color into `rrrrrrrrggggggggbbbbbbbbaaaaaaaa`.
        #[func]
        fn color_to_u32(color: ColorGd) -> i64 {
            i64::from(color_to_u32(to_core_color_v(color)))
        }

        /// Pack a color into four 4-bit weights.
        #[func]
        fn color_to_u16_weights(color: ColorGd) -> i32 {
            i32::from(color_to_u16_weights(to_core_color_v(color)))
        }

        /// Pack four material indices.
        #[func]
        fn vec4i_to_u16_indices(v: Vector4iGd) -> i32 {
            i32::from(vec4i_to_u16_indices(Vector4i::new(v.x, v.y, v.z, v.w)))
        }

        /// Unpack four material indices.
        #[func]
        fn u16_indices_to_vec4i(e: i32) -> Vector4iGd {
            let v = u16_indices_to_vec4i(e as u16);
            Vector4iGd::new(v.x, v.y, v.z, v.w)
        }

        /// Unpack four 4-bit weights into a color.
        #[func]
        fn u16_weights_to_color(e: i32) -> ColorGd {
            let c = u16_weights_to_color(e as u16);
            ColorGd::from_rgba(c.r, c.g, c.b, c.a)
        }

        /// Divide a color by the sum of its components.
        #[func]
        fn normalize_color(color: ColorGd) -> ColorGd {
            let c = normalize_color(to_core_color_v(color));
            ColorGd::from_rgba(c.r, c.g, c.b, c.a)
        }
        });
    };
}

/// Helpers shared by every tool implementation.
macro_rules! tool_helpers {
    ($ty:ty) => {
        impl $ty {
            fn read_tool<R>(
                &mut self,
                read: impl FnOnce(&mut VoxelToolOps<'_>) -> R,
                fallback: R,
            ) -> R {
                match self.with_tool_ops(read) {
                    Ok(value) => value,
                    Err(error) => {
                        report_binding_error(error);
                        fallback
                    }
                }
            }

            fn run_tool(&mut self, operation: impl FnOnce(&mut VoxelToolOps<'_>)) {
                if let Err(error) = self.with_tool_ops(operation) {
                    report_binding_error(error);
                }
            }

            fn run_tool_checked(
                &mut self,
                operation: impl FnOnce(&mut VoxelToolOps<'_>) -> Result<(), ToolInputError>,
            ) {
                match self.with_tool_ops(operation) {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => report_input_error(error),
                    Err(error) => report_binding_error(error),
                }
            }
        }
    };
}

/// Wrap the base surface in a plain helper `impl` and the class'
/// `#[godot_api]` block.
macro_rules! finish_base {
    ($ty:ty, { $($funcs:tt)* }) => {
        tool_helpers!($ty);

        #[godot_api]
        impl $ty {
            $($funcs)*
        }
    };
}

/// Methods only the terrain tools have.
macro_rules! terrain_only_funcs {
    ($ty:ty, { $($funcs:tt)* }, $continue:ident) => {
        $continue!($ty, { $($funcs)* }, {
            /// Operates on a hemisphere: `flat_direction` is the outward
            /// normal of the flat face, and `smoothness` blends the flat part
            /// with the rounded part (higher is softer).
            #[func]
            fn do_hemisphere(
                &mut self,
                center: Vector3,
                radius: f32,
                flat_direction: Vector3,
                #[opt(default = 0.0)] smoothness: f32,
            ) {
                let (center, flat_direction) = (to_core_vec3(center), to_core_vec3(flat_direction));
                self.run_tool_checked(|ops| {
                    ops.do_hemisphere(center, radius, flat_direction, smoothness)
                });
            }

            /// Picks `voxel_count` random voxels within `area`, in batches of
            /// `batch_count` per randomly chosen block, and calls
            /// `callback(position: Vector3i, value: int)` on those whose model
            /// is `random_tickable` and whose `tags_mask` intersects
            /// `tags_mask`. Only works with `VoxelMesherBlocky` and a library.
            #[func]
            fn run_blocky_random_tick(
                &mut self,
                area: Aabb,
                voxel_count: i32,
                callback: Callable,
                #[opt(default = 16)] batch_count: i32,
                #[opt(default = 4294967295)] tags_mask: i64,
            ) {
                if !callback.is_valid() {
                    godot_error!("VoxelTool.run_blocky_random_tick: callback is null");
                    return;
                }
                let context = match self.blocky_context() {
                    Ok(context) => context,
                    Err(error) => {
                        report_binding_error(error);
                        return;
                    }
                };
                let (block_size, library) = context;
                let mut random = ToolRandom::randomized();
                self.run_tool(|ops| {
                    let area = core_area(area);
                    let result = run_blocky_random_tick(
                        ops.access(),
                        area,
                        block_size,
                        &library,
                        &mut random,
                        voxel_count,
                        batch_count,
                        tags_mask as u32,
                        |position, value| {
                            let args = varray![
                                Vector3iGd::new(position.x, position.y, position.z),
                                i64::try_from(value).unwrap_or(i64::MAX)
                            ];
                            match callback.callv(&args).try_to::<bool>() {
                                Ok(keep_going) => keep_going,
                                // The return value is irrelevant, but a failed
                                // call is reported and stops the tick.
                                Err(error) => {
                                    godot_error!(
                                        "VoxelTool.run_blocky_random_tick: callback failed at {position:?}: {error}"
                                    );
                                    false
                                }
                            }
                        },
                    );
                    if let Err(error) = result {
                        report_input_error(error);
                    }
                });
            }
        });
    };
}

macro_rules! finish_terrain_with {
    ($ty:ty, { $($funcs:tt)* }, { $($extra:tt)* }) => {
        tool_helpers!($ty);

        #[godot_api]
        impl $ty {
            $($funcs)*
            $($extra)*
        }
    };
}

/// `VoxelTerrain` tool: the base surface plus the terrain-only methods.
macro_rules! finish_terrain {
    ($ty:ty, $funcs:tt) => {
        terrain_only_funcs!($ty, $funcs, finish_terrain_with);
    };
}

/// `VoxelLodTerrain` tool: the terrain methods plus its own three.
macro_rules! finish_lod_with {
    ($ty:ty, { $($funcs:tt)* }, { $($extra:tt)* }) => {
        tool_helpers!($ty);

        #[godot_api]
        impl $ty {
            $($funcs)*
            $($extra)*

            /// Interpolated value of the edited channel at a position in the
            /// terrain's own coordinates.
            #[func]
            fn get_voxel_f_interpolated(&mut self, position: Vector3) -> f32 {
                let position = to_core_vec3(position);
                let channel = self.tool_state().channel_index();
                self.read_tool(
                    |ops| {
                        voxel_core::edition::voxel_tool::get_sdf_interpolated(
                            |pos| ops.access().get_voxel_f(pos, channel),
                            position,
                        )
                    },
                    0.0,
                )
            }

            /// How many bisection steps refine each raycast hit. 0 keeps the
            /// first solid voxel. Clamped to `0..=16`.
            #[func]
            fn set_raycast_binary_search_iterations(&mut self, iterations: i32) {
                self.raycast_binary_search_iterations = iterations.clamp(0, 16);
            }

            #[func]
            fn get_raycast_binary_search_iterations(&self) -> i32 {
                self.raycast_binary_search_iterations
            }

            /// Deprecated upstream in favour of [`do_mesh`](Self::do_mesh),
            /// which this calls with `sdf_scale` for this one operation.
            #[func]
            fn stamp_sdf(
                &mut self,
                mesh_sdf: Gd<VoxelMeshSDFGD>,
                transform: Transform3DGd,
                isolevel: f32,
                sdf_scale: f32,
            ) {
                godot_warn!("VoxelToolLodTerrain.stamp_sdf: this method is deprecated. Use `do_mesh` instead.");
                let Some(mesh_sdf) = mesh_sdf.bind().baked_sdf() else {
                    godot_error!("VoxelToolLodTerrain.stamp_sdf: the VoxelMeshSDF is not baked");
                    return;
                };
                let transform = to_core_transform(transform);
                self.run_tool_checked(|ops| ops.stamp_sdf(mesh_sdf, transform, isolevel, sdf_scale));
            }

            /// Apply the brush within a sphere without stalling the frame:
            /// the edit spreads over the terrain's next updates, a bounded
            /// share of blocks each, so a large sphere is carved or added
            /// over several frames. Each share blends the brush over the
            /// values found when it applies, as `do_sphere` called then
            /// would. Upstream runs the edit on a thread instead. Refused
            /// like `do_sphere` when the area is not editable.
            #[func]
            fn do_sphere_async(&mut self, center: Vector3, radius: f32) {
                let center = to_core_vec3(center);
                self.run_tool_checked(|ops| ops.do_sphere_async(center, radius));
            }

            /// Turn floating voxels into rigid bodies. Inside `box`, in the
            /// terrain's own coordinates, every group of solid voxels that
            /// touches no border of the box is taken as a chunk: it is removed
            /// from the terrain and returned as a `RigidBody3D` child of
            /// `parent_node`, with the mesh of its voxels and a convex
            /// collision shape. A group reaching a border stays: it may hang
            /// on to land outside the box. The bodies start frozen, and turn
            /// rigid a moment later, once the terrain has updated its
            /// colliders. Works on the SDF channel, whatever `channel` is.
            /// The scan is meant for small boxes: one covering more than
            /// 64³ voxels is refused, and so is one the terrain has not
            /// fully loaded. Returns the bodies, also when there are none.
            #[func]
            fn separate_floating_chunks(
                &mut self,
                box_: Aabb,
                parent_node: Option<Gd<Node>>,
            ) -> VarArray {
                self.take_floating_chunks(box_, parent_node)
            }

            /// Use a `VoxelGeneratorGraph` as a brush, which lets a brush be
            /// programmed. The graph reads the terrain's signed distance at
            /// each voxel through its `InputSDF` node, and what its `SDF`
            /// output returns replaces it, blended by `sdf_strength`. The
            /// graph should describe a shape of `area_size` voxels, a unit
            /// one by default: `transform` places, turns and scales it, in
            /// the terrain's own coordinates. For example, an additive
            /// sphere brush is an `SdfSphere` of radius 1 combined with the
            /// input by a `Min`. Requires `channel` SDF.
            #[func]
            fn do_graph(
                &mut self,
                graph: Gd<crate::voxel_buffer::VoxelGeneratorGraphGD>,
                transform: Transform3DGd,
                area_size: Vector3,
            ) {
                // The brush is the graph as the runtime evaluates it.
                let compiled = {
                    let resource = graph.bind();
                    let lowered = resource
                        .lowered_graph(false)
                        .map_err(|error| error.to_string())
                        .and_then(|graph| {
                            voxel_core::generators::graph::CompiledGraph::compile(&graph)
                                .map_err(|error| crate::voxel_buffer::graph_compile_error_report(&error).1)
                        });
                    match lowered {
                        Ok(compiled) => compiled,
                        Err(message) => {
                            godot_error!(
                                "VoxelToolLodTerrain.do_graph: the graph does not compile: {message}"
                            );
                            return;
                        }
                    }
                };
                let area_size = to_core_vec3(area_size);
                self.run_tool_checked(|ops| {
                    ops.do_graph(&compiled, to_core_transform(transform), area_size)
                });
            }
        }
    };
}

macro_rules! finish_lod_terrain {
    ($ty:ty, $funcs:tt) => {
        terrain_only_funcs!($ty, $funcs, finish_lod_with);
    };
}

/// Register the canonical `VoxelTool` surface on a tool class.
macro_rules! voxel_tool_api {
    ($ty:ty) => {
        voxel_tool_funcs!($ty, finish_base);
    };
    ($ty:ty, terrain) => {
        voxel_tool_funcs!($ty, finish_terrain);
    };
    ($ty:ty, lod_terrain) => {
        voxel_tool_funcs!($ty, finish_lod_terrain);
    };
}

/// Convert a Godot transform to the engine-agnostic [`Transform3f`].
pub(crate) fn to_core_transform(transform: Transform3DGd) -> Transform3f {
    let rows = transform.basis.rows;
    Transform3f {
        basis: Basis3f {
            rows: [
                to_core_vec3(rows[0]),
                to_core_vec3(rows[1]),
                to_core_vec3(rows[2]),
            ],
        },
        origin: to_core_vec3(transform.origin),
    }
}

/// Convert a Godot color to the engine-agnostic [`Color`].
fn to_core_color_v(color: ColorGd) -> Color {
    Color::new(color.r, color.g, color.b, color.a)
}

fn mask_from_i32(mask: i32) -> u8 {
    mask.clamp(0, 255) as u8
}

fn mask_channel_u8(channel: i32) -> Option<u8> {
    u8::try_from(channel)
        .ok()
        .filter(|channel| usize::from(*channel) < MAX_CHANNELS)
}

/// The canonical `VoxelTool` base class. On its own it edits nothing: get a
/// tool from `VoxelBuffer.get_voxel_tool()`, `VoxelTerrain.get_voxel_tool()`
/// or `VoxelLodTerrain.get_voxel_tool()`.
#[derive(GodotClass)]
#[class(base = RefCounted, tool, rename = VoxelTool)]
pub struct VoxelToolGD {
    base: Base<RefCounted>,
    state: VoxelToolState,
    #[export]
    #[var(get = get_value, set = set_value)]
    value: PhantomVar<i64>,
    #[export]
    #[var(hint = ENUM, hint_string = "Type,Sdf,Color,Indices,Weights,Data5,Data6,Data7", get = get_channel, set = set_channel)]
    channel: PhantomVar<i32>,
    #[export]
    #[var(get = get_eraser_value, set = set_eraser_value)]
    eraser_value: PhantomVar<i64>,
    #[export]
    #[var(hint = ENUM, hint_string = "Add,Remove,Set", get = get_mode, set = set_mode)]
    mode: PhantomVar<i32>,
    #[export]
    #[var(get = get_sdf_scale, set = set_sdf_scale)]
    sdf_scale: PhantomVar<f32>,
    #[export]
    #[var(get = get_sdf_strength, set = set_sdf_strength)]
    sdf_strength: PhantomVar<f32>,
    #[export]
    #[var(get = get_texture_index, set = set_texture_index)]
    texture_index: PhantomVar<i32>,
    #[export]
    #[var(get = get_texture_opacity, set = set_texture_opacity)]
    texture_opacity: PhantomVar<f32>,
    #[export]
    #[var(get = get_texture_falloff, set = set_texture_falloff)]
    texture_falloff: PhantomVar<f32>,
}

#[godot_api]
impl IRefCounted for VoxelToolGD {
    fn init(base: Base<RefCounted>) -> Self {
        Self {
            base,
            state: VoxelToolState::default(),
            value: PhantomVar::default(),
            channel: PhantomVar::default(),
            eraser_value: PhantomVar::default(),
            mode: PhantomVar::default(),
            sdf_scale: PhantomVar::default(),
            sdf_strength: PhantomVar::default(),
            texture_index: PhantomVar::default(),
            texture_opacity: PhantomVar::default(),
            texture_falloff: PhantomVar::default(),
        }
    }
}

impl ToolOpsHost for VoxelToolGD {
    fn tool_state(&self) -> &VoxelToolState {
        &self.state
    }

    fn tool_state_mut(&mut self) -> &mut VoxelToolState {
        &mut self.state
    }

    fn with_tool_ops<R>(
        &mut self,
        _operation: impl FnOnce(&mut VoxelToolOps<'_>) -> R,
    ) -> Result<R, ToolBindingError> {
        Err(ToolBindingError::NoTarget)
    }
}

voxel_tool_api!(VoxelToolGD);

/// `VoxelTool` over a single `VoxelBuffer` resource. The tool keeps a
/// reference to the buffer and edits it in place. Contrary to other tools it
/// allows edits even when the area is partly out of bounds.
#[derive(GodotClass)]
#[class(base = RefCounted, tool, rename = VoxelToolBuffer)]
pub struct VoxelToolBufferGD {
    base: Base<RefCounted>,
    state: VoxelToolState,
    buffer: Option<Gd<VoxelBufferGD>>,
    #[export]
    #[var(get = get_value, set = set_value)]
    value: PhantomVar<i64>,
    #[export]
    #[var(hint = ENUM, hint_string = "Type,Sdf,Color,Indices,Weights,Data5,Data6,Data7", get = get_channel, set = set_channel)]
    channel: PhantomVar<i32>,
    #[export]
    #[var(get = get_eraser_value, set = set_eraser_value)]
    eraser_value: PhantomVar<i64>,
    #[export]
    #[var(hint = ENUM, hint_string = "Add,Remove,Set", get = get_mode, set = set_mode)]
    mode: PhantomVar<i32>,
    #[export]
    #[var(get = get_sdf_scale, set = set_sdf_scale)]
    sdf_scale: PhantomVar<f32>,
    #[export]
    #[var(get = get_sdf_strength, set = set_sdf_strength)]
    sdf_strength: PhantomVar<f32>,
    #[export]
    #[var(get = get_texture_index, set = set_texture_index)]
    texture_index: PhantomVar<i32>,
    #[export]
    #[var(get = get_texture_opacity, set = set_texture_opacity)]
    texture_opacity: PhantomVar<f32>,
    #[export]
    #[var(get = get_texture_falloff, set = set_texture_falloff)]
    texture_falloff: PhantomVar<f32>,
}

#[godot_api]
impl IRefCounted for VoxelToolBufferGD {
    fn init(base: Base<RefCounted>) -> Self {
        Self::with_state(base, VoxelToolState::default(), None)
    }
}

impl VoxelToolBufferGD {
    fn with_state(
        base: Base<RefCounted>,
        state: VoxelToolState,
        buffer: Option<Gd<VoxelBufferGD>>,
    ) -> Self {
        Self {
            base,
            state,
            buffer,
            value: PhantomVar::default(),
            channel: PhantomVar::default(),
            eraser_value: PhantomVar::default(),
            mode: PhantomVar::default(),
            sdf_scale: PhantomVar::default(),
            sdf_strength: PhantomVar::default(),
            texture_index: PhantomVar::default(),
            texture_opacity: PhantomVar::default(),
            texture_falloff: PhantomVar::default(),
        }
    }

    /// Build a tool editing `buffer` in place.
    pub fn new_for_buffer(buffer: Gd<VoxelBufferGD>) -> Gd<Self> {
        // Editing a buffer is easier if we can partially overlap outside.
        let state = VoxelToolState::default().with_allow_out_of_bounds(true);
        Gd::from_init_fn(|base| Self::with_state(base, state, Some(buffer)))
    }
}

impl ToolOpsHost for VoxelToolBufferGD {
    fn tool_state(&self) -> &VoxelToolState {
        &self.state
    }

    fn tool_state_mut(&mut self) -> &mut VoxelToolState {
        &mut self.state
    }

    fn with_tool_ops<R>(
        &mut self,
        operation: impl FnOnce(&mut VoxelToolOps<'_>) -> R,
    ) -> Result<R, ToolBindingError> {
        let Some(mut buffer) = self
            .buffer
            .as_ref()
            .filter(|buffer| buffer.is_instance_valid())
            .cloned()
        else {
            return Err(ToolBindingError::NoTarget);
        };
        let mut buffer = buffer.bind_mut();
        let mut access = BufferToolAccess::new(buffer.core_buffer_mut());
        let mut ops = VoxelToolOps::new(&self.state, &mut access);
        Ok(operation(&mut ops))
    }
}

voxel_tool_api!(VoxelToolBufferGD);

/// `VoxelTool` over a `VoxelTerrain` node. Get it from
/// `VoxelTerrain.get_voxel_tool()`.
#[derive(GodotClass)]
#[class(base = RefCounted, tool, rename = VoxelToolTerrain)]
pub struct VoxelToolTerrainGD {
    base: Base<RefCounted>,
    state: VoxelToolState,
    terrain: Option<Gd<VoxelTerrain>>,
    #[export]
    #[var(get = get_value, set = set_value)]
    value: PhantomVar<i64>,
    #[export]
    #[var(hint = ENUM, hint_string = "Type,Sdf,Color,Indices,Weights,Data5,Data6,Data7", get = get_channel, set = set_channel)]
    channel: PhantomVar<i32>,
    #[export]
    #[var(get = get_eraser_value, set = set_eraser_value)]
    eraser_value: PhantomVar<i64>,
    #[export]
    #[var(hint = ENUM, hint_string = "Add,Remove,Set", get = get_mode, set = set_mode)]
    mode: PhantomVar<i32>,
    #[export]
    #[var(get = get_sdf_scale, set = set_sdf_scale)]
    sdf_scale: PhantomVar<f32>,
    #[export]
    #[var(get = get_sdf_strength, set = set_sdf_strength)]
    sdf_strength: PhantomVar<f32>,
    #[export]
    #[var(get = get_texture_index, set = set_texture_index)]
    texture_index: PhantomVar<i32>,
    #[export]
    #[var(get = get_texture_opacity, set = set_texture_opacity)]
    texture_opacity: PhantomVar<f32>,
    #[export]
    #[var(get = get_texture_falloff, set = set_texture_falloff)]
    texture_falloff: PhantomVar<f32>,
}

#[godot_api]
impl IRefCounted for VoxelToolTerrainGD {
    fn init(base: Base<RefCounted>) -> Self {
        // Not meant to be instantiated alone: it edits nothing until bound.
        Self::with_state(base, VoxelToolState::default(), None)
    }
}

impl VoxelToolTerrainGD {
    fn with_state(
        base: Base<RefCounted>,
        state: VoxelToolState,
        terrain: Option<Gd<VoxelTerrain>>,
    ) -> Self {
        Self {
            base,
            state,
            terrain,
            value: PhantomVar::default(),
            channel: PhantomVar::default(),
            eraser_value: PhantomVar::default(),
            mode: PhantomVar::default(),
            sdf_scale: PhantomVar::default(),
            sdf_strength: PhantomVar::default(),
            texture_index: PhantomVar::default(),
            texture_opacity: PhantomVar::default(),
            texture_falloff: PhantomVar::default(),
        }
    }

    /// Build a tool editing `terrain`.
    pub fn new_for_terrain(terrain: Gd<VoxelTerrain>) -> Gd<Self> {
        Gd::from_init_fn(|base| Self::with_state(base, VoxelToolState::default(), Some(terrain)))
    }

    fn bound_terrain(&self) -> Option<Gd<VoxelTerrain>> {
        self.terrain
            .as_ref()
            .filter(|terrain| terrain.is_instance_valid())
            .cloned()
    }
}

impl ToolOpsHost for VoxelToolTerrainGD {
    fn tool_state(&self) -> &VoxelToolState {
        &self.state
    }

    fn tool_state_mut(&mut self) -> &mut VoxelToolState {
        &mut self.state
    }

    fn with_tool_ops<R>(
        &mut self,
        operation: impl FnOnce(&mut VoxelToolOps<'_>) -> R,
    ) -> Result<R, ToolBindingError> {
        let mut terrain = self
            .bound_terrain()
            .ok_or(ToolBindingError::TerrainUnavailable)?;
        let mut node = terrain.bind_mut();
        let core = node
            .core_mut()
            .ok_or(ToolBindingError::TerrainUnavailable)?;
        let mut access = VoxelTerrainToolAccess::new(core);
        let mut ops = VoxelToolOps::new(&self.state, &mut access);
        let result = operation(&mut ops);
        // Terrain tools buffer writes and publish them per operation, so a
        // failed publication is only known once the operation is over.
        if let Some(error) = access.take_edit_error() {
            report_input_error(error);
        }
        Ok(result)
    }

    fn blocky_context(&mut self) -> Result<(i32, Arc<BakedLibrary>), ToolBindingError> {
        let terrain = self
            .bound_terrain()
            .ok_or(ToolBindingError::TerrainUnavailable)?;
        let node = terrain.bind();
        let core = node.core().ok_or(ToolBindingError::TerrainUnavailable)?;
        let block_size = i32::try_from(core.data().block_size())
            .map_err(|_| ToolBindingError::TerrainUnavailable)?;
        let library = node
            .blocky_library()
            .ok_or(ToolBindingError::NoBlockyLibrary)?;
        Ok((block_size, library))
    }

    fn tool_raycast(
        &mut self,
        origin: Vector3f,
        direction: Vector3f,
        max_distance: f32,
        collision_mask: u32,
        binary_search_iterations: u8,
        normal_enabled: bool,
    ) -> Option<SdfRayHit> {
        let mut terrain = self.bound_terrain()?;
        // Terrain tools take world-space rays.
        let to_world = to_core_transform(terrain.clone().upcast::<Node3D>().get_global_transform());
        let mut node = terrain.bind_mut();
        // The mesher decides what a ray hits: the boxes of blocky models, full
        // cubes, or the smooth surface.
        let collision = node.collision();
        let target = collision.raycast_target();
        node.read_voxels(|access| {
            raycast_world(
                access,
                target,
                origin,
                direction,
                max_distance,
                collision_mask,
                binary_search_iterations,
                normal_enabled,
                &to_world,
            )
        })
        .flatten()
    }
}

voxel_tool_api!(VoxelToolTerrainGD, terrain);

/// `VoxelTool` over a `VoxelLodTerrain` node. Get it from
/// `VoxelLodTerrain.get_voxel_tool()`.
#[derive(GodotClass)]
#[class(base = RefCounted, tool, rename = VoxelToolLodTerrain)]
pub struct VoxelToolLodTerrainGD {
    base: Base<RefCounted>,
    state: VoxelToolState,
    terrain: Option<Gd<VoxelLodTerrainGD>>,
    raycast_binary_search_iterations: i32,
    #[export]
    #[var(get = get_value, set = set_value)]
    value: PhantomVar<i64>,
    #[export]
    #[var(hint = ENUM, hint_string = "Type,Sdf,Color,Indices,Weights,Data5,Data6,Data7", get = get_channel, set = set_channel)]
    channel: PhantomVar<i32>,
    #[export]
    #[var(get = get_eraser_value, set = set_eraser_value)]
    eraser_value: PhantomVar<i64>,
    #[export]
    #[var(hint = ENUM, hint_string = "Add,Remove,Set", get = get_mode, set = set_mode)]
    mode: PhantomVar<i32>,
    #[export]
    #[var(get = get_sdf_scale, set = set_sdf_scale)]
    sdf_scale: PhantomVar<f32>,
    #[export]
    #[var(get = get_sdf_strength, set = set_sdf_strength)]
    sdf_strength: PhantomVar<f32>,
    #[export]
    #[var(get = get_texture_index, set = set_texture_index)]
    texture_index: PhantomVar<i32>,
    #[export]
    #[var(get = get_texture_opacity, set = set_texture_opacity)]
    texture_opacity: PhantomVar<f32>,
    #[export]
    #[var(get = get_texture_falloff, set = set_texture_falloff)]
    texture_falloff: PhantomVar<f32>,
}

#[godot_api]
impl IRefCounted for VoxelToolLodTerrainGD {
    fn init(base: Base<RefCounted>) -> Self {
        // Not meant to be instantiated alone: it edits nothing until bound.
        Self::with_state(base, VoxelToolState::default(), None)
    }
}

impl VoxelToolLodTerrainGD {
    fn with_state(
        base: Base<RefCounted>,
        state: VoxelToolState,
        terrain: Option<Gd<VoxelLodTerrainGD>>,
    ) -> Self {
        Self {
            base,
            state,
            terrain,
            raycast_binary_search_iterations: 0,
            value: PhantomVar::default(),
            channel: PhantomVar::default(),
            eraser_value: PhantomVar::default(),
            mode: PhantomVar::default(),
            sdf_scale: PhantomVar::default(),
            sdf_strength: PhantomVar::default(),
            texture_index: PhantomVar::default(),
            texture_opacity: PhantomVar::default(),
            texture_falloff: PhantomVar::default(),
        }
    }

    /// `separate_floating_chunks`: the core takes the islands out of the
    /// terrain, and this gives each a body: a frozen `RigidBody3D` holding
    /// the mesh of its voxels and a convex collision shape, centered on them.
    /// The bodies are children of `parent_node`, placed where the islands
    /// were.
    fn take_floating_chunks(&mut self, box_: Aabb, parent_node: Option<Gd<Node>>) -> VarArray {
        use godot::classes::rigid_body_3d::FreezeMode;
        use godot::classes::{
            CollisionShape3D, ConvexPolygonShape3D, MeshInstance3D, RigidBody3D, Timer,
        };

        let mut nodes = VarArray::new();
        let Some(terrain) = self.bound_terrain() else {
            godot_error!("VoxelToolLodTerrain.separate_floating_chunks: the terrain is gone");
            return nodes;
        };
        let Some(mut parent_node) = parent_node.filter(|node| node.is_instance_valid()) else {
            godot_error!(
                "VoxelToolLodTerrain.separate_floating_chunks: parent_node must be a valid Node"
            );
            return nodes;
        };
        // The mesher of the terrain, its default when none is set.
        let mesher_resource = terrain.bind().mesher_resource();
        let mesher = crate::terrain::resolve_core_mesher(mesher_resource.as_ref());
        let material = terrain.bind().material_override();
        let terrain_transform = terrain.bind().base().get_global_transform();

        // The box is in the terrain's own coordinates: its corner rounded
        // down, its size rounded up.
        let (corner, extent) = (box_.position, box_.size);
        if ![corner.x, corner.y, corner.z, extent.x, extent.y, extent.z]
            .iter()
            .all(|value| value.is_finite())
        {
            godot_error!("VoxelToolLodTerrain.separate_floating_chunks: the box must be finite");
            return nodes;
        }
        // Beyond this a box is not made of voxels anymore. The two corners
        // of the box must also fit an `i32` each.
        let limit = 2.0_f32.powi(29);
        let clamp = |value: f32| value.clamp(-limit, limit);
        let area = Box3i::new(
            Vector3i::new(
                clamp(corner.x).floor() as i32,
                clamp(corner.y).floor() as i32,
                clamp(corner.z).floor() as i32,
            ),
            Vector3i::new(
                clamp(extent.x).ceil() as i32,
                clamp(extent.y).ceil() as i32,
                clamp(extent.z).ceil() as i32,
            ),
        );
        let chunks = match self.with_tool_ops(|ops| ops.separate_floating_chunks(&area)) {
            Ok(Ok(chunks)) => chunks,
            Ok(Err(error)) => {
                report_input_error(error);
                return nodes;
            }
            Err(error) => {
                report_binding_error(error);
                return nodes;
            }
        };

        // The bodies are placed where the islands were, in the world: the
        // parent's own placement is taken out.
        let mut world_to_parent = Transform3DGd::IDENTITY;
        if let Ok(parent) = parent_node.clone().try_cast::<Node3D>() {
            world_to_parent = parent.get_global_transform().affine_inverse();
        }
        let to_parent = world_to_parent * terrain_transform;

        // The mesher counts its own padding out of the positions it returns:
        // the first voxel of a buffer is that many voxels before position
        // zero of the mesh.
        let shift = Vector3i::splat(i32::try_from(mesher.minimum_padding()).unwrap_or(0));

        for (index, chunk) in chunks.iter().enumerate() {
            // The mesh of the island, built by the terrain's own mesher.
            let materials = [chunk_material(material.as_ref(), chunk.position + shift)];
            let Some((mesh, vertices)) = crate::terrain::build_mesh_from_voxels(
                mesher.as_ref(),
                &chunk.voxels,
                Vector3i::zero(),
                |material_index| materials.get(material_index).cloned().flatten(),
            ) else {
                // Nothing to show or collide with: the island is thinner
                // than the mesher can triangulate.
                continue;
            };

            // One convex hull around the whole island.
            let points = PackedVector3Array::from(vertices.as_slice());
            let mut shape = ConvexPolygonShape3D::new_gd();
            shape.set_points(&points);

            // The body's origin is the center of the chunk's voxels, so the
            // engine takes it for the center of mass. The mesh and the shape
            // hang from there.
            let size = chunk.voxels.size();
            let size = Vector3::new(size.x as f32, size.y as f32, size.z as f32);
            let offset = -size * 0.5;
            let center = Vector3::new(
                (chunk.position.x + shift.x) as f32,
                (chunk.position.y + shift.y) as f32,
                (chunk.position.z + shift.z) as f32,
            ) + size * 0.5;

            let mut collision_shape = CollisionShape3D::new_alloc();
            collision_shape.set_shape(&shape);
            collision_shape.set_position(offset);

            let mut body = RigidBody3D::new_alloc();
            body.set_name(&format!("voxel_chunk_{index}"));
            body.set_transform(to_parent * Transform3DGd::new(Basis::IDENTITY, center));
            body.add_child(&collision_shape);
            // Frozen as a kinematic body for a moment: the terrain updates
            // its colliders after the removal, and a rigid body would catch
            // on them.
            body.set_freeze_mode(FreezeMode::KINEMATIC);
            body.set_freeze_enabled(true);
            let mut timer = Timer::new_alloc();
            timer.set_wait_time(0.2);
            timer.set_one_shot(true);
            timer.set_autostart(true);
            let unfreeze = Callable::from_object_method(&body, "set_freeze_enabled")
                .bind(&[false.to_variant()]);
            let error = timer.signals().timeout().to_untyped().connect(&unfreeze);
            if error != godot::global::Error::OK {
                godot_error!(
                    "VoxelToolLodTerrain.separate_floating_chunks: could not schedule the release of a chunk"
                );
            }
            body.add_child(&timer);

            let mut mesh_instance = MeshInstance3D::new_alloc();
            mesh_instance.set_mesh(&mesh);
            mesh_instance.set_position(offset);
            body.add_child(&mesh_instance);

            parent_node.add_child(&body);
            nodes.push(&body.to_variant());
        }
        nodes
    }

    /// Build a tool editing `terrain`.
    pub fn new_for_terrain(terrain: Gd<VoxelLodTerrainGD>) -> Gd<Self> {
        Gd::from_init_fn(|base| Self::with_state(base, VoxelToolState::default(), Some(terrain)))
    }

    fn bound_terrain(&self) -> Option<Gd<VoxelLodTerrainGD>> {
        self.terrain
            .as_ref()
            .filter(|terrain| terrain.is_instance_valid())
            .cloned()
    }
}

impl ToolOpsHost for VoxelToolLodTerrainGD {
    fn tool_state(&self) -> &VoxelToolState {
        &self.state
    }

    fn tool_state_mut(&mut self) -> &mut VoxelToolState {
        &mut self.state
    }

    fn with_tool_ops<R>(
        &mut self,
        operation: impl FnOnce(&mut VoxelToolOps<'_>) -> R,
    ) -> Result<R, ToolBindingError> {
        let mut terrain = self
            .bound_terrain()
            .ok_or(ToolBindingError::TerrainUnavailable)?;
        let mut node = terrain.bind_mut();
        let core = node
            .core_mut()
            .ok_or(ToolBindingError::TerrainUnavailable)?;
        let mut access = VoxelTerrainToolAccess::new(core);
        let mut ops = VoxelToolOps::new(&self.state, &mut access);
        let result = operation(&mut ops);
        // Terrain tools buffer writes and publish them per operation, so a
        // failed publication is only known once the operation is over.
        if let Some(error) = access.take_edit_error() {
            report_input_error(error);
        }
        Ok(result)
    }

    fn blocky_context(&mut self) -> Result<(i32, Arc<BakedLibrary>), ToolBindingError> {
        let terrain = self
            .bound_terrain()
            .ok_or(ToolBindingError::TerrainUnavailable)?;
        let node = terrain.bind();
        let core = node.core().ok_or(ToolBindingError::TerrainUnavailable)?;
        let block_size = i32::try_from(core.data().block_size())
            .map_err(|_| ToolBindingError::TerrainUnavailable)?;
        let library = node
            .blocky_library()
            .ok_or(ToolBindingError::NoBlockyLibrary)?;
        Ok((block_size, library))
    }

    fn tool_raycast(
        &mut self,
        origin: Vector3f,
        direction: Vector3f,
        max_distance: f32,
        collision_mask: u32,
        binary_search_iterations: u8,
        normal_enabled: bool,
    ) -> Option<SdfRayHit> {
        let mut terrain = self.bound_terrain()?;
        // Terrain tools take world-space rays.
        let to_world = to_core_transform(terrain.clone().upcast::<Node3D>().get_global_transform());
        let mut node = terrain.bind_mut();
        // The mesher decides what a ray hits: the boxes of blocky models, full
        // cubes, or the smooth surface.
        let collision = node.collision();
        let target = collision.raycast_target();
        node.read_voxels(|access| {
            raycast_world(
                access,
                target,
                origin,
                direction,
                max_distance,
                collision_mask,
                binary_search_iterations,
                normal_enabled,
                &to_world,
            )
        })
        .flatten()
    }
}

voxel_tool_api!(VoxelToolLodTerrainGD, lod_terrain);

impl VoxelToolLodTerrainGD {
    fn binary_search_iterations(&self) -> u8 {
        self.raycast_binary_search_iterations.clamp(0, 16) as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use voxel_core::edition::voxel_tool::{BufferToolAccess, VoxelToolAccess};
    use voxel_core::edition::voxel_tool_terrain::VoxelTerrainToolAccess;
    use voxel_core::engine::MeshingDependency;
    use voxel_core::generators::base::VoxelGenerator;
    use voxel_core::generators::simple::Flat;
    use voxel_core::meshers::TransvoxelMesher;
    use voxel_core::storage::{ChannelId, VoxelBuffer, VoxelData};
    use voxel_core::streams::MemoryStream;
    use voxel_core::terrain::lod_clipbox::LodClipboxSettings;
    use voxel_core::terrain::{MeshDemand, ViewerUpdate, VoxelTerrainCore};

    #[test]
    fn core_area_rounds_a_godot_aabb_outwards() {
        let area = core_area(Aabb::new(
            Vector3::new(-1.25, 2.5, 7.0),
            Vector3::new(2.5, 0.5, 1.0),
        ));
        assert_eq!(area.position, Vector3i::new(-2, 2, 7));
        // -1.25 + 2.5 = 1.25, 2.5 + 0.5 = 3, 7 + 1 = 8: the max corner rounds up too.
        assert_eq!(area.position + area.size, Vector3i::new(2, 3, 8));
    }

    #[test]
    fn channel_mask_helpers_reject_out_of_range_values() {
        assert_eq!(mask_from_i32(0), 0);
        assert_eq!(mask_from_i32(255), 255);
        assert_eq!(mask_from_i32(300), 255);
        assert_eq!(mask_from_i32(-5), 0);
        assert_eq!(mask_channel_u8(0), Some(0));
        assert_eq!(mask_channel_u8(7), Some(7));
        assert_eq!(mask_channel_u8(8), None);
        assert_eq!(mask_channel_u8(-1), None);
    }

    fn viewer() -> ViewerUpdate {
        ViewerUpdate {
            id: 1,
            world_position_voxels: Vector3i::zero(),
            horizontal_view_distance_voxels: 48,
            vertical_view_distance_voxels: 48,
            demand: MeshDemand {
                visuals: true,
                collisions: false,
            },
        }
    }

    /// A paged terrain around the origin, with a flat ground plane at y = 0.
    fn loaded_terrain(variable_lod: bool) -> VoxelTerrainCore {
        let mut data = VoxelData::new();
        data.set_bounds(Box3i::new(Vector3i::splat(-1024), Vector3i::splat(2048)));
        let generator: Arc<dyn VoxelGenerator> = Arc::new(Flat::default());
        data.set_generator(Some(generator.clone()));
        let meshing = MeshingDependency::new(Arc::new(TransvoxelMesher::new()), Some(generator));
        let stream = Arc::new(MemoryStream::new());
        let mut core = if variable_lod {
            let block_size = i32::try_from(data.block_size()).unwrap();
            VoxelTerrainCore::new_variable_lod(
                data,
                stream,
                meshing,
                LodClipboxSettings {
                    data_block_size: block_size,
                    mesh_block_size: block_size,
                    lod_count: 2,
                    lod0_distance_voxels: 48,
                    secondary_distance_voxels: 96,
                    unload_hysteresis_blocks: 2,
                },
            )
            .expect("variable LOD core")
        } else {
            VoxelTerrainCore::new(data, stream, meshing)
        };
        let area = Box3i::from_min_max(Vector3i::new(-4, 2, -4), Vector3i::new(4, 12, 4));
        for _ in 0..400 {
            let events = core.try_process(&[viewer()]).expect("viewer process tick");
            core.wait_for_pending_tasks();
            let _ = events;
            if VoxelTerrainToolAccess::new(&mut core).is_area_editable(&area) {
                return core;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("terrain blocks around the origin did not load");
    }

    #[test]
    fn voxel_tool_buffer_edits_its_buffer_in_place() {
        // What `VoxelToolBuffer` binds: the buffer resource the tool was taken
        // from, edited through the shared engine with out-of-bounds edits
        // clipped rather than refused.
        let sdf = ChannelId::Sdf.index();
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(16));
        let state = VoxelToolState::default()
            .with_channel(ChannelId::Sdf)
            .with_allow_out_of_bounds(true);
        {
            let mut access = BufferToolAccess::new(&mut buffer);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            ops.do_sphere(Vector3f::splat(8.0), 3.0).unwrap();
            assert!(ops.get_voxel_f(Vector3i::splat(8)) < 0.0);
            assert!(ops.is_area_editable(&Box3i::new(Vector3i::zero(), Vector3i::splat(16))));
            // Half over the edge: the part inside is edited.
            ops.do_sphere(Vector3f::new(0.5, 8.0, 8.0), 2.0).unwrap();
            assert!(ops.get_voxel_f(Vector3i::new(1, 8, 8)) < 0.0);
        }
        assert!(buffer.get_voxel_f(8, 8, 8, sdf) < 0.0);
    }

    #[test]
    fn voxel_tool_terrain_edits_mark_blocks_and_remesh() {
        // What `VoxelToolTerrain` binds: a fixed-LOD terrain core. Each written
        // voxel is an edit: the block is marked modified and meshing re-runs.
        let mut core = loaded_terrain(false);
        let state = VoxelToolState::default().with_channel(ChannelId::Sdf);
        let mut events = 0;
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            assert!(ops.get_voxel_f(Vector3i::new(0, 8, 0)) > 0.0);
            ops.do_sphere(Vector3f::new(0.0, 8.0, 0.0), 2.0).unwrap();
            assert!(ops.get_voxel_f(Vector3i::new(0, 8, 0)) < 0.0);
            assert_eq!(
                ops.do_sphere(Vector3f::new(4096.0, 8.0, 0.0), 2.0),
                Err(ToolInputError::AreaNotEditable)
            );
        }
        assert!(core
            .data()
            .block_snapshot(Vector3i::zero(), 0)
            .is_some_and(|block| block.is_modified()));
        for _ in 0..60 {
            events += core
                .try_process(&[viewer()])
                .expect("viewer process tick")
                .len();
            core.wait_for_pending_tasks();
        }
        assert!(events > 0, "the edit must be meshed");
    }

    #[test]
    fn voxel_tool_lod_terrain_cascades_edits_and_refines_rays() {
        // What `VoxelToolLodTerrain` binds: a variable-LOD terrain core. Edits
        // cascade to the parent LOD, and rays can be bisected to the surface.
        let mut core = loaded_terrain(true);
        let state = VoxelToolState::default().with_channel(ChannelId::Sdf);
        let (coarse_hit, refined_hit);
        {
            let mut access = VoxelTerrainToolAccess::new(&mut core);
            let mut ops = VoxelToolOps::new(&state, &mut access);
            ops.do_sphere(Vector3f::new(0.0, 8.0, 0.0), 2.0).unwrap();
            let down = Vector3f::new(0.0, -1.0, 0.0);
            let from = Vector3f::new(0.25, 30.0, 0.25);
            coarse_hit = raycast_sdf(ops.access(), from, down, 100.0, 0, true).unwrap();
            refined_hit = raycast_sdf(ops.access(), from, down, 100.0, 8, true).unwrap();
            assert!(ops.get_voxel_f_interpolated(from) > 0.0);
        }
        assert!(coarse_hit.distance > refined_hit.distance);
        assert!(refined_hit.normal.y > 0.9);
        assert!(core
            .data()
            .block_snapshot(Vector3i::zero(), 1)
            .is_some_and(|block| block.is_modified()));
    }

    #[test]
    fn raycast_hits_convert_to_the_godot_result_shape() {
        let hit = SdfRayHit {
            position: Vector3i::new(1, 2, 3),
            previous_position: Vector3i::new(1, 3, 3),
            distance: 4.5,
            normal: Vector3f::new(0.0, 1.0, 0.0),
        };
        // Mirrors `VoxelRaycastResultGD::from_hit` and `did_hit`.
        assert!(hit.position != hit.previous_position);
        assert_eq!(
            Vector3iGd::new(hit.position.x, hit.position.y, hit.position.z),
            Vector3iGd::new(1, 2, 3)
        );
        assert_eq!(
            Vector3::new(hit.normal.x, hit.normal.y, hit.normal.z),
            Vector3::new(0.0, 1.0, 0.0)
        );
    }
}
