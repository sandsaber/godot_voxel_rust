//! Godot Resource classes of the blocky mesher's library and models, the
//! meshers and the formats and palettes they read.

use godot::classes::{ArrayMesh, Image, Material, Mesh};
use godot::prelude::*;

use crate::blocky_model::{
    bake_model_resource, BakedBlockyLibrary, FluidIndexer, MaterialIndexer, VoxelBlockyModelCubeGD,
    VoxelBlockyModelEmptyGD,
};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;
use voxel_core::math::Vector3i;

/// Number of cube faces, as indexed by the `VoxelMesherBlocky.SIDE_*`
/// constants.
const SIDE_COUNT: usize = 6;
/// Channel upstream's cubes mesher reads colors from.
const CHANNEL_COLOR_INDEX: i32 = voxel_core::storage::ChannelId::Color.index() as i32;

/// Godot's own `Vector3i` (aliased to avoid clashing with the voxel-core
/// `Vector3i` imported above). Used where a `#[func]` must return a Godot
/// integer vector.
type Vector3iGd = godot::prelude::Vector3i;

fn validate_mesher_channel(channel: i32) -> Result<usize, &'static str> {
    crate::voxel_buffer::validate_channel(channel)
}

/// Finite float check shared by the canonical mesher float properties.
fn validate_finite_float(value: f32) -> Result<f32, &'static str> {
    if !value.is_finite() {
        return Err("value must be finite");
    }
    Ok(value)
}

/// Clamp an integer enum value to the inclusive `[low, high]` range.
fn validate_enum_int(value: i64, low: i64, high: i64) -> Result<i64, &'static str> {
    if !(low..=high).contains(&value) {
        return Err("value is out of the accepted enum range");
    }
    Ok(value)
}

/// Validate a `Side` index (0..=5) used by the shadow-occluder helpers.
fn validate_shadow_side(side: i64) -> Result<usize, &'static str> {
    if !(0..=5).contains(&side) {
        return Err("side must be one of the SIDE_* constants (0..=5)");
    }
    Ok(side as usize)
}

/// Mesh `voxel_buffer` with `mesher` the way upstream's `VoxelMesher.build_mesh`
/// does: one mesh surface per material slot. A surface takes its material from
/// `materials` by material index, or else from `own_material`.
/// `additional_data` may hold `origin_in_voxels` (a `Vector3i`), as upstream.
/// Returns `None` when nothing is triangulated.
///
/// `materials` is an untyped array (upstream declares `Material[]`): gdext
/// rejects an untyped GDScript literal for a typed array parameter, and
/// `[]` or `[material]` is what scripts pass. Entries must be `Material`s or
/// `null`.
fn build_mesh_with(
    mesher: &dyn voxel_core::meshers::VoxelMesher,
    voxel_buffer: Gd<crate::voxel_buffer::VoxelBufferGD>,
    materials: &VarArray,
    additional_data: &VarDictionary,
    own_material: impl Fn(usize) -> Option<Gd<Material>>,
) -> Option<Gd<Mesh>> {
    let bound = voxel_buffer.bind();
    let size = bound.core_buffer().size();
    if size.x <= 0 || size.y <= 0 || size.z <= 0 {
        drop(bound);
        godot_error!("build_mesh: the voxel buffer is empty; call VoxelBuffer.create first");
        return None;
    }
    let origin = additional_data
        .get("origin_in_voxels")
        .and_then(|value| Vector3iGd::try_from_variant(&value).ok())
        .map_or_else(Vector3i::zero, |position| {
            Vector3i::new(position.x, position.y, position.z)
        });
    let (array_mesh, _) = crate::terrain::build_mesh_from_voxels(
        mesher,
        bound.core_buffer(),
        origin,
        |material_index| {
            material_at(materials, material_index).or_else(|| own_material(material_index))
        },
    )?;
    drop(bound);
    Some(array_mesh.upcast::<Mesh>())
}

/// The `Material` (or `None`) at `index` of the `materials` argument of
/// `build_mesh`. An entry that is neither is reported and ignored.
fn material_at(materials: &VarArray, index: usize) -> Option<Gd<Material>> {
    let value = materials.get(index)?;
    if value.is_nil() {
        return None;
    }
    match Gd::<Material>::try_from_variant(&value) {
        Ok(material) => Some(material),
        Err(_) => {
            godot_error!("build_mesh: materials[{index}] is not a Material");
            None
        }
    }
}

/// The channel a mesher reads, or `fallback` (reported) when it is invalid.
fn mesher_channel(channel: i32, fallback: usize, caller: &str) -> usize {
    match validate_mesher_channel(channel) {
        Ok(channel) => channel,
        Err(error) => {
            godot_error!("{caller}: invalid channel: {error}");
            fallback
        }
    }
}

// ---------------------------------------------------------------------------
// Engine-free configuration mapping
//
// Free functions, so the mapping from the inspector properties to the core
// meshers is testable with plain `cargo test` (the tested path is the one the
// terrain and `build_mesh` run).
// ---------------------------------------------------------------------------

/// Build a core [`voxel_core::meshers::TransvoxelMesher`] from the
/// configuration: SDF channel, edge-clamp margin (clamped by the core to
/// `0..=0.5`, non-finite values disabling it) and the transitions gate.
fn transvoxel_core_mesher_from_config(
    sdf_channel: usize,
    edge_clamp_margin: f32,
    transitions_enabled: bool,
) -> voxel_core::meshers::TransvoxelMesher {
    voxel_core::meshers::TransvoxelMesher::new()
        .with_sdf_channel(sdf_channel)
        .with_edge_clamp_margin(edge_clamp_margin)
        .with_transitions_enabled(transitions_enabled)
}

/// Map the pinned `VoxelMesherCubes.ColorMode` constants (0/1/2) onto the
/// core enum. `None` for values outside the enum.
fn cubes_color_mode_from_int(mode: i64) -> Option<voxel_core::meshers::builtin::CubesColorMode> {
    use voxel_core::meshers::builtin::CubesColorMode;
    match mode {
        x if x == VoxelMesherCubesGD::COLOR_RAW => Some(CubesColorMode::Raw),
        x if x == VoxelMesherCubesGD::COLOR_MESHER_PALETTE => Some(CubesColorMode::Palette),
        x if x == VoxelMesherCubesGD::COLOR_SHADER_PALETTE => Some(CubesColorMode::ShaderPalette),
        _ => None,
    }
}

/// Whether a cubes mesher can mesh: upstream refuses the two palette color
/// modes without a palette ("Palette mode is used but no palette was
/// specified").
fn cubes_palette_mode_satisfied(color_mode: i64, has_palette: bool) -> bool {
    color_mode == VoxelMesherCubesGD::COLOR_RAW || has_palette
}

/// Build a core [`voxel_core::meshers::CubesMesher`] from the configuration.
fn cubes_core_mesher_from_config(
    color_mode: i64,
    greedy: bool,
    channel: usize,
    palette: voxel_core::meshers::cubes::palette::ColorPalette,
) -> voxel_core::meshers::CubesMesher {
    voxel_core::meshers::CubesMesher::new()
        .with_color_mode(cubes_color_mode_from_int(color_mode).unwrap_or_default())
        .with_greedy(greedy)
        .with_type_channel(channel)
        .with_palette(palette)
}

/// Minimum image-side voxel size accepted by `generate_mesh_from_image`
/// (upstream requires `voxel_size > 0.001`).
const MIN_IMAGE_MESH_VOXEL_SIZE: f32 = 0.001;

/// Validate a `generate_mesh_from_image` request: a non-empty uncompressed
/// image, within the script pixel budget, and a finite `voxel_size`.
fn validate_image_mesh_request(
    width: i32,
    height: i32,
    is_empty: bool,
    is_compressed: bool,
    voxel_size: f32,
) -> Result<(), &'static str> {
    if width <= 0 || height <= 0 || is_empty {
        return Err("image must be non-empty with positive dimensions");
    }
    if is_compressed {
        return Err("image format not supported: compressed images are rejected");
    }
    if i64::from(width) * i64::from(height) > crate::resources3::MAX_GENERATED_IMAGE_PIXELS {
        return Err("image pixel count exceeds the script workload limit");
    }
    if !voxel_size.is_finite() || voxel_size <= MIN_IMAGE_MESH_VOXEL_SIZE {
        return Err("voxel_size must be finite and greater than 0.001");
    }
    Ok(())
}

/// Map a row-major image pixel index to its X/Y coordinates in the padded
/// voxel grid of `generate_mesh_from_image`: X is unchanged, Y is flipped
/// because image rows grow downwards while world Y grows upwards.
fn image_pixel_to_padded_xy(index: usize, width: i32, height: i32, padding: i32) -> (i32, i32) {
    let x = (index % width as usize) as i32;
    let y = (index / width as usize) as i32;
    (x + padding, (height - 1 - y) + padding)
}

/// Pack image pixels (read as float colors) into raw `0xRRGGBBAA` voxel
/// values for the color channel.
fn image_pixels_to_raw_u32(colors: &[Color]) -> Vec<u32> {
    colors
        .iter()
        .map(|c| {
            voxel_core::math::Color8::from_color(voxel_core::math::Color::new(c.r, c.g, c.b, c.a))
                .to_u32()
        })
        .collect()
}

/// Validate a palette index against `MAX_COLORS` (0..=255).
fn validate_palette_index(index: i32) -> Result<usize, &'static str> {
    if !(0..256).contains(&index) {
        return Err("index must be within 0..=255 (MAX_COLORS is 256)");
    }
    Ok(index as usize)
}

// ---------------------------------------------------------------------------
// VoxelMesherTransvoxelGD — Resource wrapper for TransvoxelMesher config
// ---------------------------------------------------------------------------

/// Configuration Resource for the transvoxel smooth terrain mesher.
/// Exposes mesher settings to the Godot inspector.
///
/// Wraps [`voxel_core::meshers::TransvoxelMesher`] — `build_vertex_count` runs
/// the real transvoxel extraction over a `VoxelBufferGD` and returns the total
/// vertex count, exercising the full mesher pipeline through the binding.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelMesherTransvoxel)]
pub struct VoxelMesherTransvoxelGD {
    base: Base<Resource>,
    /// SDF channel index (default: 1).
    #[export]
    sdf_channel: i32,
    /// Canonical backing fields (matching upstream 5828cbeb). PhantomVar
    /// members expose them through the Godot inspector via transactional
    /// getters/setters below.
    edge_clamp_margin_value: f32,
    mesh_optimization_enabled_value: bool,
    mesh_optimization_error_threshold_value: f32,
    mesh_optimization_target_ratio_value: f32,
    textures_ignore_air_voxels_value: bool,
    texturing_mode_value: i64,
    transitions_enabled_value: bool,
    #[export_group(name = "Materials")]
    #[export]
    #[var(hint = ENUM, hint_string = "None,Mixel4,Single", get = get_texturing_mode, set = set_texturing_mode)]
    texturing_mode: PhantomVar<i64>,
    #[export]
    #[var(
        get = get_textures_ignore_air_voxels,
        set = set_textures_ignore_air_voxels
    )]
    textures_ignore_air_voxels: PhantomVar<bool>,
    #[export_group(name = "Mesh optimization", prefix = "mesh_optimization_")]
    #[export]
    #[var(get = is_mesh_optimization_enabled, set = set_mesh_optimization_enabled)]
    mesh_optimization_enabled: PhantomVar<bool>,
    #[export]
    #[var(
        get = get_mesh_optimization_error_threshold,
        set = set_mesh_optimization_error_threshold
    )]
    mesh_optimization_error_threshold: PhantomVar<f32>,
    #[export]
    #[var(
        get = get_mesh_optimization_target_ratio,
        set = set_mesh_optimization_target_ratio
    )]
    mesh_optimization_target_ratio: PhantomVar<f32>,
    #[export_group(name = "Advanced")]
    #[export]
    #[var(get = get_transitions_enabled, set = set_transitions_enabled)]
    transitions_enabled: PhantomVar<bool>,
    #[export]
    #[var(get = get_edge_clamp_margin, set = set_edge_clamp_margin)]
    edge_clamp_margin: PhantomVar<f32>,
}

#[godot_api]
impl IResource for VoxelMesherTransvoxelGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            sdf_channel: 1,
            edge_clamp_margin_value: Self::EDGE_CLAMP_MARGIN_DEFAULT,
            mesh_optimization_enabled_value: false,
            mesh_optimization_error_threshold_value: 0.005,
            mesh_optimization_target_ratio_value: 0.0,
            textures_ignore_air_voxels_value: false,
            texturing_mode_value: Self::TEXTURES_NONE,
            transitions_enabled_value: true,
            edge_clamp_margin: PhantomVar::default(),
            mesh_optimization_enabled: PhantomVar::default(),
            mesh_optimization_error_threshold: PhantomVar::default(),
            mesh_optimization_target_ratio: PhantomVar::default(),
            textures_ignore_air_voxels: PhantomVar::default(),
            texturing_mode: PhantomVar::default(),
            transitions_enabled: PhantomVar::default(),
        }
    }
}

#[godot_api]
impl VoxelMesherTransvoxelGD {
    /// Legacy alias for `TEXTURES_MIXEL4_S4`.
    #[constant]
    const TEXTURES_BLEND_4_OVER_16: i64 = 1;

    // TexturingMode enum

    /// Disables texturing information. This mode is the fastest if you can use
    /// a shader to apply textures procedurally.
    #[constant]
    const TEXTURES_NONE: i64 = 0;

    /// Expects voxels to have 4 4-bit indices packed in 16-bit values in
    /// VoxelBuffer.CHANNEL_INDICES, and 4 4-bit weights in
    /// VoxelBuffer.CHANNEL_WEIGHTS.
    /// Adds texturing information as 4 texture indices and 4 weights, encoded
    /// in CUSTOM1.xy in Godot fragment shaders, where x and y contain 4 packed
    /// 8-bit values.
    /// In cases where more than 4 textures cross each other in a 2x2x2 voxel
    /// area, triangles in that area will only use the 4 indices with the highest
    /// weights.
    /// A custom shader is required to render this, usually with texture arrays
    /// to index textures easily.
    #[constant]
    const TEXTURES_MIXEL4_S4: i64 = 1;

    /// Expects voxels to have a 8-bit texture index in the
    /// VoxelBuffer.CHANNEL_INDICES channel.
    /// Adds texturing information as 4 texture indices and 4 weights, encoded
    /// in CUSTOM1.xy in Godot fragment shaders, where x and y contain 4 packed
    /// 8-bit values.
    /// In cases where more than 4 textures cross each other in a 2x2x2 voxel
    /// area, triangles in that area will only use the 4 indices with the highest
    /// weights.
    /// A custom shader is required to render this, usually with texture arrays
    /// to index textures easily.
    #[constant]
    const TEXTURES_SINGLE_S4: i64 = 2;

    // ----- Canonical pinned properties (upstream 5828cbeb) -----

    /// Margin applied to clamp triangles at block edges (any finite real).
    #[func]
    fn get_edge_clamp_margin(&self) -> f32 {
        self.edge_clamp_margin_value
    }

    #[func]
    fn set_edge_clamp_margin(&mut self, value: f32) {
        if validate_finite_float(value).is_err() {
            godot_error!("VoxelMesherTransvoxel.set_edge_clamp_margin: value must be finite");
            return;
        }
        self.edge_clamp_margin_value = value;
    }

    /// Whether mesh optimization (index/vertex decimation) is applied.
    #[func]
    fn is_mesh_optimization_enabled(&self) -> bool {
        self.mesh_optimization_enabled_value
    }

    #[func]
    fn set_mesh_optimization_enabled(&mut self, enabled: bool) {
        self.mesh_optimization_enabled_value = enabled;
    }

    /// Error threshold tolerated by the mesh optimizer.
    #[func]
    fn get_mesh_optimization_error_threshold(&self) -> f32 {
        self.mesh_optimization_error_threshold_value
    }

    #[func]
    fn set_mesh_optimization_error_threshold(&mut self, value: f32) {
        if validate_finite_float(value).is_err() {
            godot_error!(
                "VoxelMesherTransvoxel.set_mesh_optimization_error_threshold: value must be finite"
            );
            return;
        }
        self.mesh_optimization_error_threshold_value = value;
    }

    /// Target triangle ratio the optimizer aims for.
    #[func]
    fn get_mesh_optimization_target_ratio(&self) -> f32 {
        self.mesh_optimization_target_ratio_value
    }

    #[func]
    fn set_mesh_optimization_target_ratio(&mut self, value: f32) {
        if validate_finite_float(value).is_err() {
            godot_error!(
                "VoxelMesherTransvoxel.set_mesh_optimization_target_ratio: value must be finite"
            );
            return;
        }
        self.mesh_optimization_target_ratio_value = value;
    }

    /// Whether air voxels are ignored when generating texture coordinates.
    #[func]
    fn get_textures_ignore_air_voxels(&self) -> bool {
        self.textures_ignore_air_voxels_value
    }

    #[func]
    fn set_textures_ignore_air_voxels(&mut self, enabled: bool) {
        self.textures_ignore_air_voxels_value = enabled;
    }

    /// Active texturing mode (one of the `TEXTURES_*` constants).
    #[func]
    fn get_texturing_mode(&self) -> i64 {
        self.texturing_mode_value
    }

    #[func]
    fn set_texturing_mode(&mut self, mode: i64) {
        if validate_enum_int(mode, Self::TEXTURES_NONE, Self::TEXTURES_SINGLE_S4).is_err() {
            godot_error!(
                "VoxelMesherTransvoxel.set_texturing_mode: mode must be one of TEXTURES_NONE, TEXTURES_MIXEL4_S4, TEXTURES_SINGLE_S4"
            );
            return;
        }
        self.texturing_mode_value = mode;
    }

    /// Whether transition cells are generated at block seams faces.
    #[func]
    fn get_transitions_enabled(&self) -> bool {
        self.transitions_enabled_value
    }

    #[func]
    fn set_transitions_enabled(&mut self, enabled: bool) {
        self.transitions_enabled_value = enabled;
    }

    /// Minimum padding required before the lower corner of the build region.
    /// The transvoxel algorithm requires `MIN_PADDING` (1); re-declared from the abstract base, which reports 0. Matches
    /// the upstream override.
    #[func]
    fn get_minimum_padding(&self) -> i32 {
        voxel_core::meshers::transvoxel::MIN_PADDING
    }

    /// Maximum padding required after the upper corner of the build region.
    /// The transvoxel algorithm requires `MAX_PADDING` (2).
    #[func]
    fn get_maximum_padding(&self) -> i32 {
        voxel_core::meshers::transvoxel::MAX_PADDING
    }

    /// Build the transvoxel mesh of `voxel_buffer` and return its vertex
    /// count. `lod_hint` adds the transition cells of all six faces.
    #[func]
    fn build_vertex_count(
        &self,
        buffer: Gd<crate::voxel_buffer::VoxelBufferGD>,
        lod_hint: bool,
    ) -> i64 {
        let mesher = self.core_mesher();
        let bound = buffer.bind();
        let mut input =
            voxel_core::meshers::MesherInput::new(bound.core_buffer(), Vector3i::zero(), 0);
        input.lod_hint = lod_hint;
        let mut output = voxel_core::meshers::MesherOutput::default();
        voxel_core::meshers::VoxelMesher::build(&mesher, &mut output, &input);
        i64::try_from(output.total_vertex_count()).unwrap_or(-1)
    }

    /// Build the transvoxel mesh of `voxel_buffer` and return its triangle
    /// count. `lod_hint` adds the transition cells of all six faces.
    #[func]
    fn build_triangle_count(
        &self,
        buffer: Gd<crate::voxel_buffer::VoxelBufferGD>,
        lod_hint: bool,
    ) -> i64 {
        let mesher = self.core_mesher();
        let bound = buffer.bind();
        let mut input =
            voxel_core::meshers::MesherInput::new(bound.core_buffer(), Vector3i::zero(), 0);
        input.lod_hint = lod_hint;
        let mut output = voxel_core::meshers::MesherOutput::default();
        voxel_core::meshers::VoxelMesher::build(&mesher, &mut output, &input);
        i64::try_from(output.total_triangle_count()).unwrap_or(-1)
    }

    /// Build the mesh of `voxel_buffer`, which must include the mesher's
    /// padding (1 voxel on the negative and 2 on the positive axes of a mesh
    /// block) for seamless terrain. `materials` assigns a `Material` per
    /// material index. Returns `null` when nothing is triangulated.
    #[func]
    fn build_mesh(
        &self,
        voxel_buffer: Gd<crate::voxel_buffer::VoxelBufferGD>,
        materials: VarArray,
        additional_data: VarDictionary,
    ) -> Option<Gd<Mesh>> {
        let mesher = self.core_mesher();
        build_mesh_with(&mesher, voxel_buffer, &materials, &additional_data, |_| {
            None
        })
    }

    /// Build only the transition cells of the face `direction` (one of the
    /// `SIDE_*` constants of `VoxelMesherBlocky`, 0..5) of `voxel_buffer`.
    /// The buffer must include padding 2 on all axes, as transition cells
    /// reach one voxel further than regular ones. Returns `null` when the
    /// direction is invalid or the face has no transition cell.
    #[func]
    fn build_transition_mesh(
        &self,
        voxel_buffer: Gd<crate::voxel_buffer::VoxelBufferGD>,
        direction: i32,
    ) -> Option<Gd<ArrayMesh>> {
        let Some(direction) = u8::try_from(direction)
            .ok()
            .filter(|direction| usize::from(*direction) < SIDE_COUNT)
        else {
            godot_error!("VoxelMesherTransvoxel.build_transition_mesh: direction must be in 0..5");
            return None;
        };
        let bound = voxel_buffer.bind();
        let size = bound.core_buffer().size();
        if size.x <= 0 || size.y <= 0 || size.z <= 0 {
            godot_error!("VoxelMesherTransvoxel.build_transition_mesh: the voxel buffer is empty");
            return None;
        }
        let input = voxel_core::meshers::MesherInput::new(bound.core_buffer(), Vector3i::zero(), 0);
        let arrays = self
            .core_mesher()
            .build_transition_mesh_for_direction(&input, direction);
        let surface =
            crate::terrain::PendingRenderSurface::from_surface(&voxel_core::meshers::Surface {
                arrays: voxel_core::meshers::SurfaceArrays::Transvoxel(arrays),
                material_index: 0,
            });
        if surface.is_empty() {
            return None;
        }
        Some(crate::terrain::array_mesh_from_surfaces(&[surface]))
    }
}

impl VoxelMesherTransvoxelGD {
    /// Pinned default of `edge_clamp_margin`.
    const EDGE_CLAMP_MARGIN_DEFAULT: f32 = 0.02;

    /// The core mesher this resource configures. Terrain paging, the vertex
    /// and triangle counts and `build_mesh` all use it, so they apply the
    /// same properties. Mesh optimization and texturing modes have no core
    /// implementation yet and are only stored.
    pub fn core_mesher(&self) -> voxel_core::meshers::TransvoxelMesher {
        transvoxel_core_mesher_from_config(
            mesher_channel(
                self.sdf_channel,
                voxel_core::storage::ChannelId::Sdf.index(),
                "VoxelMesherTransvoxel",
            ),
            self.edge_clamp_margin_value,
            self.transitions_enabled_value,
        )
    }
}

// ---------------------------------------------------------------------------
// VoxelMesherBlockyGD — Resource wrapper for BlockyMesher config
// ---------------------------------------------------------------------------

/// Configuration Resource for the blocky (Minecraft-style) terrain mesher.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelMesherBlocky)]
pub struct VoxelMesherBlockyGD {
    base: Base<Resource>,
    #[export]
    #[var(get = get_library, set = set_library)]
    library: PhantomVar<Option<Gd<Resource>>>,
    #[export]
    #[var(get = get_occlusion_enabled, set = set_occlusion_enabled)]
    occlusion_enabled: PhantomVar<bool>,
    /// AO darkness factor (0..1). Exposed canonically via the
    /// `get_occlusion_darkness`/`set_occlusion_darkness` `#[func]`s below.
    #[export]
    #[var(hint = RANGE, hint_string = "0,1,0.01", get = get_occlusion_darkness, set = set_occlusion_darkness)]
    occlusion_darkness: f32,
    /// Canonical backing fields (matching upstream 5828cbeb). PhantomVar
    /// members expose them through the Godot inspector via transactional
    /// getters/setters below. The legacy `bake_occlusion` field is kept for
    /// backwards compatibility; the canonical `occlusion_enabled` mirrors it.
    /// The assigned `VoxelBlockyLibrary` or `VoxelBlockyTypeLibrary`
    /// (upstream types the property as their `VoxelBlockyLibraryBase`).
    library_resource: Option<Gd<Resource>>,
    occlusion_enabled_value: bool,
    shadow_occluder_sides_value: [bool; 6],
    tint_mode_value: i64,
    #[export]
    #[var(hint = ENUM, hint_string = "None,RawColor", get = get_tint_mode, set = set_tint_mode)]
    tint_mode: PhantomVar<i64>,
    /// Whether ambient occlusion is baked.
    #[export]
    bake_occlusion: bool,
    /// Type channel index.
    #[export]
    type_channel: i32,
    #[export_group(name = "Shadow Occluders", prefix = "shadow_occluder_")]
    #[export]
    #[var(get = get_shadow_occluder_negative_x, set = set_shadow_occluder_negative_x)]
    shadow_occluder_negative_x: PhantomVar<bool>,
    #[export]
    #[var(get = get_shadow_occluder_positive_x, set = set_shadow_occluder_positive_x)]
    shadow_occluder_positive_x: PhantomVar<bool>,
    #[export]
    #[var(get = get_shadow_occluder_negative_y, set = set_shadow_occluder_negative_y)]
    shadow_occluder_negative_y: PhantomVar<bool>,
    #[export]
    #[var(get = get_shadow_occluder_positive_y, set = set_shadow_occluder_positive_y)]
    shadow_occluder_positive_y: PhantomVar<bool>,
    #[export]
    #[var(get = get_shadow_occluder_negative_z, set = set_shadow_occluder_negative_z)]
    shadow_occluder_negative_z: PhantomVar<bool>,
    #[export]
    #[var(get = get_shadow_occluder_positive_z, set = set_shadow_occluder_positive_z)]
    shadow_occluder_positive_z: PhantomVar<bool>,
}

#[godot_api]
impl IResource for VoxelMesherBlockyGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            bake_occlusion: true,
            occlusion_darkness: 0.8,
            type_channel: 0,
            library_resource: None,
            occlusion_enabled_value: true,
            shadow_occluder_sides_value: [false; 6],
            tint_mode_value: Self::TINT_NONE,
            library: PhantomVar::default(),
            occlusion_enabled: PhantomVar::default(),
            shadow_occluder_negative_x: PhantomVar::default(),
            shadow_occluder_positive_x: PhantomVar::default(),
            shadow_occluder_negative_y: PhantomVar::default(),
            shadow_occluder_positive_y: PhantomVar::default(),
            shadow_occluder_negative_z: PhantomVar::default(),
            shadow_occluder_positive_z: PhantomVar::default(),
            tint_mode: PhantomVar::default(),
        }
    }
}

#[godot_api]
impl VoxelMesherBlockyGD {
    // Side enum

    /// Negative X face direction.
    #[constant]
    const SIDE_NEGATIVE_X: i64 = 0;

    /// Positive X face direction.
    #[constant]
    const SIDE_POSITIVE_X: i64 = 1;

    /// Negative Y face direction.
    #[constant]
    const SIDE_NEGATIVE_Y: i64 = 2;

    /// Positive Y face direction.
    #[constant]
    const SIDE_POSITIVE_Y: i64 = 3;

    /// Negative Z face direction.
    #[constant]
    const SIDE_NEGATIVE_Z: i64 = 4;

    /// Positive Z face direction.
    #[constant]
    const SIDE_POSITIVE_Z: i64 = 5;

    // TintMode enum

    /// Only use colors from library models.
    #[constant]
    const TINT_NONE: i64 = 0;

    /// Modulate voxel colors based on the VoxelBuffer.CHANNEL_COLOR channel.
    /// Values are interpreted as being raw RGBA color. If the channel is 16-bit,
    /// colors are packed with 4 bits per component. If 32-bits, colors are
    /// packed with 8 bits per component. Other depths are not supported.
    #[constant]
    const TINT_RAW_COLOR: i64 = 1;

    // ----- Canonical pinned properties (upstream 5828cbeb) -----

    /// The library supplying blocky models: a `VoxelBlockyLibrary` or a
    /// `VoxelBlockyTypeLibrary`.
    #[func]
    fn get_library(&self) -> Option<Gd<Resource>> {
        self.library_resource.clone()
    }

    #[func]
    fn set_library(&mut self, library: Option<Gd<Resource>>) {
        if let Some(resource) = &library {
            let is_library = resource.clone().try_cast::<VoxelBlockyLibraryGD>().is_ok()
                || resource
                    .clone()
                    .try_cast::<crate::blocky_types::VoxelBlockyTypeLibraryGD>()
                    .is_ok();
            if !is_library {
                godot_error!(
                    "VoxelMesherBlocky.library must be a VoxelBlockyLibrary or a VoxelBlockyTypeLibrary"
                );
                return;
            }
        }
        self.library_resource = library;
    }

    /// AO darkness factor (0..1). Canonical getter for the `occlusion_darkness`
    /// property; mirrors the legacy `#[var] occlusion_darkness` field.
    #[func]
    fn get_occlusion_darkness(&self) -> f32 {
        self.occlusion_darkness
    }

    #[func]
    fn set_occlusion_darkness(&mut self, value: f32) {
        if validate_finite_float(value).is_err() {
            godot_error!("VoxelMesherBlocky.set_occlusion_darkness: value must be finite");
            return;
        }
        self.occlusion_darkness = value.clamp(0.0, 1.0);
    }

    /// Whether ambient occlusion baking is enabled. Canonical getter for the
    /// `occlusion_enabled` property; mirrors the legacy `bake_occlusion` field.
    #[func]
    fn get_occlusion_enabled(&self) -> bool {
        self.occlusion_enabled_value
    }

    #[func]
    fn set_occlusion_enabled(&mut self, enabled: bool) {
        self.occlusion_enabled_value = enabled;
        // Keep the legacy field in sync for backwards compatibility.
        self.bake_occlusion = enabled;
    }

    /// Get one of the six shadow-occluder flags by `side`
    /// (one of the `SIDE_*` constants).
    #[func]
    fn get_shadow_occluder_side(&self, side: i64) -> bool {
        match validate_shadow_side(side) {
            Ok(index) => self.shadow_occluder_sides_value[index],
            Err(error) => {
                godot_error!("VoxelMesherBlocky.get_shadow_occluder_side: {error}");
                false
            }
        }
    }

    /// Set one of the six shadow-occluder flags by `side`
    /// (one of the `SIDE_*` constants).
    #[func]
    fn set_shadow_occluder_side(&mut self, side: i64, enabled: bool) {
        match validate_shadow_side(side) {
            Ok(index) => self.shadow_occluder_sides_value[index] = enabled,
            Err(error) => {
                godot_error!("VoxelMesherBlocky.set_shadow_occluder_side: {error}");
            }
        }
    }

    #[func]
    fn get_shadow_occluder_negative_x(&self) -> bool {
        self.get_shadow_occluder_side(Self::SIDE_NEGATIVE_X)
    }

    #[func]
    fn set_shadow_occluder_negative_x(&mut self, enabled: bool) {
        self.set_shadow_occluder_side(Self::SIDE_NEGATIVE_X, enabled);
    }

    #[func]
    fn get_shadow_occluder_positive_x(&self) -> bool {
        self.get_shadow_occluder_side(Self::SIDE_POSITIVE_X)
    }

    #[func]
    fn set_shadow_occluder_positive_x(&mut self, enabled: bool) {
        self.set_shadow_occluder_side(Self::SIDE_POSITIVE_X, enabled);
    }

    #[func]
    fn get_shadow_occluder_negative_y(&self) -> bool {
        self.get_shadow_occluder_side(Self::SIDE_NEGATIVE_Y)
    }

    #[func]
    fn set_shadow_occluder_negative_y(&mut self, enabled: bool) {
        self.set_shadow_occluder_side(Self::SIDE_NEGATIVE_Y, enabled);
    }

    #[func]
    fn get_shadow_occluder_positive_y(&self) -> bool {
        self.get_shadow_occluder_side(Self::SIDE_POSITIVE_Y)
    }

    #[func]
    fn set_shadow_occluder_positive_y(&mut self, enabled: bool) {
        self.set_shadow_occluder_side(Self::SIDE_POSITIVE_Y, enabled);
    }

    #[func]
    fn get_shadow_occluder_negative_z(&self) -> bool {
        self.get_shadow_occluder_side(Self::SIDE_NEGATIVE_Z)
    }

    #[func]
    fn set_shadow_occluder_negative_z(&mut self, enabled: bool) {
        self.set_shadow_occluder_side(Self::SIDE_NEGATIVE_Z, enabled);
    }

    #[func]
    fn get_shadow_occluder_positive_z(&self) -> bool {
        self.get_shadow_occluder_side(Self::SIDE_POSITIVE_Z)
    }

    #[func]
    fn set_shadow_occluder_positive_z(&mut self, enabled: bool) {
        self.set_shadow_occluder_side(Self::SIDE_POSITIVE_Z, enabled);
    }

    /// Active tint mode (one of the `TINT_*` constants).
    #[func]
    fn get_tint_mode(&self) -> i64 {
        self.tint_mode_value
    }

    #[func]
    fn set_tint_mode(&mut self, mode: i64) {
        if validate_enum_int(mode, Self::TINT_NONE, Self::TINT_RAW_COLOR).is_err() {
            godot_error!(
                "VoxelMesherBlocky.set_tint_mode: mode must be one of TINT_NONE, TINT_RAW_COLOR"
            );
            return;
        }
        self.tint_mode_value = mode;
    }

    /// Whether ambient occlusion baking is enabled.
    #[func]
    pub fn is_baking_occlusion(&self) -> bool {
        self.bake_occlusion
    }

    /// The configured type channel index.
    #[func]
    pub fn type_channel_index(&self) -> i32 {
        self.type_channel
    }

    /// Minimum padding required before the lower corner of the build region.
    /// The blocky mesher requires `PADDING` (1); re-declared from the abstract base, which reports 0. Matches
    /// the upstream override.
    #[func]
    fn get_minimum_padding(&self) -> i32 {
        voxel_core::meshers::blocky::mesher::PADDING
    }

    /// Maximum padding required after the upper corner of the build region.
    /// The blocky mesher requires `PADDING` (1).
    #[func]
    fn get_maximum_padding(&self) -> i32 {
        voxel_core::meshers::blocky::mesher::PADDING
    }

    /// Build the blocky mesh of `voxel_buffer` and return its vertex count.
    /// Without a library, model 0 is everywhere and nothing is built.
    #[func]
    fn build_vertex_count(&self, buffer: Gd<crate::voxel_buffer::VoxelBufferGD>) -> i64 {
        let mesher = self.core_mesher();
        let bound = buffer.bind();
        let input = voxel_core::meshers::MesherInput::new(bound.core_buffer(), Vector3i::zero(), 0);
        let mut output = voxel_core::meshers::MesherOutput::default();
        voxel_core::meshers::VoxelMesher::build(&mesher, &mut output, &input);
        i64::try_from(output.total_vertex_count()).unwrap_or(-1)
    }

    /// Build the mesh of `voxel_buffer` with the assigned library.
    /// `materials` assigns a `Material` per material index. Returns `null`
    /// when nothing is triangulated.
    #[func]
    fn build_mesh(
        &self,
        voxel_buffer: Gd<crate::voxel_buffer::VoxelBufferGD>,
        materials: VarArray,
        additional_data: VarDictionary,
    ) -> Option<Gd<Mesh>> {
        let mesher = self.core_mesher();
        build_mesh_with(&mesher, voxel_buffer, &materials, &additional_data, |_| {
            None
        })
    }
}

impl VoxelMesherBlockyGD {
    /// The baked model library assigned through `library`, when that is a
    /// `VoxelBlockyLibrary` or a `VoxelBlockyTypeLibrary`.
    pub fn blocky_library(&self) -> Option<Arc<voxel_core::meshers::blocky::BakedLibrary>> {
        Some(self.blocky_bake()?.library.clone())
    }

    /// The bake of the library assigned through `library`: the models of a
    /// `VoxelBlockyLibrary`, or the variants of the types of a
    /// `VoxelBlockyTypeLibrary`, with their materials.
    pub fn blocky_bake(&self) -> Option<Rc<BakedBlockyLibrary>> {
        let resource = self.library_resource.clone()?;
        if let Ok(mut library) = resource.clone().try_cast::<VoxelBlockyLibraryGD>() {
            return library.bind_mut().baked();
        }
        if let Ok(types) = resource
            .clone()
            .try_cast::<crate::blocky_types::VoxelBlockyTypeLibraryGD>()
        {
            return Some(types.bind().baked());
        }
        None
    }

    /// The core mesher this resource configures, for terrain paging and
    /// `build_mesh` alike. Tint mode and shadow occluders have no core
    /// implementation yet and are only stored.
    pub fn core_mesher(&self) -> voxel_core::meshers::BlockyMesher {
        let type_channel = mesher_channel(
            self.type_channel,
            voxel_core::storage::ChannelId::Type.index(),
            "VoxelMesherBlocky",
        );
        // Without a library nothing can be meshed, since model 0 is air.
        let library = self.blocky_library().unwrap_or_else(|| {
            godot_warn!(
                "VoxelMesherBlocky: no VoxelBlockyLibrary assigned; blocky terrain stays empty"
            );
            Arc::new(voxel_core::meshers::blocky::BakedLibrary::default())
        });
        voxel_core::meshers::BlockyMesher::new(library)
            .with_type_channel(type_channel)
            .with_occlusion(
                self.is_baking_occlusion(),
                self.occlusion_darkness.clamp(0.0, 1.0),
            )
    }
}

// ---------------------------------------------------------------------------
// VoxelMesherCubesGD — Resource wrapper for CubesMesher config
// ---------------------------------------------------------------------------

/// Configuration Resource for the cubes (greedy mesh) terrain mesher.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelMesherCubes)]
pub struct VoxelMesherCubesGD {
    base: Base<Resource>,
    #[export]
    #[var(get = is_greedy_meshing_enabled, set = set_greedy_meshing_enabled)]
    greedy_meshing_enabled: PhantomVar<bool>,
    #[export]
    #[var(hint = ENUM, hint_string = "Raw,MesherPalette,ShaderPalette", get = get_color_mode, set = set_color_mode)]
    color_mode: PhantomVar<i64>,
    /// Canonical backing fields (matching upstream 5828cbeb). PhantomVar
    /// members expose them through the Godot inspector via transactional
    /// getters/setters below. The legacy `greedy` field is kept for backwards
    /// compatibility; the canonical `greedy_meshing_enabled` mirrors it.
    color_mode_value: i64,
    greedy_meshing_enabled_value: bool,
    opaque_material_resource: Option<Gd<Material>>,
    palette_resource: Option<Gd<VoxelColorPaletteGD>>,
    transparent_material_resource: Option<Gd<Material>>,
    #[export]
    #[var(hint = RESOURCE_TYPE, hint_string = "VoxelColorPalette", get = get_palette, set = set_palette)]
    palette: PhantomVar<Option<Gd<VoxelColorPaletteGD>>>,
    #[export]
    #[var(hint = RESOURCE_TYPE, hint_string = "BaseMaterial3D,ShaderMaterial", get = _get_opaque_material, set = _set_opaque_material)]
    opaque_material: PhantomVar<Option<Gd<Material>>>,
    #[export]
    #[var(hint = RESOURCE_TYPE, hint_string = "BaseMaterial3D,ShaderMaterial", get = _get_transparent_material, set = _set_transparent_material)]
    transparent_material: PhantomVar<Option<Gd<Material>>>,
    /// Whether to use greedy rectangle merging.
    #[export]
    greedy: bool,
    /// Color channel index. Extension-only: upstream's mesher always reads
    /// `VoxelBuffer.CHANNEL_COLOR`, which is also this default.
    #[export]
    color_channel: i32,
}

#[godot_api]
impl IResource for VoxelMesherCubesGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            greedy: true,
            color_channel: CHANNEL_COLOR_INDEX,
            color_mode_value: Self::COLOR_RAW,
            greedy_meshing_enabled_value: true,
            opaque_material_resource: None,
            palette_resource: None,
            transparent_material_resource: None,
            color_mode: PhantomVar::default(),
            greedy_meshing_enabled: PhantomVar::default(),
            opaque_material: PhantomVar::default(),
            palette: PhantomVar::default(),
            transparent_material: PhantomVar::default(),
        }
    }
}

#[godot_api]
impl VoxelMesherCubesGD {
    // Materials enum

    /// Index of the opaque material.
    #[constant]
    const MATERIAL_OPAQUE: i64 = 0;

    /// Index of the transparent material.
    #[constant]
    const MATERIAL_TRANSPARENT: i64 = 1;

    /// Maximum number of materials.
    #[constant]
    const MATERIAL_COUNT: i64 = 2;

    // ColorMode enum

    /// Voxel values will be directly interpreted as colors.
    /// 8-bit voxels are interpreted as rrggbbaa (2 bits per component) where
    /// the range per component is converted from 0..3 to 0..255.
    /// 16-bit voxels are interpreted as rrrrgggg bbbbaaaa (4 bits per
    /// component) where the range per component is converted from 0..15 to
    /// 0..255.
    /// 32-bit voxels are interpreted as rrrrrrrr gggggggg bbbbbbbb aaaaaaaa
    /// (8 bits per component) where each component is in 0..255.
    #[constant]
    const COLOR_RAW: i64 = 0;

    /// Voxel values will be interpreted as indices within the color palette
    /// assigned in the palette property.
    #[constant]
    const COLOR_MESHER_PALETTE: i64 = 1;

    /// Voxel values will be directly written as such in the mesh, instead of
    /// colors.
    /// They are written in the red component of the COLOR, leaving red and blue
    /// to zero. Note, it will be normalized to 0..1 in shader, so if you need
    /// the integer value back you may use int(COLOR.r * 255.0).
    /// The alpha component will be set to the transparency of the corresponding
    /// color in palette (a palette resource is still needed to differenciate
    /// transparent parts; RGB values are not used).
    /// You are expected to use a ShaderMaterial to read vertex data and choose
    /// the actual color with a custom shader. StandardMaterial will not work
    /// with this mode.
    #[constant]
    const COLOR_SHADER_PALETTE: i64 = 2;

    // ----- Canonical pinned properties (upstream 5828cbeb) -----

    /// Active color mode (one of the `COLOR_*` constants).
    #[func]
    fn get_color_mode(&self) -> i64 {
        self.color_mode_value
    }

    #[func]
    fn set_color_mode(&mut self, mode: i64) {
        if validate_enum_int(mode, Self::COLOR_RAW, Self::COLOR_SHADER_PALETTE).is_err() {
            godot_error!(
                "VoxelMesherCubes.set_color_mode: mode must be one of COLOR_RAW, COLOR_MESHER_PALETTE, COLOR_SHADER_PALETTE"
            );
            return;
        }
        self.color_mode_value = mode;
    }

    /// Whether greedy rectangle merging is enabled. Canonical getter for the
    /// `greedy_meshing_enabled` property; mirrors the legacy `greedy` field.
    #[func]
    fn is_greedy_meshing_enabled(&self) -> bool {
        self.greedy_meshing_enabled_value
    }

    #[func]
    fn set_greedy_meshing_enabled(&mut self, enabled: bool) {
        self.greedy_meshing_enabled_value = enabled;
        // Keep the legacy field in sync for backwards compatibility.
        self.greedy = enabled;
    }

    /// Opaque material applied to solid cube faces.
    #[func]
    fn _get_opaque_material(&self) -> Option<Gd<Material>> {
        self.opaque_material_resource.clone()
    }

    #[func]
    fn _set_opaque_material(&mut self, material: Option<Gd<Material>>) {
        self.opaque_material_resource = material;
    }

    /// Palette mapping voxel values to colors (used by `COLOR_MESHER_PALETTE`
    /// and `COLOR_SHADER_PALETTE`).
    #[func]
    fn get_palette(&self) -> Option<Gd<VoxelColorPaletteGD>> {
        self.palette_resource.clone()
    }

    #[func]
    fn set_palette(&mut self, palette: Option<Gd<VoxelColorPaletteGD>>) {
        self.palette_resource = palette;
    }

    /// Assign `material` to a material slot: `MATERIAL_OPAQUE` or
    /// `MATERIAL_TRANSPARENT`. Terrain and `build_mesh` apply it to the
    /// matching surface.
    #[func]
    fn set_material_by_index(&mut self, id: i32, material: Option<Gd<Material>>) {
        match i64::from(id) {
            Self::MATERIAL_OPAQUE => self.opaque_material_resource = material,
            Self::MATERIAL_TRANSPARENT => self.transparent_material_resource = material,
            _ => {
                godot_error!("VoxelMesherCubes.set_material_by_index: id must be MATERIAL_OPAQUE or MATERIAL_TRANSPARENT");
            }
        }
    }

    /// Transparent material applied to see-through cube faces.
    #[func]
    fn _get_transparent_material(&self) -> Option<Gd<Material>> {
        self.transparent_material_resource.clone()
    }

    #[func]
    fn _set_transparent_material(&mut self, material: Option<Gd<Material>>) {
        self.transparent_material_resource = material;
    }

    /// Whether greedy rectangle merging is enabled.
    #[func]
    pub fn is_greedy(&self) -> bool {
        self.greedy
    }

    /// The configured color channel index.
    #[func]
    pub fn color_channel_index(&self) -> i32 {
        self.color_channel
    }

    /// Minimum padding required before the lower corner of the build region.
    /// The cubes mesher requires `PADDING` (1); re-declared from the abstract base, which reports 0. Matches
    /// the upstream override.
    #[func]
    fn get_minimum_padding(&self) -> i32 {
        voxel_core::meshers::cubes::greedy::PADDING
    }

    /// Maximum padding required after the upper corner of the build region.
    /// The cubes mesher requires `PADDING` (1).
    #[func]
    fn get_maximum_padding(&self) -> i32 {
        voxel_core::meshers::cubes::greedy::PADDING
    }

    /// Build the cubes mesh of `voxel_buffer` and return its vertex count.
    #[func]
    fn build_vertex_count(&self, buffer: Gd<crate::voxel_buffer::VoxelBufferGD>) -> i64 {
        let mesher = self.core_mesher();
        let bound = buffer.bind();
        let input = voxel_core::meshers::MesherInput::new(bound.core_buffer(), Vector3i::zero(), 0);
        let mut output = voxel_core::meshers::MesherOutput::default();
        voxel_core::meshers::VoxelMesher::build(&mesher, &mut output, &input);
        i64::try_from(output.total_vertex_count()).unwrap_or(-1)
    }

    /// Build the mesh of `voxel_buffer` with this mesher's settings. A surface
    /// takes its `Material` from `materials` by material index, or else from
    /// `opaque_material` and `transparent_material`. Returns `null` when
    /// nothing is triangulated.
    #[func]
    fn build_mesh(
        &self,
        voxel_buffer: Gd<crate::voxel_buffer::VoxelBufferGD>,
        materials: VarArray,
        additional_data: VarDictionary,
    ) -> Option<Gd<Mesh>> {
        if self.palette_is_missing() {
            godot_error!(
                "VoxelMesherCubes.build_mesh: palette mode is used but no palette was specified"
            );
            return None;
        }
        let mesher = self.core_mesher();
        let opaque = self.opaque_material_resource.clone();
        let transparent = self.transparent_material_resource.clone();
        build_mesh_with(
            &mesher,
            voxel_buffer,
            &materials,
            &additional_data,
            |index| match index {
                0 => opaque.clone(),
                1 => transparent.clone(),
                _ => None,
            },
        )
    }

    /// Build a mesh from `image`, in which each pixel is a cube of
    /// `voxel_size` (finite, above `0.001`), centered on the X and Y axes.
    /// The image must be uncompressed and hold at most 65536 pixels.
    #[func]
    fn generate_mesh_from_image(image: Gd<Image>, voxel_size: f32) -> Option<Gd<Mesh>> {
        if !image.is_instance_valid() {
            godot_error!("VoxelMesherCubes.generate_mesh_from_image: image is null");
            return None;
        }
        let size_x = image.get_width();
        let size_y = image.get_height();
        if let Err(error) = validate_image_mesh_request(
            size_x,
            size_y,
            image.is_empty(),
            image.is_compressed(),
            voxel_size,
        ) {
            godot_error!("VoxelMesherCubes.generate_mesh_from_image: {error}");
            return None;
        }
        // Read pixels as float colors (every uncompressed format), then pack
        // them into raw 0xRRGGBBAA voxel values.
        let mut colors = Vec::with_capacity((size_x * size_y) as usize);
        for y in 0..size_y {
            for x in 0..size_x {
                colors.push(image.get_pixel(x, y));
            }
        }
        let raw_values = image_pixels_to_raw_u32(&colors);
        // The image plane spans X/Y, one voxel thick along Z, with
        // `PADDING` on every side like a terrain block.
        const PADDING: i32 = 1;
        let mut voxels = voxel_core::storage::VoxelBuffer::with_size(Vector3i::new(
            size_x + PADDING * 2,
            size_y + PADDING * 2,
            1 + PADDING * 2,
        ));
        let color_channel = voxel_core::storage::ChannelId::Color.index();
        voxels.set_channel_depth(color_channel, voxel_core::storage::ChannelDepth::Bit32);
        for (index, &value) in raw_values.iter().enumerate() {
            let (x, y) = image_pixel_to_padded_xy(index, size_x, size_y, PADDING);
            voxels.set_voxel(u64::from(value), x, y, PADDING, color_channel);
        }
        let mesher = voxel_core::meshers::CubesMesher::new().with_type_channel(color_channel);
        let input = voxel_core::meshers::MesherInput::new(&voxels, Vector3i::zero(), 0);
        let mut output = voxel_core::meshers::MesherOutput::default();
        voxel_core::meshers::VoxelMesher::build(&mesher, &mut output, &input);
        let mut surfaces: Vec<crate::terrain::PendingRenderSurface> = output
            .surfaces
            .iter()
            .map(crate::terrain::PendingRenderSurface::from_surface)
            .collect();
        // Leave the padding out and center the image on the origin.
        let offset = -Vector3::new(size_x as f32, size_y as f32, 1.0) * 0.5;
        for surface in &mut surfaces {
            surface.offset_and_scale(offset, voxel_size);
        }
        let array_mesh = crate::terrain::array_mesh_from_surfaces(&surfaces);
        if array_mesh.get_surface_count() == 0 {
            return None;
        }
        Some(array_mesh.upcast::<Mesh>())
    }
}

impl VoxelMesherCubesGD {
    /// The channel the mesher reads cube colors from.
    pub(crate) fn color_channel(&self) -> usize {
        mesher_channel(
            self.color_channel,
            voxel_core::storage::ChannelId::Color.index(),
            "VoxelMesherCubes",
        )
    }

    /// A palette color mode is selected but no palette is assigned: upstream
    /// refuses to mesh then.
    pub fn palette_is_missing(&self) -> bool {
        !cubes_palette_mode_satisfied(
            self.color_mode_value,
            self.palette_resource
                .as_ref()
                .is_some_and(|palette| palette.is_instance_valid()),
        )
    }

    /// The assigned palette, or the default one.
    pub fn core_palette(&self) -> voxel_core::meshers::cubes::palette::ColorPalette {
        self.palette_resource
            .as_ref()
            .map(|palette| palette.bind().core_palette())
            .unwrap_or_default()
    }

    /// The core mesher this resource configures, for terrain paging and
    /// `build_mesh` alike.
    pub fn core_mesher(&self) -> voxel_core::meshers::CubesMesher {
        cubes_core_mesher_from_config(
            self.color_mode_value,
            self.is_greedy_meshing_enabled(),
            mesher_channel(
                self.color_channel,
                voxel_core::storage::ChannelId::Color.index(),
                "VoxelMesherCubes",
            ),
            self.core_palette(),
        )
    }
}

impl VoxelColorPaletteGD {
    /// A copy of the palette for a core mesher.
    pub fn core_palette(&self) -> voxel_core::meshers::cubes::palette::ColorPalette {
        self.palette.clone()
    }
}

// ---------------------------------------------------------------------------
// VoxelColorPaletteGD — Resource for 256-color palette
// ---------------------------------------------------------------------------

/// A 256-entry color palette used by the cubes mesher. Each entry is an
/// RGBA color (8 bits per channel). Wraps [`voxel_core::meshers::cubes::palette::ColorPalette`].
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelColorPalette)]
pub struct VoxelColorPaletteGD {
    base: Base<Resource>,
    palette: voxel_core::meshers::cubes::palette::ColorPalette,
    /// The pinned GDScript-facing `colors` property.
    #[export]
    #[var(usage_flags = [EDITOR], get = get_colors, set = set_colors)]
    colors: PhantomVar<PackedColorArray>,
    /// The pinned GDScript-facing `data` property.
    #[export]
    #[var(usage_flags = [STORAGE], get = get_data, set = set_data)]
    data: PhantomVar<PackedInt32Array>,
}

#[godot_api]
impl IResource for VoxelColorPaletteGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            palette: voxel_core::meshers::cubes::palette::ColorPalette::default(),
            colors: PhantomVar::default(),
            data: PhantomVar::default(),
        }
    }
}

#[godot_api]
impl VoxelColorPaletteGD {
    /// Maximum number of colors in the palette. Matches
    /// `VoxelColorPalette::MAX_COLORS`.
    #[constant]
    const MAX_COLORS: i64 = 256;

    /// Set the RGBA `color` of palette entry `index` (0-255).
    #[func]
    fn set_color(&mut self, index: i32, color: Color) {
        match validate_palette_index(index) {
            Ok(index) => self.palette.set_color(
                index,
                voxel_core::math::Color::new(color.r, color.g, color.b, color.a),
            ),
            Err(error) => {
                godot_error!("VoxelColorPalette.set_color: {error}");
            }
        }
    }

    /// The RGBA color of palette entry `index`. Out-of-range indices report
    /// an error and give Godot's default color, opaque black.
    #[func]
    fn get_color(&self, index: i32) -> Color {
        let Ok(index) = validate_palette_index(index) else {
            godot_error!("VoxelColorPalette.get_color: index {index} is out of range");
            return Color::from_rgba(0.0, 0.0, 0.0, 1.0);
        };
        let color = self.palette.get_color(index);
        Color::from_rgba(color.r, color.g, color.b, color.a)
    }

    /// Clear all entries to transparent black.
    #[func]
    fn clear(&mut self) {
        self.palette.clear();
    }

    /// Replace the 8-bit color at `index` (0-255) from Rust code. Crate-internal
    /// helper used by loaders (e.g. `VoxelVoxLoader`) that need to write palette
    /// data without going through GDScript.
    pub(crate) fn set_color8(&mut self, index: usize, color: voxel_core::math::Color8) {
        if index < 256 {
            self.palette.set_color8(index as u8, color);
        }
    }

    // ----- Canonical pinned properties (upstream 5828cbeb: VoxelColorPalette.xml) -----

    /// Array of all 256 colors (canonical `colors` property getter). Matches
    /// `VoxelColorPalette::get_colors`.
    #[func]
    fn get_colors(&self) -> PackedColorArray {
        let colors: Vec<Color> = self
            .palette
            .colors()
            .iter()
            .map(|c| {
                let f = voxel_core::math::Color8::to_color(*c);
                Color::from_rgba(f.r, f.g, f.b, f.a)
            })
            .collect();
        PackedColorArray::from(colors.as_slice())
    }

    /// Replace all 256 colors (canonical `colors` property setter). The
    /// array must hold exactly 256 entries; another length is refused.
    /// Matches `VoxelColorPalette::set_colors`.
    #[func]
    fn set_colors(&mut self, colors: PackedColorArray) {
        let raw = colors.as_slice();
        if raw.len() != 256 {
            godot_error!(
                "VoxelColorPalette.set_colors: expected 256 colors, got {}",
                raw.len()
            );
            return;
        }
        for (i, c) in raw.iter().take(256).enumerate() {
            self.palette
                .set_color(i, voxel_core::math::Color::new(c.r, c.g, c.b, c.a));
        }
    }

    /// Packed 8-bit binary color data (canonical `data` property getter).
    /// Returns the 256 colors as packed `0xRRGGBBAA` integers. Matches
    /// `VoxelColorPalette::get_data`.
    #[func]
    fn get_data(&self) -> PackedInt32Array {
        let u32s = self.palette.to_u32_array();
        let i32s: Vec<i32> = u32s.iter().map(|v| *v as i32).collect();
        PackedInt32Array::from(i32s.as_slice())
    }

    /// Set packed 8-bit binary color data (canonical `data` property setter).
    /// Accepts up to 256 packed `0xRRGGBBAA` integers. Matches
    /// `VoxelColorPalette::set_data`.
    #[func]
    fn set_data(&mut self, data: PackedInt32Array) {
        let u32s: Vec<u32> = data.as_slice().iter().map(|v| *v as u32).collect();
        self.palette.set_from_u32_array(&u32s);
    }
}

// ---------------------------------------------------------------------------
// VoxelBlockyLibraryGD — Resource for blocky model library
// ---------------------------------------------------------------------------
/// Most models a library can hold.
const MAX_BLOCKY_MODELS: usize = voxel_core::meshers::blocky::MAX_MODELS;

/// A library of blocky models. The index of each model in `models` is the
/// value that places it in voxel data's TYPE channel, as upstream: the first
/// model is conventionally the empty one, so a voxel of value 0 is air. A
/// `null` entry is an empty model too, which keeps the ids of the others.
///
/// The library bakes itself on first use, when `models` changes and when a
/// model emits `changed`. A terrain picks a new bake up when it next builds
/// its meshes: call `bake()` to do that right away.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelBlockyLibrary)]
pub struct VoxelBlockyLibraryGD {
    base: Base<Resource>,
    /// The models, in voxel-id order.
    model_resources: Vec<Option<Gd<Resource>>>,
    /// The last bake; `None` while a model changed since.
    /// The last bake with its materials. Only the main thread reads it; the
    /// mesher takes the core library out, which is shareable.
    baked: std::sync::Mutex<Option<Rc<BakedBlockyLibrary>>>,
    /// Whether tangents are baked into the meshes (upstream `bake_tangents`,
    /// default true).
    bake_tangents_value: bool,
    #[export]
    #[var(get = get_bake_tangents, set = set_bake_tangents)]
    bake_tangents: PhantomVar<bool>,
    #[export]
    #[var(get = get_models, set = set_models)]
    models: PhantomVar<VarArray>,
}

#[godot_api]
impl IResource for VoxelBlockyLibraryGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            model_resources: Vec::new(),
            baked: std::sync::Mutex::new(None),
            bake_tangents_value: true,
            models: PhantomVar::default(),
            bake_tangents: PhantomVar::default(),
        }
    }
}

impl VoxelBlockyLibraryGD {
    /// Build the model table from the current model resources and bake it.
    fn build_baked_library(&self) -> BakedBlockyLibrary {
        let mut materials = MaterialIndexer::default();
        let mut fluids = FluidIndexer::default();
        let mut library = voxel_core::meshers::blocky::BakedLibrary {
            models: Vec::with_capacity(self.model_resources.len()),
            ..Default::default()
        };
        for model in &self.model_resources {
            library.models.push(bake_model_resource(
                model.as_ref(),
                &mut materials,
                &mut fluids,
            ));
        }
        for fluid in fluids.fluids() {
            library.fluids.push(fluid.bind().bake(&mut materials));
        }
        // The mesher assumes there is at least one material.
        library.indexed_materials_count = (materials.len() as u32).max(1);
        voxel_core::meshers::blocky::bake_library(&mut library);
        if !self.bake_tangents_value {
            strip_tangents(&mut library);
        }
        BakedBlockyLibrary {
            library: Arc::new(library),
            materials: materials.into_list(),
        }
    }

    fn baked_lock(&mut self) -> std::sync::MutexGuard<'_, Option<Rc<BakedBlockyLibrary>>> {
        self.baked
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The baked library, baking first if a model changed since the last
    /// bake. Used by the mesher resource that holds this library.
    pub fn baked(&mut self) -> Option<Rc<BakedBlockyLibrary>> {
        if self.baked_lock().is_some() {
            return self.baked_lock().clone();
        }
        // Built outside the lock: reading a model must not re-enter it.
        let fresh = Rc::new(self.build_baked_library());
        *self.baked_lock() = Some(fresh.clone());
        Some(fresh)
    }

    /// Listen for the model's `changed` signal, which the models emit
    /// whenever one of their settings is set.
    fn watch(&mut self, model: &Gd<Resource>) {
        let callable = self.to_gd().callable("_on_model_changed");
        let mut object = model.clone();
        if !object.is_connected("changed", &callable) {
            // A model that cannot take the connection is still baked; it only
            // fails to announce its later changes.
            if object.connect("changed", &callable) != godot::global::Error::OK {
                godot_warn!(
                    "VoxelBlockyLibrary: the model could not report its changes; call bake() after editing it"
                );
            }
        }
    }

    /// Take the models of `models`, keeping a `null` entry for each that is
    /// not a blocky model so the others keep their ids.
    fn take_models(&mut self, models: &VarArray) -> Vec<Option<Gd<Resource>>> {
        let mut taken = Vec::with_capacity(models.len());
        for item in models.iter_shared() {
            if item.is_nil() {
                taken.push(None);
                continue;
            }
            match Gd::<Resource>::try_from_variant(&item) {
                Ok(model) => {
                    self.watch(&model);
                    taken.push(Some(model));
                }
                Err(_) => {
                    godot_error!(
                        "VoxelBlockyLibrary: models must be VoxelBlockyModel resources; this slot stays empty"
                    );
                    taken.push(None);
                }
            }
        }
        taken
    }
}

/// Empty every tangent array of `library`, for a library baked without
/// tangents.
pub(crate) fn strip_tangents(library: &mut voxel_core::meshers::blocky::BakedLibrary) {
    for model in &mut library.models {
        for surface in &mut model.model.surfaces {
            surface.tangents.clear();
        }
        for side in &mut model.model.sides_surfaces {
            for surface in side {
                surface.tangents.clear();
            }
        }
        for surfaces in model.cutout_side_surfaces.values_mut() {
            for surface in surfaces {
                surface.tangents.clear();
            }
        }
    }
}

#[godot_api]
impl VoxelBlockyLibraryGD {
    /// Most models a library may hold.
    #[constant]
    const MAX_MODELS: i64 = 65536;
    /// Most materials a library may index.
    #[constant]
    const MAX_MATERIALS: i64 = 65536;

    /// Bake every model now. Upstream asks for this after building a library
    /// from code; here a bake also happens on first use and after any change,
    /// so this only makes it happen right away.
    #[func]
    fn bake(&mut self) {
        let fresh = Rc::new(self.build_baked_library());
        *self.baked_lock() = Some(fresh);
    }

    /// Forget the last bake. Connected to the `changed` signal of each model.
    #[func]
    fn _on_model_changed(&mut self) {
        *self.baked_lock() = None;
    }

    /// Append a cube model with `color` and return the voxel value that
    /// places it. This port's convenience: the first call puts the empty
    /// model at index 0 first, so 0 stays air and the cube is 1.
    #[func]
    fn add_solid_model(&mut self, r: f32, g: f32, b: f32) -> i32 {
        if self.model_resources.is_empty() {
            let air: Gd<Resource> = Gd::from_init_fn(VoxelBlockyModelEmptyGD::init).upcast();
            self.model_resources.push(Some(air));
        }
        let cube: Gd<Resource> = Gd::from_init_fn(|base| {
            let mut model = VoxelBlockyModelCubeGD::init(base);
            model.set_color_rgba(r, g, b, 1.0);
            model
        })
        .upcast();
        self.add_model(cube)
    }

    /// Append `model` and return its index, the voxel value that places it.
    /// Returns -1 when the library is full. Matches
    /// `VoxelBlockyLibrary::add_model`.
    #[func]
    fn add_model(&mut self, model: Gd<Resource>) -> i32 {
        if self.model_resources.len() >= MAX_BLOCKY_MODELS {
            godot_error!("VoxelBlockyLibrary: it cannot hold more than {MAX_BLOCKY_MODELS} models");
            return -1;
        }
        let index = i32::try_from(self.model_resources.len()).unwrap_or(-1);
        self.watch(&model);
        self.model_resources.push(Some(model));
        *self.baked_lock() = None;
        self.base_mut().emit_changed();
        index
    }

    /// The model at `index`, or `None` when `index` is out of range or the
    /// slot is empty. Matches `VoxelBlockyLibrary::get_model`.
    #[func]
    fn get_model(&self, index: i32) -> Option<Gd<Resource>> {
        usize::try_from(index)
            .ok()
            .and_then(|index| self.model_resources.get(index).cloned().flatten())
    }

    /// Index of the first model whose resource name is `name`, or -1.
    /// Matches `VoxelBlockyLibrary::get_model_index_from_resource_name`.
    #[func]
    fn get_model_index_from_resource_name(&self, name: GString) -> i32 {
        let found = self.model_resources.iter().position(|model| {
            model
                .as_ref()
                .filter(|model| model.is_instance_valid())
                .is_some_and(|model| model.get_name() == name)
        });
        match found {
            Some(index) => i32::try_from(index).unwrap_or(-1),
            None => -1,
        }
    }

    /// Number of slots in `models`, empty ones included.
    #[func]
    fn get_model_count(&self) -> i32 {
        i32::try_from(self.model_resources.len()).unwrap_or(i32::MAX)
    }

    /// Whether `models` holds no model.
    #[func]
    fn is_empty(&self) -> bool {
        self.model_resources.iter().all(Option::is_none)
    }

    /// Remove every model.
    #[func]
    fn clear(&mut self) {
        self.model_resources.clear();
        *self.baked_lock() = None;
    }

    /// The models, in voxel-id order (canonical `models` property): a `null`
    /// entry is an empty slot.
    #[func]
    fn get_models(&self) -> VarArray {
        let mut array = VarArray::new();
        for model in &self.model_resources {
            array.push(
                &model
                    .as_ref()
                    .map_or_else(Variant::nil, |model| model.to_variant()),
            );
        }
        array
    }

    /// Replace the models (canonical `models` property). The index of each
    /// entry is the voxel value that places it, so a model that is not a
    /// blocky model leaves an empty slot rather than shifting the rest.
    #[func]
    fn set_models(&mut self, models: VarArray) {
        let taken = self.take_models(&models);
        self.model_resources = taken;
        *self.baked_lock() = None;
        self.base_mut().emit_changed();
    }

    /// The material of each index the models refer to, as the mesher groups
    /// their surfaces. `null` is the default material, the terrain's own.
    /// Matches `VoxelBlockyLibraryBase::get_materials` once baked.
    #[func]
    fn get_materials(&mut self) -> VarArray {
        let mut array = VarArray::new();
        if let Some(baked) = self.baked() {
            for material in baked.materials.iter() {
                array.push(
                    &material
                        .as_ref()
                        .map_or_else(Variant::nil, |material| material.to_variant()),
                );
            }
        }
        array
    }

    /// Whether tangents are baked into the meshes (upstream default true).
    #[func]
    fn get_bake_tangents(&self) -> bool {
        self.bake_tangents_value
    }

    #[func]
    fn set_bake_tangents(&mut self, enabled: bool) {
        self.bake_tangents_value = enabled;
        *self.baked_lock() = None;
        self.base_mut().emit_changed();
    }
}

// ---------------------------------------------------------------------------
// VoxelFormatGD — Resource for channel format configuration
// ---------------------------------------------------------------------------

/// Channel depth configuration for a VoxelBuffer. Maps each of the 8 channels
/// to a bit depth (8/16/32/64). Wraps [`voxel_core::storage::VoxelFormat`] —
/// `set_channel_depth` configures a channel and `get_channel_depth` reports it.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelFormat)]
pub struct VoxelFormatGD {
    base: Base<Resource>,
    /// The real engine-agnostic format.
    format: voxel_core::storage::VoxelFormat,
    /// The pinned GDScript-facing `_data` property.
    #[export]
    #[var(usage_flags = [STORAGE], get = _get_data, set = _set_data)]
    _data: PhantomVar<VarArray>,
    /// The pinned GDScript-facing `type_depth` property.
    #[export]
    #[var(hint = ENUM, hint_string = "8bit,16bit,32bit", usage_flags = [EDITOR], get = get_type_depth, set = set_type_depth)]
    type_depth: PhantomVar<i32>,
    /// The pinned GDScript-facing `sdf_depth` property.
    #[export]
    #[var(hint = ENUM, hint_string = "8bit,16bit,32bit", usage_flags = [EDITOR], get = get_sdf_depth, set = set_sdf_depth)]
    sdf_depth: PhantomVar<i32>,
    /// The pinned GDScript-facing `indices_depth` property.
    #[export]
    #[var(hint = ENUM, hint_string = "8bit,16bit,32bit", usage_flags = [EDITOR], get = get_indices_depth, set = set_indices_depth)]
    indices_depth: PhantomVar<i32>,
    /// The pinned GDScript-facing `color_depth` property.
    #[export]
    #[var(hint = ENUM, hint_string = "8bit,16bit,32bit", usage_flags = [EDITOR], get = get_color_depth, set = set_color_depth)]
    color_depth: PhantomVar<i32>,
}

#[godot_api]
impl IResource for VoxelFormatGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            format: voxel_core::storage::VoxelFormat::new(),
            _data: PhantomVar::default(),
            color_depth: PhantomVar::default(),
            indices_depth: PhantomVar::default(),
            sdf_depth: PhantomVar::default(),
            type_depth: PhantomVar::default(),
        }
    }
}

#[godot_api]
impl VoxelFormatGD {
    /// The channel depths, for a terrain that uses this format.
    pub(crate) fn core_format(&self) -> voxel_core::storage::VoxelFormat {
        self.format
    }

    /// Set the depth of channel `index` (0-7). `depth`: 0=Bit8, 1=Bit16,
    /// 2=Bit32, 3=Bit64. Invalid values are ignored.
    #[func]
    fn set_channel_depth(&mut self, channel_index: i32, depth: i32) {
        if !(0..8).contains(&channel_index) {
            return;
        }
        let d = match depth {
            0 => voxel_core::storage::ChannelDepth::Bit8,
            1 => voxel_core::storage::ChannelDepth::Bit16,
            2 => voxel_core::storage::ChannelDepth::Bit32,
            3 => voxel_core::storage::ChannelDepth::Bit64,
            _ => return,
        };
        self.format.depths[channel_index as usize] = d;
    }

    /// Get the depth of channel `index` as an integer (0=Bit8, 1=Bit16,
    /// 2=Bit32, 3=Bit64). Returns -1 for invalid index.
    #[func]
    fn get_channel_depth(&self, channel_index: i32) -> i32 {
        if !(0..8).contains(&channel_index) {
            return -1;
        }
        use voxel_core::storage::ChannelDepth;
        match self.format.depths[channel_index as usize] {
            ChannelDepth::Bit8 => 0,
            ChannelDepth::Bit16 => 1,
            ChannelDepth::Bit32 => 2,
            ChannelDepth::Bit64 => 3,
        }
    }

    // ----- Canonical pinned methods (upstream 5828cbeb: VoxelFormat.xml) -----

    /// Clears and formats the `VoxelBuffer` using the current format. Should be
    /// used on a buffer that hasn't been modified yet. Matches
    /// `VoxelFormat::configure_buffer`.
    #[func]
    fn configure_buffer(&self, mut buffer: Gd<crate::voxel_buffer::VoxelBufferGD>) {
        let mut bound = buffer.bind_mut();
        self.format.configure_buffer(bound.core_buffer_mut());
    }

    /// Creates a new `VoxelBuffer` of `size` voxels using the current format.
    /// Matches `VoxelFormat::create_buffer`.
    #[func]
    fn create_buffer(
        &self,
        size: godot::prelude::Vector3i,
    ) -> Option<Gd<crate::voxel_buffer::VoxelBufferGD>> {
        let core_size = voxel_core::math::Vector3i::new(size.x, size.y, size.z);
        let format = self.format;
        Some(Gd::from_init_fn(|base| {
            let mut buffer = voxel_core::storage::VoxelBuffer::with_size(core_size);
            format.configure_buffer(&mut buffer);
            crate::voxel_buffer::VoxelBufferGD::from_core(base, buffer)
        }))
    }

    // ----- Canonical pinned properties (upstream 5828cbeb: VoxelFormat.xml) -----
    // Each depth property delegates to the channel-aware get/set_channel_depth
    // funcs, exactly as the upstream XML declares (setter/getter attributes).

    /// Depth of `CHANNEL_TYPE` (canonical `type_depth`). Matches the upstream
    /// `type_depth` property.
    #[func]
    fn get_type_depth(&self) -> i32 {
        // ChannelId::Type == 0
        self.get_channel_depth(0)
    }

    #[func]
    fn set_type_depth(&mut self, depth: i32) {
        self.set_channel_depth(0, depth);
    }

    /// Depth of `CHANNEL_SDF` (canonical `sdf_depth`).
    #[func]
    fn get_sdf_depth(&self) -> i32 {
        // ChannelId::Sdf == 1
        self.get_channel_depth(1)
    }

    #[func]
    fn set_sdf_depth(&mut self, depth: i32) {
        self.set_channel_depth(1, depth);
    }

    /// Depth of `CHANNEL_COLOR` (canonical `color_depth`).
    #[func]
    fn get_color_depth(&self) -> i32 {
        // ChannelId::Color == 2
        self.get_channel_depth(2)
    }

    #[func]
    fn set_color_depth(&mut self, depth: i32) {
        self.set_channel_depth(2, depth);
    }

    /// Depth of `CHANNEL_INDICES` (canonical `indices_depth`).
    #[func]
    fn get_indices_depth(&self) -> i32 {
        // ChannelId::Indices == 3
        self.get_channel_depth(3)
    }

    #[func]
    fn set_indices_depth(&mut self, depth: i32) {
        self.set_channel_depth(3, depth);
    }

    /// Internal serialization data (canonical `_data` property getter). Returns
    /// the per-channel depth indices as `[type, sdf, color, indices, ...]`.
    /// Matches the upstream `_data` property.
    #[func]
    fn _get_data(&self) -> VarArray {
        let mut array = VarArray::new();
        for index in 0..8 {
            array.push(self.get_channel_depth(index));
        }
        array
    }

    #[func]
    fn _set_data(&mut self, data: VarArray) {
        for (index, value) in data.iter_shared().enumerate().take(8) {
            let Ok(i) = i32::try_from(index) else {
                break;
            };
            let depth: i32 = value.to::<i32>();
            self.set_channel_depth(i, depth);
        }
    }
}

// ---------------------------------------------------------------------------
// VoxelEngineGD — Object singleton for task orchestration
// ---------------------------------------------------------------------------

/// The voxel engine singleton. Wraps a ThreadedTaskRunner for
/// background task processing. Manages real task drain loop.
#[derive(GodotClass)]
#[class(base = Object, tool, rename = VoxelEngine)]
pub struct VoxelEngineGD {
    base: Base<Object>,
    /// Number of background threads (exposed via the canonical
    /// `get_thread_count`/`set_thread_count` #[func]s).
    thread_count: i32,
    runner: Option<voxel_core::tasks::ThreadedTaskRunner>,
}

#[godot_api]
impl IObject for VoxelEngineGD {
    fn init(base: Base<Object>) -> Self {
        Self {
            base,
            thread_count: 4,
            runner: None,
        }
    }
}

#[godot_api]
impl VoxelEngineGD {
    /// Initialize the task runner with the configured thread count.
    #[func]
    fn start(&mut self) {
        let count = self.thread_count.max(1) as usize;
        self.runner = Some(voxel_core::tasks::ThreadedTaskRunner::new(count));
    }

    /// Stop the task runner (waits for all tasks, then shuts down).
    #[func]
    fn stop(&mut self) {
        if let Some(mut runner) = self.runner.take() {
            runner.wait_for_all_tasks();
            runner.shutdown();
        }
    }

    /// Drain completed tasks. Returns the count drained this tick.
    #[func]
    fn process(&mut self) -> i32 {
        if let Some(runner) = &mut self.runner {
            let mut completed = std::collections::VecDeque::new();
            let Ok(count) = runner.try_drain_completed_into(&mut completed) else {
                return 0;
            };
            for completed_task in completed {
                let (task, status, follow_up_tasks) = completed_task.into_generic_parts();
                runner.enqueue_many(follow_up_tasks);
                if status == voxel_core::tasks::TaskCompletionStatus::Finished {
                    task.apply_result();
                }
            }
            count as i32
        } else {
            0
        }
    }

    /// Get the number of remaining (pending + running) tasks.
    #[func]
    fn get_pending_count(&self) -> i32 {
        if let Some(runner) = &self.runner {
            runner.remaining_task_count() as i32
        } else {
            0
        }
    }

    /// Block until all queued tasks complete.
    #[func]
    fn wait_for_all(&mut self) {
        if let Some(runner) = &mut self.runner {
            runner.wait_for_all_tasks();
        }
    }

    // -----------------------------------------------------------------
    // Canonical pinned VoxelEngine API (upstream 5828cbeb).
    // The voxel-core runtime exposes a ThreadedTaskRunner; the remaining
    // canonical surface is reported faithfully or stubbed where there is no
    // backing implementation in the headless binding.
    // -----------------------------------------------------------------

    /// Returns the number of threads currently used internally by the task
    /// runner. Mirrors the configured thread count.
    #[func]
    fn get_thread_count(&self) -> i32 {
        self.thread_count.max(1)
    }

    /// Sets the number of threads to be used internally by the task runner.
    /// Rebuilds the runner immediately in the headless binding.
    #[func]
    fn set_thread_count(&mut self, count: i32) {
        if count < 1 {
            godot_error!("VoxelEngine.set_thread_count: count must be >= 1");
            return;
        }
        self.thread_count = count;
        let n = count as usize;
        self.runner = Some(voxel_core::tasks::ThreadedTaskRunner::new(n));
    }

    /// Tells if the voxel engine is able to create graphics resources from
    /// different threads. The headless binding performs no graphics work, so
    /// this reports `false`.
    #[func]
    fn get_threaded_graphics_resource_building_enabled(&self) -> bool {
        false
    }

    /// Major version number of the voxel engine.
    #[func]
    fn get_version_major(&self) -> i32 {
        Self::VOXEL_VERSION_MAJOR
    }

    /// Minor version number of the voxel engine.
    #[func]
    fn get_version_minor(&self) -> i32 {
        Self::VOXEL_VERSION_MINOR
    }

    /// Patch version number of the voxel engine.
    #[func]
    fn get_version_patch(&self) -> i32 {
        Self::VOXEL_VERSION_PATCH
    }

    /// Major (x), minor (y) and patch (z) version numbers as a vector.
    #[func]
    fn get_version_v(&self) -> Vector3iGd {
        Vector3iGd::new(
            Self::VOXEL_VERSION_MAJOR,
            Self::VOXEL_VERSION_MINOR,
            Self::VOXEL_VERSION_PATCH,
        )
    }

    /// Edition of the voxel engine (`module` or `extension`). This binding is
    /// a GDExtension.
    #[func]
    fn get_version_edition(&self) -> GString {
        "extension".to_godot()
    }

    /// Version status (`dev` or `release`). This binding reports `dev`.
    #[func]
    fn get_version_status(&self) -> GString {
        "dev".to_godot()
    }

    /// Git hash the voxel engine was built from. Reports the binding's crate
    /// version string since no compile-time hash is embedded.
    #[func]
    fn get_version_git_hash(&self) -> GString {
        env!("CARGO_PKG_VERSION").to_godot()
    }

    /// Debug information about shared voxel processing. Reports the thread
    /// runner's current pending count.
    #[func]
    fn get_stats(&self) -> VarDictionary {
        let mut dict = VarDictionary::new();
        let mut thread_pools = VarDictionary::new();
        let mut general = VarDictionary::new();
        let active = self.get_pending_count();
        general.set("tasks", active);
        general.set(
            "active_threads",
            if active > 0 {
                self.get_thread_count()
            } else {
                0
            },
        );
        general.set("thread_count", self.get_thread_count());
        general.set("task_names", &PackedStringArray::new());
        thread_pools.set("general", &general);
        dict.set("thread_pools", &thread_pools);
        let mut tasks = VarDictionary::new();
        tasks.set("streaming", 0_i64);
        tasks.set("meshing", 0_i64);
        tasks.set("generation", 0_i64);
        tasks.set("main_thread", 0_i64);
        tasks.set("gpu", 0_i64);
        dict.set("tasks", &tasks);
        let mut memory_pools = VarDictionary::new();
        memory_pools.set("voxel_used", 0_i64);
        memory_pools.set("voxel_total", 0_i64);
        memory_pools.set("block_count", 0_i64);
        memory_pools.set("std_allocated", 0_i64);
        memory_pools.set("std_deallocated", 0_i64);
        memory_pools.set("std_current", 0_i64);
        dict.set("memory_pools", &memory_pools);
        dict
    }

    /// Runs internal unit tests. The voxel-gdext binding defers testing to the
    /// `cargo test` harness, so this is a stub.
    #[func]
    fn run_tests(&mut self, _options: VarDictionary) {
        godot_print!("VoxelEngine.run_tests: tests are run via `cargo test`");
    }

    #[constant]
    const VOXEL_VERSION_MAJOR: i32 = 1;
    #[constant]
    const VOXEL_VERSION_MINOR: i32 = 2;
    #[constant]
    const VOXEL_VERSION_PATCH: i32 = 0;
}

// ---------------------------------------------------------------------------
// VoxelSaveCompletionTrackerGD — RefCounted for save tracking
// ---------------------------------------------------------------------------

/// Tracks completion of save operations. Used by GDScript to await
/// terrain persistence. The functional API maintains a real pending counter:
/// `mark_pending` increments it, `mark_done` decrements it, and `is_done`
/// reflects whether all saves have completed.
#[derive(GodotClass)]
#[class(base = RefCounted, tool, rename = VoxelSaveCompletionTracker)]
pub struct VoxelSaveCompletionTrackerGD {
    base: Base<RefCounted>,
    /// Number of pending save operations (plain field; exposed via #[func]s).
    pending_count: i32,
    /// Whether all saves are done (pending_count == 0).
    is_done: bool,
    /// Total number of save tasks ever started (canonical
    /// `get_total_tasks`). Increments with each `mark_pending`.
    total_tasks: i32,
    /// Whether the tracker was aborted (canonical `is_aborted`).
    aborted: bool,
}

#[godot_api]
impl IRefCounted for VoxelSaveCompletionTrackerGD {
    fn init(base: Base<RefCounted>) -> Self {
        Self {
            base,
            pending_count: 0,
            is_done: true,
            total_tasks: 0,
            aborted: false,
        }
    }
}

#[godot_api]
impl VoxelSaveCompletionTrackerGD {
    /// Mark a save operation as started (increments pending_count).
    #[func]
    pub(crate) fn mark_pending(&mut self) {
        self.pending_count += 1;
        self.total_tasks += 1;
        self.is_done = false;
    }

    /// Mark a save operation as complete (decrements pending_count). Sets
    /// `is_done` true when the count reaches 0.
    #[func]
    pub(crate) fn mark_done(&mut self) {
        if self.pending_count > 0 {
            self.pending_count -= 1;
        }
        if self.pending_count == 0 {
            self.is_done = true;
        }
    }

    /// Current pending count.
    #[func]
    fn get_pending_count(&self) -> i32 {
        self.pending_count
    }

    /// Whether all saves are done.
    #[func]
    fn get_is_done(&self) -> bool {
        self.is_done
    }

    // -----------------------------------------------------------------
    // Canonical pinned VoxelSaveCompletionTracker API (upstream 5828cbeb).
    // -----------------------------------------------------------------

    /// Number of save tasks still pending (canonical
    /// `get_remaining_tasks`). Equal to `pending_count`.
    #[func]
    fn get_remaining_tasks(&self) -> i32 {
        self.pending_count
    }

    /// Total number of save tasks ever tracked (canonical `get_total_tasks`).
    #[func]
    fn get_total_tasks(&self) -> i32 {
        self.total_tasks
    }

    /// Whether the tracker was aborted (canonical `is_aborted`). The
    /// functional binding never aborts, so this stays `false` unless an
    /// external caller flips it via `set_aborted`.
    #[func]
    fn is_aborted(&self) -> bool {
        self.aborted
    }

    /// Whether all tracked tasks have completed (canonical `is_complete`).
    #[func]
    fn is_complete(&self) -> bool {
        self.is_done
    }
}

// ---------------------------------------------------------------------------
// VoxelDataBlockEnterInfoGD — RefCounted for block enter events
// ---------------------------------------------------------------------------

/// Information about a data block entering the resident set.
/// Emitted as part of terrain lifecycle events.
#[derive(GodotClass)]
#[class(base = RefCounted, tool, rename = VoxelDataBlockEnterInfo)]
pub struct VoxelDataBlockEnterInfoGD {
    base: Base<RefCounted>,
    #[export]
    block_x: i32,
    #[export]
    block_y: i32,
    #[export]
    block_z: i32,
    #[export]
    lod: i32,
    #[export]
    original_position: bool,
    /// Network peer ID of the viewer that caused the block to be referenced
    /// (canonical `get_network_peer_id`).
    network_peer_id: i32,
    /// Whether the block's voxels have ever been edited (canonical
    /// `are_voxels_edited`).
    voxels_edited: bool,
    /// Copy of the block's voxels taken when the notification was built.
    voxels: Option<Gd<crate::voxel_buffer::VoxelBufferGD>>,
}

#[godot_api]
impl IRefCounted for VoxelDataBlockEnterInfoGD {
    fn init(base: Base<RefCounted>) -> Self {
        Self {
            base,
            block_x: 0,
            block_y: 0,
            block_z: 0,
            lod: 0,
            original_position: false,
            network_peer_id: 0,
            voxels_edited: false,
            voxels: None,
        }
    }
}

impl VoxelDataBlockEnterInfoGD {
    /// A notification about the data block at `position`: whether its voxels
    /// were edited, and a copy of them.
    pub(crate) fn new(
        position: Vector3iGd,
        network_peer_id: i32,
        voxels_edited: bool,
        voxels: Option<Gd<crate::voxel_buffer::VoxelBufferGD>>,
    ) -> Gd<Self> {
        Gd::from_init_fn(|base| Self {
            base,
            block_x: position.x,
            block_y: position.y,
            block_z: position.z,
            lod: 0,
            original_position: false,
            network_peer_id,
            voxels_edited,
            voxels,
        })
    }
}

#[godot_api]
impl VoxelDataBlockEnterInfoGD {
    /// Whether this block is at the world origin (0,0,0).
    #[func]
    fn is_at_origin(&self) -> bool {
        self.block_x == 0 && self.block_y == 0 && self.block_z == 0
    }

    /// The LOD level of this block.
    #[func]
    fn get_lod_level(&self) -> i32 {
        self.lod
    }

    // -----------------------------------------------------------------
    // Canonical pinned VoxelDataBlockEnterInfo API (upstream 5828cbeb).
    // The struct is a data carrier; the canonical accessors report the
    // stored fields faithfully.
    // -----------------------------------------------------------------

    /// Gets the position of the data block, in data block coordinates.
    #[func]
    fn get_position(&self) -> Vector3iGd {
        Vector3iGd::new(self.block_x, self.block_y, self.block_z)
    }

    /// Gets which LOD index the data block is in (canonical `get_lod_index`).
    #[func]
    fn get_lod_index(&self) -> i32 {
        self.lod
    }

    /// Gets the network peer ID of the viewer that caused the block to be
    /// referenced.
    #[func]
    fn get_network_peer_id(&self) -> i32 {
        self.network_peer_id
    }

    /// Tells if voxels in the block have ever been edited.
    #[func]
    fn are_voxels_edited(&self) -> bool {
        self.voxels_edited
    }

    /// Gets the voxels the block held when the notification was sent, as a
    /// copy (upstream gives read access to the live block). `null` when the
    /// block had none yet.
    #[func]
    fn get_voxels(&self) -> Option<Gd<crate::voxel_buffer::VoxelBufferGD>> {
        self.voxels.clone()
    }
}

// ---------------------------------------------------------------------------
// VoxelInstanceLibrary — the items an instancer shows
// ---------------------------------------------------------------------------

/// Whether `resource` is one of the three kinds of instance library item.
pub(crate) fn is_instance_item(resource: &Gd<Resource>) -> bool {
    resource.is_class("VoxelInstanceLibraryItem")
        || resource.is_class("VoxelInstanceLibraryMultiMeshItem")
        || resource.is_class("VoxelInstanceLibrarySceneItem")
}

/// Read the shared part of a library item, whichever kind it is.
pub(crate) fn with_instance_item<R>(
    resource: &Gd<Resource>,
    read: impl FnOnce(&InstanceItemCommon) -> R,
) -> Option<R> {
    macro_rules! try_kind {
        ($ty:ty) => {
            if let Ok(item) = resource.clone().try_cast::<$ty>() {
                return Some(read(&item.bind().common));
            }
        };
    }
    try_kind!(VoxelInstanceLibraryItemGD);
    try_kind!(crate::resources3::VoxelInstanceLibraryMultiMeshItemGD);
    try_kind!(crate::resources3::VoxelInstanceLibrarySceneItemGD);
    None
}

/// A library of the items an instancer shows. Its items are the three kinds
/// of `VoxelInstanceLibraryItem`, which are sibling classes here: the library
/// takes and gives them back as resources.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelInstanceLibrary)]
pub struct VoxelInstanceLibraryGD {
    base: Base<Resource>,
    /// The items by their id, whichever kind they are.
    items: BTreeMap<i32, Gd<Resource>>,
    selected_item: Option<Gd<Resource>>,
    #[export]
    #[var(usage_flags = [EDITOR], get = _get_selected_item, set = _set_selected_item)]
    _selected_item: PhantomVar<Option<Gd<Resource>>>,
    /// The items as `[id, item]` pairs, the way scenes save them.
    #[export]
    #[var(usage_flags = [STORAGE], get = _get_data, set = _set_data)]
    _data: PhantomVar<Array<Variant>>,
}

#[godot_api]
impl IResource for VoxelInstanceLibraryGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            items: BTreeMap::new(),
            selected_item: None,
            _data: PhantomVar::default(),
            _selected_item: PhantomVar::default(),
        }
    }
}

#[godot_api]
impl VoxelInstanceLibraryGD {
    #[constant]
    const MAX_ID: i64 = 65535;

    /// Add an item with nothing but where and how its instances go, under the
    /// lowest free id. Returns the id, or -1 when the library is full.
    #[func]
    fn add_named_item(
        &mut self,
        name: GString,
        density: f32,
        min_scale: f32,
        max_scale: f32,
        snap_to_normal: bool,
    ) -> i32 {
        let Some(id) = self.lowest_free_id() else {
            godot_error!("VoxelInstanceLibrary: every id is taken");
            return -1;
        };
        let mut item = VoxelInstanceLibraryItemGD::new_gd();
        item.bind_mut().common = InstanceItemCommon {
            name,
            density,
            min_scale,
            max_scale,
            snap_to_normal,
            ..Default::default()
        };
        self.items.insert(id, item.upcast());
        id
    }

    #[func]
    fn get_item_count(&self) -> i32 {
        i32::try_from(self.items.len()).unwrap_or(i32::MAX)
    }

    #[func]
    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Put `item` under `id`. Only the three kinds of instance library item
    /// are taken.
    #[func]
    fn add_item(&mut self, id: i32, item: Gd<Resource>) {
        if !(0..=Self::MAX_ID as i32).contains(&id) {
            godot_error!(
                "VoxelInstanceLibrary.add_item: id {id} out of range 0..={}",
                Self::MAX_ID
            );
            return;
        }
        if !is_instance_item(&item) {
            godot_error!(
                "VoxelInstanceLibrary.add_item: the item must be a VoxelInstanceLibraryItem, a VoxelInstanceLibraryMultiMeshItem or a VoxelInstanceLibrarySceneItem"
            );
            return;
        }
        self.items.insert(id, item);
    }

    #[func]
    fn clear(&mut self) {
        self.items.clear();
    }

    /// The id of the first item named `name`, in id order, or -1.
    #[func]
    fn find_item_by_name(&self, name: GString) -> i32 {
        let target = name.to_string();
        self.items
            .iter()
            .find(|(_, item)| {
                with_instance_item(item, |common| common.name.to_string() == target) == Some(true)
            })
            .map(|(id, _)| *id)
            .unwrap_or(-1)
    }

    /// Every id, from the lowest.
    #[func]
    fn get_all_item_ids(&self) -> PackedInt32Array {
        self.items.keys().copied().collect()
    }

    #[func]
    fn get_item(&self, id: i32) -> Option<Gd<Resource>> {
        self.items.get(&id).cloned()
    }

    #[func]
    fn remove_item(&mut self, id: i32) {
        self.items.remove(&id);
    }

    /// The items as upstream saves them: a version number, then the id and
    /// the item of each, from the lowest id. A scene upstream saved loads with
    /// its items.
    #[func]
    fn _get_data(&self) -> Array<Variant> {
        let mut data = Array::new();
        data.push(&0.to_variant());
        for id in self.sorted_item_ids() {
            if let Some(item) = self.items.get(&id) {
                data.push(&id.to_variant());
                data.push(&item.to_variant());
            }
        }
        data
    }

    #[func]
    fn _set_data(&mut self, data: Array<Variant>) {
        self.items.clear();
        let mut entries = data.iter_shared();
        let Some(first) = entries.next() else {
            return;
        };
        if first.try_to::<i32>().is_ok() {
            // Upstream's layout: the version, then an id and an item by turns.
            while let (Some(id), Some(item)) = (entries.next(), entries.next()) {
                let (Ok(id), Ok(item)) = (id.try_to::<i32>(), item.try_to::<Gd<Resource>>()) else {
                    continue;
                };
                if is_instance_item(&item) {
                    self.items.insert(id, item);
                }
            }
            return;
        }
        // Earlier builds of this port saved pairs of an id and an item.
        for entry in std::iter::once(first).chain(entries) {
            let Ok(pair) = entry.try_to::<Array<Variant>>() else {
                continue;
            };
            let mut pair = pair.iter_shared();
            let (Some(id), Some(item)) = (pair.next(), pair.next()) else {
                continue;
            };
            let (Ok(id), Ok(item)) = (id.try_to::<i32>(), item.try_to::<Gd<Resource>>()) else {
                continue;
            };
            if is_instance_item(&item) {
                self.items.insert(id, item);
            }
        }
    }

    #[func]
    fn _get_selected_item(&self) -> Option<Gd<Resource>> {
        self.selected_item.clone()
    }

    #[func]
    fn _set_selected_item(&mut self, item: Option<Gd<Resource>>) {
        self.selected_item = item;
    }
}

impl VoxelInstanceLibraryGD {
    /// Every id, from the lowest.
    pub(crate) fn sorted_item_ids(&self) -> Vec<i32> {
        self.items.keys().copied().collect()
    }

    /// The item with `id`, as a resource.
    pub(crate) fn item_resource(&self, id: i32) -> Option<Gd<Resource>> {
        self.items.get(&id).cloned()
    }

    /// The lowest id no item has, or `None` when they all have one.
    fn lowest_free_id(&self) -> Option<i32> {
        (0..=Self::MAX_ID as i32).find(|id| !self.items.contains_key(id))
    }
}

// ---------------------------------------------------------------------------
// Instance library items
// ---------------------------------------------------------------------------
/// What the three kinds of library item hold in common. gdext 0.5 cannot make
/// one custom class inherit another, so `VoxelInstanceLibraryItem`,
/// `VoxelInstanceLibraryMultiMeshItem` and `VoxelInstanceLibrarySceneItem`
/// are sibling classes: each keeps one of these and shows the same surface.
#[derive(Debug, Clone)]
pub(crate) struct InstanceItemCommon {
    pub name: GString,
    /// Probability that a surface point gets an instance, in `0..=1`.
    pub density: f32,
    pub min_scale: f32,
    pub max_scale: f32,
    /// Whether instances lean to follow the slope they stand on.
    pub snap_to_normal: bool,
    /// Offset along the instance's upward axis used when testing for floating
    /// state (upstream default -0.1). Stored, for the floating check.
    pub floating_sdf_offset_along_normal: f32,
    /// Threshold above which the SDF is treated as air, marking the instance
    /// floating (upstream default 0.0). Stored, for the floating check.
    pub floating_sdf_threshold: f32,
    /// Generator used to pick where the item spawns (`None` until assigned).
    pub generator: Option<Gd<Resource>>,
    /// LOD index of the terrain blocks the item spawns in (upstream default
    /// 0). The instancer only spawns in the finest blocks.
    pub lod_index: i32,
    /// Whether the item is saved across sessions (upstream default false).
    pub persistent: bool,
}

impl Default for InstanceItemCommon {
    fn default() -> Self {
        Self {
            name: GString::new(),
            density: 0.1,
            min_scale: 0.8,
            max_scale: 1.2,
            snap_to_normal: true,
            floating_sdf_offset_along_normal: -0.1,
            floating_sdf_threshold: 0.0,
            generator: None,
            lod_index: 0,
            persistent: false,
        }
    }
}

/// The `VoxelInstanceLibraryItem` surface, as one `#[godot_api]` block over a
/// field named `$common`, with the class' own `#[func]`s after it. gdext 0.5
/// cannot make one custom class inherit another, so every kind of item
/// includes the surface.
macro_rules! instance_item_impl {
    ($ty:ty, $common:ident, {$($extra:tt)*}) => {
        #[godot_api]
        impl $ty {
            /// Name of the item, by which the library finds it.
            #[func]
            fn get_item_name(&self) -> GString {
                self.$common.name.clone()
            }

            #[func]
            fn set_item_name(&mut self, name: GString) {
                self.$common.name = name;
            }

            #[func]
            fn get_density(&self) -> f32 {
                self.$common.density
            }

            #[func]
            fn set_density(&mut self, density: f32) {
                self.$common.density = density;
            }

            #[func]
            fn get_min_scale(&self) -> f32 {
                self.$common.min_scale
            }

            #[func]
            fn set_min_scale(&mut self, scale: f32) {
                self.$common.min_scale = scale;
            }

            #[func]
            fn get_max_scale(&self) -> f32 {
                self.$common.max_scale
            }

            #[func]
            fn set_max_scale(&mut self, scale: f32) {
                self.$common.max_scale = scale;
            }

            /// Effective scale range midpoint.
            #[func]
            fn get_average_scale(&self) -> f32 {
                (self.$common.min_scale + self.$common.max_scale) * 0.5
            }

            /// Scale range span (`max_scale - min_scale`).
            #[func]
            fn get_scale_range(&self) -> f32 {
                self.$common.max_scale - self.$common.min_scale
            }

            #[func]
            fn get_snap_to_normal(&self) -> bool {
                self.$common.snap_to_normal
            }

            #[func]
            fn set_snap_to_normal(&mut self, enabled: bool) {
                self.$common.snap_to_normal = enabled;
            }

            /// Whether no instance would be produced.
            #[func]
            fn is_disabled(&self) -> bool {
                self.$common.density <= 0.0
            }

            #[func]
            fn get_floating_sdf_offset_along_normal(&self) -> f32 {
                self.$common.floating_sdf_offset_along_normal
            }

            #[func]
            fn set_floating_sdf_offset_along_normal(&mut self, offset: f32) {
                self.$common.floating_sdf_offset_along_normal = offset;
            }

            #[func]
            fn get_floating_sdf_threshold(&self) -> f32 {
                self.$common.floating_sdf_threshold
            }

            #[func]
            fn set_floating_sdf_threshold(&mut self, threshold: f32) {
                self.$common.floating_sdf_threshold = threshold;
            }

            #[func]
            fn get_generator(&self) -> Option<Gd<Resource>> {
                self.$common.generator.clone()
            }

            #[func]
            fn set_generator(&mut self, generator: Option<Gd<Resource>>) {
                if generator.is_some() {
                    godot_warn!(
                        "VoxelInstanceLibraryItem.set_generator: this port has no instance generators yet, so the item goes on scattering at random"
                    );
                }
                self.$common.generator = generator;
            }

            #[func]
            fn get_lod_index(&self) -> i32 {
                self.$common.lod_index
            }

            #[func]
            fn set_lod_index(&mut self, index: i32) {
                self.$common.lod_index = index;
            }

            #[func]
            fn is_persistent(&self) -> bool {
                self.$common.persistent
            }

            #[func]
            fn set_persistent(&mut self, persistent: bool) {
                if persistent {
                    godot_warn!(
                        "VoxelInstanceLibraryItem.set_persistent: this port does not save instances in the stream yet"
                    );
                }
                self.$common.persistent = persistent;
            }

            $($extra)*
        }
    };
}

pub(crate) use instance_item_impl;

// ---------------------------------------------------------------------------
// VoxelInstanceLibraryItemGD — one scatter item, without a look of its own
// ---------------------------------------------------------------------------
/// A scatter item of an instance library: where and how its instances go.
/// Upstream's base class of the items with a mesh or a scene, which are
/// sibling classes here.
#[derive(GodotClass)]
#[class(base = Resource, tool, rename = VoxelInstanceLibraryItem)]
pub struct VoxelInstanceLibraryItemGD {
    base: Base<Resource>,
    common: InstanceItemCommon,
    /// Name of the item, by which the library finds it.
    #[export]
    #[var(get = get_item_name, set = set_item_name)]
    name: PhantomVar<GString>,
    /// LOD index of the terrain blocks the item spawns in.
    #[export]
    #[var(hint = RANGE, hint_string = "0,8,1", get = get_lod_index, set = set_lod_index)]
    lod_index: PhantomVar<i32>,
    /// Generator picking where the item spawns.
    #[export]
    #[var(get = get_generator, set = set_generator)]
    generator: PhantomVar<Option<Gd<Resource>>>,
    /// Whether the item is saved across sessions.
    #[export]
    #[var(get = is_persistent, set = set_persistent)]
    persistent: PhantomVar<bool>,
    /// Placement density.
    #[export]
    #[var(get = get_density, set = set_density)]
    density: PhantomVar<f32>,
    /// Minimum random scale.
    #[export]
    #[var(get = get_min_scale, set = set_min_scale)]
    min_scale: PhantomVar<f32>,
    /// Maximum random scale.
    #[export]
    #[var(get = get_max_scale, set = set_max_scale)]
    max_scale: PhantomVar<f32>,
    /// Whether instances follow the slope they stand on.
    #[export]
    #[var(get = get_snap_to_normal, set = set_snap_to_normal)]
    snap_to_normal: PhantomVar<bool>,
    /// Threshold above which the SDF counts as air for the floating check.
    #[export_group(name = "Auto-removal detection")]
    #[export]
    #[var(get = get_floating_sdf_threshold, set = set_floating_sdf_threshold)]
    floating_sdf_threshold: PhantomVar<f32>,
    /// Offset along the instance's upward axis for the floating check.
    #[export]
    #[var(
        get = get_floating_sdf_offset_along_normal,
        set = set_floating_sdf_offset_along_normal
    )]
    floating_sdf_offset_along_normal: PhantomVar<f32>,
}

#[godot_api]
impl IResource for VoxelInstanceLibraryItemGD {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            common: InstanceItemCommon::default(),
            density: PhantomVar::default(),
            min_scale: PhantomVar::default(),
            max_scale: PhantomVar::default(),
            snap_to_normal: PhantomVar::default(),
            floating_sdf_offset_along_normal: PhantomVar::default(),
            floating_sdf_threshold: PhantomVar::default(),
            generator: PhantomVar::default(),
            lod_index: PhantomVar::default(),
            name: PhantomVar::default(),
            persistent: PhantomVar::default(),
        }
    }
}

instance_item_impl!(VoxelInstanceLibraryItemGD, common, {});

#[cfg(test)]
mod tests {
    /// The transvoxel configuration must reach every core mesher field: SDF
    /// channel, edge-clamp margin (clamped to the 0..=0.5 contract) and the
    /// transitions gate.
    #[test]
    fn transvoxel_core_mesher_from_config_maps_all_fields() {
        // Pinned defaults (edge_clamp_margin 0.02, transitions on).
        let mesher = transvoxel_core_mesher_from_config(
            voxel_core::storage::ChannelId::Sdf.index(),
            VoxelMesherTransvoxelGD::EDGE_CLAMP_MARGIN_DEFAULT,
            true,
        );
        assert_eq!(mesher.edge_clamp_margin(), 0.02);
        assert!(mesher.transitions_enabled());

        // Every field round-trips; the margin is clamped to [0, 0.5].
        let mesher = transvoxel_core_mesher_from_config(3, 0.75, false);
        assert_eq!(mesher.edge_clamp_margin(), 0.5);
        assert!(!mesher.transitions_enabled());
        assert_eq!(mesher.used_channels_mask(), 1u32 << 3);

        // Non-finite margins disable clamping.
        let mesher = transvoxel_core_mesher_from_config(0, f32::NAN, true);
        assert_eq!(mesher.edge_clamp_margin(), 0.0);
    }

    /// The cubes color-mode constants (0/1/2) map onto the core enum
    /// variants, the palette is forwarded by value, and the greedy toggle +
    /// color channel reach the core mesher.
    #[test]
    fn cubes_config_maps_all_color_modes_and_forwards_palette() {
        assert_eq!(
            cubes_color_mode_from_int(VoxelMesherCubesGD::COLOR_RAW),
            Some(CubesColorMode::Raw)
        );
        assert_eq!(
            cubes_color_mode_from_int(VoxelMesherCubesGD::COLOR_MESHER_PALETTE),
            Some(CubesColorMode::Palette)
        );
        assert_eq!(
            cubes_color_mode_from_int(VoxelMesherCubesGD::COLOR_SHADER_PALETTE),
            Some(CubesColorMode::ShaderPalette)
        );
        assert_eq!(cubes_color_mode_from_int(3), None);
        assert_eq!(cubes_color_mode_from_int(-1), None);

        let mut palette = ColorPalette::default();
        palette.set_color8(7, voxel_core::math::Color8::new(1, 2, 3, 4));
        let mesher = cubes_core_mesher_from_config(
            VoxelMesherCubesGD::COLOR_MESHER_PALETTE,
            false,
            5,
            palette.clone(),
        );
        assert_eq!(mesher.color_mode(), CubesColorMode::Palette);
        assert!(!mesher.is_greedy());
        assert_eq!(mesher.used_channels_mask(), 1u32 << 5);
        assert_eq!(mesher.palette(), &palette);
        // Unknown mode values fall back to the upstream default (COLOR_RAW).
        let fallback = cubes_core_mesher_from_config(99, true, 2, ColorPalette::default());
        assert_eq!(fallback.color_mode(), CubesColorMode::Raw);
    }

    /// Upstream parity of the palette-mode guard: `COLOR_RAW` never needs a
    /// palette; both palette modes do.
    #[test]
    fn cubes_palette_mode_guard_mirrors_upstream() {
        assert!(cubes_palette_mode_satisfied(
            VoxelMesherCubesGD::COLOR_RAW,
            false
        ));
        assert!(cubes_palette_mode_satisfied(
            VoxelMesherCubesGD::COLOR_MESHER_PALETTE,
            true
        ));
        assert!(cubes_palette_mode_satisfied(
            VoxelMesherCubesGD::COLOR_SHADER_PALETTE,
            true
        ));
        assert!(!cubes_palette_mode_satisfied(
            VoxelMesherCubesGD::COLOR_MESHER_PALETTE,
            false
        ));
        assert!(!cubes_palette_mode_satisfied(
            VoxelMesherCubesGD::COLOR_SHADER_PALETTE,
            false
        ));
    }

    /// `generate_mesh_from_image` input validation: empty images, compressed
    /// images, oversized pixel counts and non-finite / too-small voxel sizes
    /// are all rejected; the pixel packing writes `0xRRGGBBAA`.
    #[test]
    fn cubes_generate_mesh_from_image_rejects_invalid_inputs() {
        let ok = validate_image_mesh_request(16, 16, false, false, 1.0);
        assert_eq!(ok, Ok(()));
        // Empty / non-positive dimensions.
        assert!(validate_image_mesh_request(0, 16, true, false, 1.0).is_err());
        assert!(validate_image_mesh_request(16, -1, true, false, 1.0).is_err());
        // Compressed images.
        assert!(validate_image_mesh_request(16, 16, false, true, 1.0).is_err());
        // Over the 65536-pixel script workload budget.
        assert!(validate_image_mesh_request(256, 257, false, false, 1.0).is_err());
        assert_eq!(
            validate_image_mesh_request(256, 256, false, false, 1.0),
            Ok(())
        );
        // voxel_size must be finite and greater than 0.001 (upstream bound).
        assert!(validate_image_mesh_request(16, 16, false, false, 0.0).is_err());
        assert!(validate_image_mesh_request(16, 16, false, false, 0.001).is_err());
        assert!(validate_image_mesh_request(16, 16, false, false, f32::NAN).is_err());
        assert!(validate_image_mesh_request(16, 16, false, false, f32::INFINITY).is_err());

        // Pixel decode packs each float color as 0xRRGGBBAA.
        let packed = image_pixels_to_raw_u32(&[
            Color::from_rgba(1.0, 0.0, 0.0, 1.0),
            Color::from_rgba(0.0, 1.0, 0.0, 0.5),
        ]);
        assert_eq!(packed, vec![0xFF00_00FF, 0x00FF_007F]);
    }

    /// Y-flip/pad indexing for `generate_mesh_from_image`: image rows grow
    /// downwards while world Y grows upwards, so the top image row maps to
    /// the highest voxel row; the grid padding shifts everything by one.
    #[test]
    fn image_pixel_to_padded_xy_flips_y_and_pads() {
        // 8x8 image, padding 1: pixel (7, 0) — top-right — → voxel (8, 8).
        assert_eq!(image_pixel_to_padded_xy(7, 8, 8, 1), (8, 8));
        // Pixel (0, 7) — bottom-left — → voxel (1, 1).
        assert_eq!(image_pixel_to_padded_xy(56, 8, 8, 1), (1, 1));
        // Without padding: the Y flip alone (row 0 of a 3-row image → y 2).
        assert_eq!(image_pixel_to_padded_xy(0, 4, 3, 0), (0, 2));
    }

    /// Pinned palette-index contract used by `set_color`/`get_color`.
    #[test]
    fn palette_index_validation_covers_the_256_entries() {
        assert_eq!(validate_palette_index(0), Ok(0));
        assert_eq!(validate_palette_index(255), Ok(255));
        assert!(validate_palette_index(-1).is_err());
        assert!(validate_palette_index(256).is_err());
        assert!(validate_palette_index(i32::MAX).is_err());
    }

    use super::{
        cubes_color_mode_from_int, cubes_core_mesher_from_config, cubes_palette_mode_satisfied,
        image_pixel_to_padded_xy, image_pixels_to_raw_u32, transvoxel_core_mesher_from_config,
        validate_enum_int, validate_finite_float, validate_image_mesh_request,
        validate_mesher_channel, validate_palette_index, validate_shadow_side, VoxelMesherCubesGD,
        VoxelMesherTransvoxelGD,
    };
    use godot::builtin::Color;
    use voxel_core::meshers::builtin::CubesColorMode;
    use voxel_core::meshers::cubes::palette::ColorPalette;
    use voxel_core::meshers::VoxelMesher;
    use voxel_core::storage::voxel_buffer::MAX_CHANNELS;

    #[test]
    fn mesher_channel_validation_rejects_every_out_of_range_value() {
        assert!(validate_mesher_channel(-1).is_err());
        assert_eq!(validate_mesher_channel(0), Ok(0));
        assert_eq!(
            validate_mesher_channel((MAX_CHANNELS - 1) as i32),
            Ok(MAX_CHANNELS - 1)
        );
        assert!(validate_mesher_channel(MAX_CHANNELS as i32).is_err());
        assert!(validate_mesher_channel(i32::MAX).is_err());
    }

    #[test]
    fn finite_float_validation_rejects_non_finite_values() {
        assert_eq!(validate_finite_float(0.0), Ok(0.0));
        assert_eq!(validate_finite_float(-12.5), Ok(-12.5));
        assert!(validate_finite_float(f32::INFINITY).is_err());
        assert!(validate_finite_float(f32::NEG_INFINITY).is_err());
        assert!(validate_finite_float(f32::NAN).is_err());
    }

    #[test]
    fn enum_int_validation_enforces_inclusive_range() {
        assert_eq!(validate_enum_int(0, 0, 2), Ok(0));
        assert_eq!(validate_enum_int(2, 0, 2), Ok(2));
        assert!(validate_enum_int(-1, 0, 2).is_err());
        assert!(validate_enum_int(3, 0, 2).is_err());
    }

    #[test]
    fn shadow_side_validation_accepts_zero_through_five() {
        assert_eq!(validate_shadow_side(0), Ok(0));
        assert_eq!(validate_shadow_side(5), Ok(5));
        assert!(validate_shadow_side(-1).is_err());
        assert!(validate_shadow_side(6).is_err());
    }
}
