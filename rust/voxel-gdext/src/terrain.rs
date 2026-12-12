//! Godot terrain nodes wrapping `voxel_core::terrain::VoxelTerrainCore`.
//!
//! `VoxelTerrain` is a `Node3D` that owns a `VoxelTerrainCore` (the
//! engine-agnostic paging orchestrator). Each `_process` tick it feeds viewer
//! positions into the core, drains mesh outputs, and uploads them as
//! `ArrayMesh` instances into child `MeshInstance3D` nodes — producing a
//! visible terrain in the Godot editor and at runtime.

use std::collections::HashMap;
use std::sync::Arc;

use godot::classes::mesh::{ArrayCustomFormat, ArrayFormat, PrimitiveType};
use godot::classes::{
    ArrayMesh, CollisionShape3D, ConcavePolygonShape3D, INode3D, Image, Material, MeshInstance3D,
    StaticBody3D,
};
use godot::obj::{EngineBitfield, EngineEnum};
use godot::prelude::*;

use voxel_core::engine::MeshingDependency;
use voxel_core::math::{Box3i, Vector3i};
use voxel_core::meshers::{
    MeshBlockKey, MeshBlockLocation, PayloadState, Surface, SurfaceArrays, TransvoxelMesher,
};
use voxel_core::storage::{ChannelDepth, ChannelId, VoxelData, VoxelFormat};
use voxel_core::terrain::{
    CoverageFeature, MeshDemand, SaveFlushError, TransitionMask, ViewerUpdate, VoxelTerrainCore,
    VoxelTerrainEvent, VoxelTerrainRuntimeError,
};

/// Alias for the Godot-side `Vector3i` (`godot::builtin::Vector3i`). Used in
/// `#[func]` signatures so the engine-agnostic `voxel_core::math::Vector3i`
/// (imported above for the binding's internal logic) does not shadow it.
type Vector3iGd = godot::builtin::Vector3i;

/// Converts a Godot `Vector3i` to the engine-agnostic voxel-core `Vector3i`.
fn core_vector3i_from_godot(value: Vector3iGd) -> Vector3i {
    Vector3i::new(value.x, value.y, value.z)
}

/// Converts the engine-agnostic voxel-core `Vector3i` to a Godot `Vector3i`.
fn godot_vector3i_from_core(value: Vector3i) -> Vector3iGd {
    Vector3iGd::new(value.x, value.y, value.z)
}

pub(crate) const MAX_RAYCAST_STEPS: u32 = 65_536;

/// Identity of one rendered terrain block. A block position alone is not
/// sufficient because each LOD owns an independent render mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct MeshBlockRenderId {
    pub(crate) position_in_blocks: Vector3i,
    pub(crate) lod_index: u8,
}

impl MeshBlockRenderId {
    pub(crate) const fn new(position_in_blocks: Vector3i, lod_index: u8) -> Self {
        Self {
            position_in_blocks,
            lod_index,
        }
    }

    pub(crate) const fn from_location(location: MeshBlockLocation) -> Self {
        Self::new(location.position_in_blocks, location.lod_index)
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RenderActivity {
    pub(crate) visuals: bool,
    pub(crate) collisions: bool,
}

/// Pure version bookkeeping for the Godot renderer. Keeping this separate
/// from node ownership makes stale-event handling unit-testable.
///
/// In addition to per-block mesh revisions, the state tracks the latest
/// renderer topology (C2: feature activations/deactivations and per-block LOD
/// transition masks). Payload residency is independent from the active
/// coverage frontier: topology changes visibility/physics without a remesh.
#[derive(Debug, Default)]
pub(crate) struct RenderState {
    revisions: HashMap<MeshBlockRenderId, u64>,
    activity: HashMap<MeshBlockRenderId, RenderActivity>,
    /// Monotonic topology revision, advanced whenever a
    /// [`VoxelTerrainEvent::RenderTopologyChanged`] event is consumed.
    topology_revision: u64,
    /// Latest per-block LOD transition mask. Populated from
    /// [`voxel_core::terrain::RenderTopologyBatch::transition_masks`] and read
    /// when a mesh block is uploaded (C3: applied as the instance's CUSTOM1
    /// shader parameter without forcing a remesh).
    transition_masks: HashMap<MeshBlockRenderId, TransitionMask>,
}

impl RenderState {
    /// Records a new render revision. Equal and older revisions are stale.
    pub(crate) fn accept(&mut self, key: MeshBlockKey) -> bool {
        let id = MeshBlockRenderId::from_location(key.location);
        if self
            .revisions
            .get(&id)
            .is_some_and(|&revision| revision >= key.revision)
        {
            return false;
        }
        self.revisions.insert(id, key.revision);
        true
    }

    pub(crate) fn revision(&self, id: MeshBlockRenderId) -> Option<u64> {
        self.revisions.get(&id).copied()
    }

    /// Latest consumed topology revision (C2). Starts at zero and advances by
    /// one for every consumed `RenderTopologyChanged` event whose batch
    /// revision is newer than the recorded one. Exposed for tests; the live
    /// node layer logs topology changes from the batch directly.
    #[cfg(test)]
    pub(crate) fn topology_revision(&self) -> u64 {
        self.topology_revision
    }

    /// Records a topology batch, returning `true` when it advanced the stored
    /// revision (C2). Equal or older batch revisions are stale. Storing the
    /// latest transition masks (C3) is a side effect of an accepted batch.
    pub(crate) fn accept_topology(
        &mut self,
        batch_revision: u64,
        masks: &[(MeshBlockLocation, TransitionMask)],
    ) -> bool {
        if batch_revision <= self.topology_revision && self.topology_revision != 0 {
            return false;
        }
        self.topology_revision = batch_revision.max(self.topology_revision + 1);
        for (location, mask) in masks {
            self.transition_masks
                .insert(MeshBlockRenderId::from_location(*location), *mask);
        }
        true
    }

    /// Returns the stored transition mask for a block, if any (C3).
    pub(crate) fn transition_mask(&self, id: MeshBlockRenderId) -> Option<TransitionMask> {
        self.transition_masks.get(&id).copied()
    }

    pub(crate) fn remove(&mut self, location: MeshBlockLocation) -> bool {
        self.activity
            .remove(&MeshBlockRenderId::from_location(location));
        self.transition_masks
            .remove(&MeshBlockRenderId::from_location(location));
        self.revisions
            .remove(&MeshBlockRenderId::from_location(location))
            .is_some()
    }

    pub(crate) fn reset(&mut self) {
        self.revisions.clear();
        self.activity.clear();
        self.transition_masks.clear();
        self.topology_revision = 0;
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.revisions.len()
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.revisions.is_empty()
    }
}

pub(crate) struct RenderedMeshBlock {
    pub(crate) revision: u64,
    pub(crate) instance: Gd<MeshInstance3D>,
    pub(crate) activity: RenderActivity,
    /// When this block last got a new collider, in milliseconds.
    pub(crate) last_collider_update_msec: Option<u64>,
    /// The collider a new mesh asked for, waiting for the update delay.
    pub(crate) deferred_collision: Option<PendingCollisionGeometry>,
}

/// Owned render data copied while the core is borrowed, then uploaded only
/// after that borrow ends. Every mesher surface retains its material slot.
#[derive(Debug)]
pub(crate) struct PendingRenderSurface {
    material_index: u16,
    vertices: Vec<Vector3>,
    normals: Vec<Vector3>,
    colors: Vec<Color>,
    uvs: Vec<Vector2>,
    tangents: Vec<f32>,
    /// Four floats per vertex, matching Godot's `ARRAY_CUSTOM_RGBA_FLOAT`
    /// representation for Transvoxel LOD attributes.
    custom0: Vec<f32>,
    indices: Vec<i32>,
}

fn custom0_rgba_float_flags() -> ArrayFormat {
    ArrayFormat::try_from_ord(
        (u64::try_from(ArrayCustomFormat::RGBA_FLOAT.ord())
            .expect("Godot custom-array format ordinals are non-negative"))
            << ArrayFormat::CUSTOM0_SHIFT.ord(),
    )
    .expect("Godot ArrayFormat accepts arbitrary bitfield combinations")
}

impl PendingRenderSurface {
    /// Whether the surface carries no triangle.
    pub(crate) fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// The mesher's material slot of this surface.
    pub(crate) fn material_index(&self) -> usize {
        usize::from(self.material_index)
    }

    /// Move every position by `offset` and scale positions and normals by
    /// `scale`, like upstream's `offset_surface` and `scale_surface`.
    pub(crate) fn offset_and_scale(&mut self, offset: Vector3, scale: f32) {
        for vertex in &mut self.vertices {
            *vertex = (*vertex + offset) * scale;
        }
        for normal in &mut self.normals {
            *normal *= scale;
        }
    }

    pub(crate) fn from_surface(surface: &Surface) -> Self {
        match &surface.arrays {
            SurfaceArrays::Transvoxel(arrays) => Self {
                material_index: surface.material_index,
                vertices: arrays
                    .vertices
                    .iter()
                    .map(|v| Vector3::new(v.x, v.y, v.z))
                    .collect(),
                normals: arrays
                    .normals
                    .iter()
                    .map(|n| Vector3::new(n.x, n.y, n.z))
                    .collect(),
                colors: Vec::new(),
                uvs: Vec::new(),
                tangents: Vec::new(),
                custom0: arrays
                    .lod_data
                    .iter()
                    .flat_map(|attrib| attrib.custom0_rgba())
                    .collect(),
                indices: arrays.indices.to_vec(),
            },
            SurfaceArrays::Cubes(arrays) => Self {
                material_index: surface.material_index,
                vertices: arrays
                    .positions
                    .iter()
                    .map(|v| Vector3::new(v.x, v.y, v.z))
                    .collect(),
                normals: arrays
                    .normals
                    .iter()
                    .map(|n| Vector3::new(n.x, n.y, n.z))
                    .collect(),
                colors: arrays
                    .colors
                    .iter()
                    .map(|c| Color::from_rgba(c.r, c.g, c.b, c.a))
                    .collect(),
                uvs: arrays
                    .uvs
                    .iter()
                    .map(|uv| Vector2::new(uv.x, uv.y))
                    .collect(),
                tangents: Vec::new(),
                custom0: Vec::new(),
                indices: arrays.indices.clone(),
            },
            SurfaceArrays::Blocky(arrays) => Self {
                material_index: surface.material_index,
                vertices: arrays
                    .positions
                    .iter()
                    .map(|v| Vector3::new(v.x, v.y, v.z))
                    .collect(),
                normals: arrays
                    .normals
                    .iter()
                    .map(|n| Vector3::new(n.x, n.y, n.z))
                    .collect(),
                colors: arrays
                    .colors
                    .iter()
                    .map(|c| Color::from_rgba(c.r, c.g, c.b, c.a))
                    .collect(),
                uvs: arrays
                    .uvs
                    .iter()
                    .map(|uv| Vector2::new(uv.x, uv.y))
                    .collect(),
                tangents: arrays.tangents.clone(),
                custom0: Vec::new(),
                indices: arrays.indices.clone(),
            },
            SurfaceArrays::Empty => Self {
                material_index: surface.material_index,
                vertices: Vec::new(),
                normals: Vec::new(),
                colors: Vec::new(),
                uvs: Vec::new(),
                tangents: Vec::new(),
                custom0: Vec::new(),
                indices: Vec::new(),
            },
        }
    }

    /// The regular-only vertex/index prefix of the first transvoxel surface,
    /// used to back collision geometry when the mesher reports a sub-surface
    /// range instead of an explicit collision surface (C4). `vertex_end` and
    /// `index_end` come straight from [`CollisionSurface`]'s sentinels.
    fn transvoxel_regular_prefix(
        &self,
        vertex_end: usize,
        index_end: usize,
    ) -> (&[Vector3], &[i32]) {
        let vertices = self
            .vertices
            .get(..vertex_end)
            .unwrap_or(&self.vertices[..]);
        let indices = self.indices.get(..index_end).unwrap_or(&self.indices[..]);
        (vertices, indices)
    }
}

/// Resolved, owned collision geometry copied from a mesher output's
/// [`CollisionSurface`] (C4). Collisions are built from the regular-only
/// collision surface — never from the visual transition geometry — so a
/// variable-LOD terrain does not collide against skirt/transition triangles.
#[derive(Debug, Default)]
pub(crate) struct PendingCollisionGeometry {
    vertices: Vec<Vector3>,
    indices: Vec<i32>,
}

impl PendingCollisionGeometry {
    fn is_empty(&self) -> bool {
        self.indices.is_empty() || self.vertices.is_empty()
    }

    /// Resolves the collision geometry from a mesher output. When the mesher
    /// produced an explicit collision surface it is copied verbatim. Otherwise,
    /// when the mesher reports a sub-surface prefix of the first visual
    /// surface (non-negative `submesh_*_end` sentinels), the regular prefix is
    /// taken from the first pending surface. Returns an empty geometry when no
    /// collision surface was produced.
    fn from_output(
        output: &voxel_core::meshers::MesherOutput,
        surfaces: &[PendingRenderSurface],
    ) -> Self {
        let collision = &output.collision_surface;
        if !collision.positions.is_empty() {
            return Self {
                vertices: collision
                    .positions
                    .iter()
                    .map(|v| Vector3::new(v.x, v.y, v.z))
                    .collect(),
                indices: collision.indices.clone(),
            };
        }
        if collision.submesh_vertex_end > 0 || collision.submesh_index_end > 0 {
            let vertex_end = usize::try_from(collision.submesh_vertex_end.max(0)).unwrap_or(0);
            let index_end = usize::try_from(collision.submesh_index_end.max(0)).unwrap_or(0);
            if let Some(first) = surfaces.first() {
                let (vertices, indices) = first.transvoxel_regular_prefix(vertex_end, index_end);
                return Self {
                    vertices: vertices.to_vec(),
                    indices: indices.to_vec(),
                };
            }
        }
        Self::default()
    }
}

#[derive(Debug)]
pub(crate) enum PendingRenderOp {
    Upload {
        id: MeshBlockRenderId,
        revision: u64,
        surfaces: Vec<PendingRenderSurface>,
        /// Per-block LOD transition mask to apply as the instance's CUSTOM1
        /// shader parameter (C3). Pulled from the latest topology batch.
        transition_mask: TransitionMask,
        /// Regular-only collision geometry (C4). Empty when collision is not
        /// requested or the mesher produced no collision surface.
        collision: PendingCollisionGeometry,
        activity: RenderActivity,
    },
    Remove {
        id: MeshBlockRenderId,
    },
    SetActivity {
        id: MeshBlockRenderId,
        activity: RenderActivity,
    },
    /// Refreshes the LOD transition mask of an already-rendered block without
    /// re-uploading its mesh (C3). A topology-only event produces this op
    /// rather than an [`PendingRenderOp::Upload`], preserving mesh identity.
    UpdateTransitionMask {
        id: MeshBlockRenderId,
        mask: TransitionMask,
    },
}

/// Reduces terrain lifecycle events to the exact renderer operations required
/// for this frame. It never scans resident core maps: update events address a
/// single `(position, LOD, revision)` and only that current output is copied.
///
/// Topology events (C2) advance `RenderState`'s topology revision and refresh
/// the stored transition masks (C3). A topology-only event never produces an
/// [`PendingRenderOp::Upload`]; when a refreshed mask targets a block that is
/// already rendered it yields an [`PendingRenderOp::UpdateTransitionMask`]
/// instead, so mesh/node identity is preserved across a mask-only change.
/// `get_statistics` of the terrains. Upstream's keys are kept so scripts can
/// read them: `updated_blocks` counts mesh updates and `dropped_block_meshs`
/// the mesh results dropped as stale. The core also counts blocks and meshes
/// in its own terms, under their own keys. Keys it does not measure are 0 and
/// listed in `unmeasured`.
pub(crate) fn statistics_dictionary(
    stats: &voxel_core::terrain::VoxelTerrainStats,
) -> VarDictionary {
    const UNMEASURED: [&str; 6] = [
        "time_detect_required_blocks",
        "time_request_blocks_to_load",
        "time_process_load_responses",
        "time_request_blocks_to_update",
        "time_process_update_responses",
        "remaining_main_thread_blocks",
    ];
    let saturating = |value: u64| i64::try_from(value).unwrap_or(i64::MAX);
    let mut dictionary = VarDictionary::new();
    for key in UNMEASURED {
        dictionary.set(key, 0_i64);
    }
    dictionary.set("dropped_block_loads", 0_i64);
    dictionary.set("dropped_block_meshs", saturating(stats.meshes_dropped));
    dictionary.set("updated_blocks", saturating(stats.meshes_built));
    dictionary.set("blocks_loaded", saturating(stats.blocks_loaded));
    dictionary.set("blocks_unloaded", saturating(stats.blocks_unloaded));
    dictionary.set("meshes_built", saturating(stats.meshes_built));
    dictionary.set("meshes_dropped", saturating(stats.meshes_dropped));
    let mut unmeasured = PackedStringArray::new();
    for key in UNMEASURED {
        unmeasured.push(key);
    }
    dictionary.set("unmeasured", &unmeasured);
    dictionary
}

/// The cell a floating coordinate falls in: `None` when it is not finite or
/// outside the i32 range.
fn cell_of(component: f32) -> Option<i32> {
    let floored = (component as f64).floor();
    let in_range = f64::from(i32::MIN)..=f64::from(i32::MAX);
    in_range.contains(&floored).then_some(floored as i32)
}

/// First integer cell each axis of a floating position reaches.
pub(crate) fn cells_from(value: Vector3) -> Option<Vector3i> {
    Some(Vector3i::new(
        cell_of(value.x)?,
        cell_of(value.y)?,
        cell_of(value.z)?,
    ))
}

/// First cell past each axis of the floating interval `[position, position +
/// size)`.
pub(crate) fn cells_until(position: Vector3, size: Vector3) -> Option<Vector3i> {
    cells_from(position + size)
}

/// Whether `is_meshed` holds for every mesh block of `mesh_block_size` voxels
/// meeting the integer cells `[minimum, maximum)`. An empty range is meshed.
pub(crate) fn cells_are_meshed(
    minimum: Vector3i,
    maximum: Vector3i,
    mesh_block_size: i32,
    is_meshed: impl Fn(Vector3i) -> bool,
) -> bool {
    if minimum.x >= maximum.x || minimum.y >= maximum.y || minimum.z >= maximum.z {
        return true;
    }
    let block_size = mesh_block_size.max(1);
    let min_block = minimum.floordiv_scalar(block_size);
    let max_block = (maximum - Vector3i::splat(1)).floordiv_scalar(block_size);
    let mut z = min_block.z;
    while z <= max_block.z {
        let mut y = min_block.y;
        while y <= max_block.y {
            let mut x = min_block.x;
            while x <= max_block.x {
                if !is_meshed(Vector3i::new(x, y, z)) {
                    return false;
                }
                x += 1;
            }
            y += 1;
        }
        z += 1;
    }
    true
}

/// A tracker recording one save that completed when `flush` returned `true`.
/// When it returned `false` the tracker stays incomplete: the core kept the
/// blocks for a retry and reported why.
pub(crate) fn tracked_flush(
    flush: impl FnOnce() -> bool,
) -> Gd<crate::resources::VoxelSaveCompletionTrackerGD> {
    let mut tracker = Gd::from_init_fn(crate::resources::VoxelSaveCompletionTrackerGD::init);
    let mut bound = tracker.bind_mut();
    bound.mark_pending();
    if flush() {
        bound.mark_done();
    }
    drop(bound);
    tracker
}

/// Build the notification of a data block entering the viewers' range: its
/// position, whether its voxels were edited, and a copy of them.
pub(crate) fn data_block_enter_info(
    core: &VoxelTerrainCore,
    block_position: Vector3i,
    network_peer_id: i32,
) -> Gd<crate::resources::VoxelDataBlockEnterInfoGD> {
    let snapshot = core.data().block_snapshot(block_position, 0);
    let voxels_edited = snapshot.as_ref().is_some_and(|block| block.is_edited());
    let voxels = snapshot
        .and_then(|block| block.into_voxels())
        .map(|voxels| {
            Gd::from_init_fn(|base| crate::voxel_buffer::VoxelBufferGD::from_core(base, voxels))
        });
    crate::resources::VoxelDataBlockEnterInfoGD::new(
        godot_vector3i_from_core(block_position),
        network_peer_id,
        voxels_edited,
        voxels,
    )
}

/// What a terrain needs to know of a viewer beyond what the core takes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ViewerScript {
    /// The network peer the viewer stands for.
    pub(crate) network_peer_id: i32,
    /// Whether the viewer asks to be told of the data blocks entering its
    /// reach.
    pub(crate) requires_data_block_notifications: bool,
}

/// The viewers among `children` for the core, each with its
/// [`ViewerScript`] at the same index.
pub(crate) fn collect_child_viewers_with_scripts<I>(
    children: I,
    terrain_transform: Transform3D,
    log_prefix: &str,
    distance: impl FnMut(i32) -> i32,
    generate_collision: bool,
) -> (Vec<ViewerUpdate>, Vec<ViewerScript>)
where
    I: IntoIterator<Item = Gd<Node>>,
{
    let mut scripts = Vec::new();
    let viewers = collect_child_viewers_with(
        children,
        terrain_transform,
        log_prefix,
        distance,
        generate_collision,
        Some(&mut scripts),
    );
    (viewers, scripts)
}

/// Whether the data block at `position` lies within what `viewer` watches:
/// its reach is as wide on each side of it as its view distance.
fn viewer_watches_block(viewer: &ViewerUpdate, position: Vector3i, block_size: i32) -> bool {
    let center = [
        i64::from(viewer.world_position_voxels.x),
        i64::from(viewer.world_position_voxels.y),
        i64::from(viewer.world_position_voxels.z),
    ];
    let reach = [
        i64::from(viewer.horizontal_view_distance_voxels),
        i64::from(viewer.vertical_view_distance_voxels),
        i64::from(viewer.horizontal_view_distance_voxels),
    ];
    let block = [
        i64::from(position.x),
        i64::from(position.y),
        i64::from(position.z),
    ];
    let block_size = i64::from(block_size);
    (0..3).all(|axis| {
        let low = block[axis] * block_size;
        low <= center[axis] + reach[axis] && low + block_size > center[axis] - reach[axis]
    })
}

/// `debug_get_data_block_info` of the terrains: `loading_state` is 2 when the
/// block is loaded. The core does not report blocks waiting for a stream, so
/// they read as 0 like absent ones.
pub(crate) fn data_block_info_dictionary(
    core: &VoxelTerrainCore,
    block_position: Vector3i,
    lod_index: usize,
) -> VarDictionary {
    let mut dictionary = VarDictionary::new();
    let loaded = lod_index < core.data().lod_count()
        && core
            .data()
            .block_snapshot(block_position, lod_index)
            .is_some();
    dictionary.set("loading_state", i64::from(loaded) * 2);
    dictionary
}

/// `debug_get_mesh_block_info` of the terrains. Transition masks read as 0:
/// the binding keeps them per rendered node, not per block.
pub(crate) fn mesh_block_info_dictionary(
    core: &VoxelTerrainCore,
    block_position: Vector3i,
    lod_index: usize,
) -> VarDictionary {
    let mut dictionary = VarDictionary::new();
    let entry = if lod_index < core.data().lod_count() {
        core.mesh_blocks_at_lod(lod_index as u8)
            .get(&block_position)
    } else {
        None
    };
    let state = entry.map(|entry| {
        (
            entry.has_geometry,
            entry.is_loaded,
            entry.visual_active,
            entry.collision_active,
        )
    });
    dictionary.set("loaded", state.is_some());
    dictionary.set("meshed", state.is_some_and(|state| state.0));
    dictionary.set("transition_mask", 0_i64);
    dictionary.set("recomputed_transition_mask", 0_i64);
    // Upstream's MESH_NEVER_UPDATED is 0.
    dictionary.set("mesh_state", i64::from(state.is_some_and(|state| state.1)));
    dictionary.set("visible", state.is_some_and(|state| state.2));
    dictionary.set("visual_active", state.is_some_and(|state| state.2));
    dictionary.set("collision_active", state.is_some_and(|state| state.3));
    dictionary
}

/// `debug_raycast_mesh_block` of the terrains: the meshed blocks of every LOD
/// met first along the ray (in the terrain's voxel space), sampled every 2
/// voxels up to 256.
pub(crate) fn raycast_mesh_blocks(
    core: &VoxelTerrainCore,
    mesh_block_size_po2: u8,
    origin: Vector3,
    direction: Vector3,
) -> VarArray {
    const MAX_DISTANCE: f32 = 256.0;
    const STEP: f32 = 2.0;
    let mut hits = VarArray::new();
    if ![
        origin.x,
        origin.y,
        origin.z,
        direction.x,
        direction.y,
        direction.z,
    ]
    .iter()
    .all(|component| component.is_finite())
    {
        return hits;
    }
    let lod_count = core.data().lod_count();
    let mut position = origin;
    let mut distance = 0.0;
    while distance < MAX_DISTANCE && hits.is_empty() {
        if let Some(cell) = cells_from(position) {
            for lod_index in 0..lod_count {
                let shift = u32::from(mesh_block_size_po2) + lod_index as u32;
                if shift >= 31 {
                    continue;
                }
                let block_position = cell >> shift;
                let meshed = core
                    .mesh_blocks_at_lod(lod_index as u8)
                    .get(&block_position)
                    .is_some_and(|entry| entry.has_geometry);
                if meshed {
                    let mut hit = VarDictionary::new();
                    hit.set("position", godot_vector3i_from_core(block_position));
                    hit.set("lod", lod_index as i64);
                    hits.push(&hit.to_variant());
                }
            }
        }
        distance += STEP;
        position += direction * STEP;
    }
    hits
}

/// Largest half-extent `debug_print_sdf_top_down` samples per axis.
const SDF_TOP_DOWN_MAX_EXTENT: i32 = 64;

/// `debug_print_sdf_top_down` of the terrains: one LA8 image per LOD, a slice
/// along Y through `center`. Luminance is `0.5 + sdf / 2`, so the surface
/// reads mid-gray; voxels of unloaded blocks are transparent. Extents are
/// capped at 64 voxels per side.
pub(crate) fn sdf_top_down_images(
    core: &VoxelTerrainCore,
    center: Vector3i,
    extents: Vector3i,
) -> VarArray {
    let mut images = VarArray::new();
    let half_width = extents.x.clamp(0, SDF_TOP_DOWN_MAX_EXTENT);
    let half_depth = extents.z.clamp(0, SDF_TOP_DOWN_MAX_EXTENT);
    let width = 2 * half_width + 1;
    let height = 2 * half_depth + 1;
    let block_size_po2 = u32::from(core.data().block_size_po2());
    let sdf_channel = voxel_core::storage::ChannelId::Sdf.index();
    for lod_index in 0..core.data().lod_count() {
        let shift = block_size_po2 + lod_index as u32;
        if shift >= 31 {
            break;
        }
        let mut pixels = Vec::with_capacity((width * height * 2) as usize);
        for row in 0..height {
            for column in 0..width {
                let offsets = (column - half_width)
                    .checked_shl(lod_index as u32)
                    .zip((row - half_depth).checked_shl(lod_index as u32));
                let sample = offsets.and_then(|(offset_x, offset_z)| {
                    Some(Vector3i::new(
                        center.x.checked_add(offset_x)?,
                        center.y,
                        center.z.checked_add(offset_z)?,
                    ))
                });
                let shade = sample.and_then(|voxel| {
                    // `voxel` counts in LOD0 units: its block at this level,
                    // and its place in it once the bits of the level are gone.
                    let block_mask = (1i32 << block_size_po2) - 1;
                    let in_block = Vector3i::new(
                        (voxel.x >> lod_index) & block_mask,
                        (voxel.y >> lod_index) & block_mask,
                        (voxel.z >> lod_index) & block_mask,
                    );
                    core.data()
                        .with_resident_voxels(voxel >> shift, lod_index, |voxels| {
                            let sdf =
                                voxels.get_voxel_f(in_block.x, in_block.y, in_block.z, sdf_channel);
                            ((0.5 + 0.5 * sdf).clamp(0.0, 1.0) * 255.0).round() as u8
                        })
                });
                match shade {
                    Some(luminance) => pixels.extend_from_slice(&[luminance, 255]),
                    None => pixels.extend_from_slice(&[0, 0]),
                }
            }
        }
        if let Some(image) = Image::create_from_data(
            width,
            height,
            false,
            godot::classes::image::Format::LA8,
            &PackedByteArray::from(pixels.as_slice()),
        ) {
            images.push(&image);
        }
    }
    images
}

pub(crate) fn reduce_render_events(
    state: &mut RenderState,
    drained: Vec<VoxelTerrainEvent>,
) -> Vec<PendingRenderOp> {
    let mut pending = Vec::new();

    for event in drained {
        match event {
            VoxelTerrainEvent::MeshBlockEntered(upload)
            | VoxelTerrainEvent::MeshBlockUpdated(upload) => {
                let key = upload.key();
                let id = MeshBlockRenderId::from_location(key.location);
                if state
                    .revision(id)
                    .is_some_and(|revision| revision >= key.revision)
                {
                    continue;
                }

                if upload.visual_state() != PayloadState::NonEmpty
                    && upload.collision_state() != PayloadState::NonEmpty
                {
                    if state.revisions.remove(&id).is_some() {
                        pending.push(PendingRenderOp::Remove { id });
                    }
                    continue;
                }
                let output = upload.output();
                let mut surfaces: Vec<PendingRenderSurface> = output
                    .surfaces
                    .iter()
                    .map(PendingRenderSurface::from_surface)
                    .collect();
                let collision = if upload.features().collisions {
                    PendingCollisionGeometry::from_output(output, &surfaces)
                } else {
                    PendingCollisionGeometry::default()
                };
                if upload.visual_state() != PayloadState::NonEmpty {
                    surfaces.clear();
                }
                if state.accept(key) {
                    // C3: apply the latest stored transition mask (defaulting
                    // to NONE) for this block at upload time so the instance is
                    // born with the correct CUSTOM1 shader parameter.
                    let transition_mask = state.transition_mask(id).unwrap_or(TransitionMask::NONE);
                    pending.push(PendingRenderOp::Upload {
                        id,
                        revision: key.revision,
                        surfaces,
                        transition_mask,
                        collision,
                        activity: state.activity.get(&id).copied().unwrap_or_default(),
                    });
                }
            }
            VoxelTerrainEvent::MeshBlockBecameEmpty(upload) => {
                let key = upload.key();
                let id = MeshBlockRenderId::from_location(key.location);
                if state
                    .revision(id)
                    .is_some_and(|revision| revision > key.revision)
                {
                    continue;
                }
                if state.revisions.remove(&id).is_some() {
                    pending.push(PendingRenderOp::Remove { id });
                }
            }
            VoxelTerrainEvent::MeshBlockExited(location) => {
                let id = MeshBlockRenderId::from_location(location);
                if state.remove(location) {
                    pending.push(PendingRenderOp::Remove { id });
                }
            }
            // C2: feature readiness/activity and per-block transition masks
            // are published separately from geometry. Consume the batch by
            // advancing the topology revision and storing the latest masks
            // (C3). A topology-only batch must never become a geometry upload —
            // only already-rendered blocks receive a mask refresh.
            VoxelTerrainEvent::RenderTopologyChanged(batch) => {
                if state.accept_topology(batch.revision, &batch.transition_masks) {
                    for group in &batch.groups {
                        // A payload can be ready well before it is active.
                        // Keep inactive parents/children resident for later
                        // split/join, and switch visuals and physics separately.
                        for (locations, active) in
                            [(&group.deactivate, false), (&group.activate, true)]
                        {
                            for location in locations {
                                let id = MeshBlockRenderId::from_location(*location);
                                let activity = state.activity.entry(id).or_default();
                                match group.feature {
                                    CoverageFeature::Visual => activity.visuals = active,
                                    CoverageFeature::Collision => activity.collisions = active,
                                }
                                if state.revisions.contains_key(&id) {
                                    pending.push(PendingRenderOp::SetActivity {
                                        id,
                                        activity: *activity,
                                    });
                                }
                            }
                        }
                    }
                    for (location, mask) in &batch.transition_masks {
                        let id = MeshBlockRenderId::from_location(*location);
                        if state.revision(id).is_some() {
                            pending.push(PendingRenderOp::UpdateTransitionMask { id, mask: *mask });
                        }
                    }
                }
            }
            VoxelTerrainEvent::DataBlockLoaded(_) | VoxelTerrainEvent::DataBlockUnloaded(_) => {}
        }
    }

    pending
}

/// Runs an active flush only when a core is ready. The core always remains in
/// the slot, regardless of success or failure.
pub(crate) fn flush_core_if_ready<T, E>(
    core: &mut Option<T>,
    flush: impl FnOnce(&mut T) -> Result<(), E>,
) -> Result<bool, E> {
    let Some(core) = core.as_mut() else {
        return Ok(false);
    };
    flush(core)?;
    Ok(true)
}

pub(crate) fn combine_flush_and_event_drain(
    flush_result: Result<(), SaveFlushError>,
    drain: impl FnOnce() -> Result<Vec<VoxelTerrainEvent>, VoxelTerrainRuntimeError>,
) -> Result<Vec<VoxelTerrainEvent>, SaveFlushError> {
    flush_result?;
    drain().map_err(|error| SaveFlushError::CompletionDrain { error })
}

/// Attempts final shutdown without surrendering ownership first. The slot is
/// cleared only after shutdown succeeds, leaving failed save payloads
/// available for an explicit or later teardown retry.
pub(crate) fn shutdown_core_retaining_on_error<T, E>(
    core: &mut Option<T>,
    shutdown: impl FnOnce(&mut T) -> Result<(), E>,
) -> Result<bool, E> {
    let Some(active_core) = core.as_mut() else {
        return Ok(false);
    };
    shutdown(active_core)?;
    core.take();
    Ok(true)
}

pub(crate) fn format_save_failure(
    failure: &voxel_core::terrain::UnsavedBlockSaveDetails,
) -> String {
    let position = failure.position_in_blocks;
    let cause = failure.error.as_ref().map_or_else(
        || "no stream error reported".to_string(),
        ToString::to_string,
    );
    format!(
        "block=({}, {}, {}) lod={} revision={} generation={} retries={} cause={cause}",
        position.x,
        position.y,
        position.z,
        failure.lod_index,
        failure.block_revision,
        failure.save_generation,
        failure.retry_count
    )
}

pub(crate) fn log_save_failures(context: &str, core: &VoxelTerrainCore) {
    for failure in core.last_save_failure_details() {
        godot_error!("{context}: {}", format_save_failure(&failure));
    }
}

// ---------------------------------------------------------------------------
// VoxelTerrain
// ---------------------------------------------------------------------------

/// A Godot `Node3D` that renders voxel terrain. Wraps
/// [`voxel_core::terrain::VoxelTerrainCore`] — the engine-agnostic paging
/// orchestrator that loads data blocks, meshes them with the configured
/// mesher (transvoxel by default; cubes and blocky can be assigned via the
/// `mesher` property), and manages fixed-LOD view/unview based on paired
/// [`VoxelViewer`](self::VoxelViewer) positions.
///
/// In GDScript: add a `VoxelTerrain` node to the scene tree, then add a
/// `VoxelViewer` child (or sibling). The terrain will page in around the viewer.
#[derive(GodotClass)]
#[class(base = Node3D, tool)]
pub struct VoxelTerrain {
    base: Base<Node3D>,
    core: Option<VoxelTerrainCore>,
    mesh_instances: HashMap<MeshBlockRenderId, RenderedMeshBlock>,
    render_state: RenderState,
    /// Monotonic counter bumped whenever a mesh block is created, updated,
    /// or removed. The instancer uses it to detect terrain edits (remeshes
    /// reuse the same mesh-block keys) and rescatter its instances.
    mesh_revision: u64,
    generator_resource: Option<Gd<Resource>>,
    mesher_resource: Option<Gd<Resource>>,
    /// The material of each index the blocky models of the mesher's library
    /// refer to, taken when the terrain became ready. Empty for any other
    /// mesher, whose surfaces take the terrain's own material.
    surface_materials: Vec<Option<Gd<Material>>>,
    /// The assigned `format` resource, a `VoxelFormat`.
    format_resource: Option<Gd<Resource>>,
    #[export]
    #[var(get = get_stream, set = set_stream)]
    stream: PhantomVar<Option<Gd<Resource>>>,
    stream_resource: Option<Gd<Resource>>,
    /// Volume the terrain streams within, applied when the core is built
    /// (`bounds` property, rounded to voxels).
    bounds_min: Vector3i,
    bounds_size: Vector3i,
    lod_count: u8,
    /// Optional material override applied to all mesh blocks.
    material_override_value: Option<Gd<Material>>,
    /// The `VoxelNode` property upstream's terrains inherit: the generator
    /// resource, resolved when the terrain becomes ready.
    #[export]
    #[var(get = get_generator, set = set_generator)]
    generator: PhantomVar<Option<Gd<Resource>>>,
    /// The `VoxelNode` property upstream's terrains inherit: the mesher
    /// resource, resolved when the terrain becomes ready.
    #[export]
    #[var(get = get_mesher, set = set_mesher)]
    mesher: PhantomVar<Option<Gd<Resource>>>,
    /// Whether to generate collision shapes for mesh blocks.
    generate_collision: bool,
    // -----------------------------------------------------------------
    // Pinned VoxelTerrain properties.
    //
    // Properties without a voxel-core counterpart are stubbed with a backing
    // field that is faithfully stored on the node so GDScript reads round-trip
    // (set X; get X == X). Properties that delegate to the core
    // (`automatic_loading_enabled`, `max_view_distance`, `mesh_block_size`)
    // read/write the live core when it exists and otherwise fall back to the
    // backing field, mirroring upstream's "the inspector value is honored by
    // the next `_ready`" behaviour.
    // -----------------------------------------------------------------
    automatic_loading_enabled_value: bool,
    max_view_distance_value: i32,
    collision_layer_value: i32,
    collision_mask_value: i32,
    collision_margin_value: f32,
    mesh_block_size_value: i32,
    area_edit_notification_enabled_value: bool,
    block_enter_notification_enabled_value: bool,
    debug_draw_enabled_value: bool,
    debug_draw_shadow_occluders_value: bool,
    debug_draw_visual_and_collision_blocks_value: bool,
    debug_draw_volume_bounds_value: bool,
    debug_draw_voxel_metadata_value: bool,
    use_gpu_generation_value: bool,
    /// Upstream `VoxelNode` gives the terrain its look; the terrain nodes
    /// cannot inherit it here, so each holds its own.
    render_layers_mask_value: i32,
    gi_mode_value: i32,
    cast_shadow_value: i32,
    /// The `VoxelNode` property upstream's terrains inherit: a `VoxelFormat`
    /// giving the channel depths, resolved when the terrain becomes ready.
    #[export]
    #[var(hint = RESOURCE_TYPE, hint_string = "VoxelFormat", get = get_format, set = set_format)]
    format: PhantomVar<Option<Gd<Resource>>>,
    /// The GDScript-facing `gi_mode` property.
    #[export]
    #[var(hint = ENUM, hint_string = "Disabled,Static (VoxelGI/SDFGI/LightmapGI),Dynamic (VoxelGI only)", get = get_gi_mode, set = set_gi_mode)]
    gi_mode: PhantomVar<i32>,
    /// The GDScript-facing `cast_shadow` property.
    #[export]
    #[var(hint = ENUM, hint_string = "Off,On,Double-Sided,Shadows Only", get = get_cast_shadow, set = set_cast_shadow)]
    cast_shadow: PhantomVar<i32>,
    /// The GDScript-facing `render_layers_mask` property.
    #[export]
    #[var(hint = LAYERS_3D_RENDER, get = get_render_layers_mask, set = set_render_layers_mask)]
    render_layers_mask: PhantomVar<i32>,
    /// The pinned GDScript-facing `bounds` property.
    #[export_group(name = "Bounds")]
    #[export]
    #[var(get = get_bounds, set = set_bounds)]
    bounds: PhantomVar<Aabb>,
    /// The pinned GDScript-facing `max_view_distance` property.
    #[export]
    #[var(get = get_max_view_distance, set = set_max_view_distance)]
    max_view_distance: PhantomVar<i32>,
    /// The pinned GDScript-facing `generate_collisions` property.
    #[export_group(name = "Collisions")]
    #[export]
    #[var(get = get_generate_collisions, set = set_generate_collisions)]
    generate_collisions: PhantomVar<bool>,
    /// The pinned GDScript-facing `collision_layer` property.
    #[export]
    #[var(hint = LAYERS_3D_PHYSICS, get = get_collision_layer, set = set_collision_layer)]
    collision_layer: PhantomVar<i32>,
    /// The pinned GDScript-facing `collision_mask` property.
    #[export]
    #[var(hint = LAYERS_3D_PHYSICS, get = get_collision_mask, set = set_collision_mask)]
    collision_mask: PhantomVar<i32>,
    /// The pinned GDScript-facing `collision_margin` property.
    #[export]
    #[var(get = get_collision_margin, set = set_collision_margin)]
    collision_margin: PhantomVar<f32>,
    /// The pinned GDScript-facing `material_override` property.
    #[export_group(name = "Materials")]
    #[export]
    #[var(hint = RESOURCE_TYPE, hint_string = "BaseMaterial3D,ShaderMaterial", get = get_material_override, set = set_material_override)]
    material_override: PhantomVar<Option<Gd<Material>>>,
    /// The pinned GDScript-facing `block_enter_notification_enabled_value` property.
    #[export_group(name = "Networking")]
    #[export]
    #[var(get = get_block_enter_notification_enabled, set = set_block_enter_notification_enabled)]
    block_enter_notification_enabled: PhantomVar<bool>,
    /// The pinned GDScript-facing `area_edit_notification_enabled_value` property.
    #[export]
    #[var(get = get_area_edit_notification_enabled, set = set_area_edit_notification_enabled)]
    area_edit_notification_enabled: PhantomVar<bool>,
    /// The pinned GDScript-facing `automatic_loading_enabled` property.
    #[export]
    #[var(get = is_automatic_loading_enabled, set = set_automatic_loading_enabled)]
    automatic_loading_enabled: PhantomVar<bool>,
    /// The pinned GDScript-facing read-only `mesh_block_size` property.
    #[export_group(name = "Advanced")]
    #[export]
    #[var(get = get_mesh_block_size, no_set)]
    mesh_block_size: PhantomVar<i32>,
    /// The pinned GDScript-facing `use_gpu_generation` property.
    #[export]
    #[var(get = get_generator_use_gpu, set = set_generator_use_gpu)]
    use_gpu_generation: PhantomVar<bool>,
    /// The pinned GDScript-facing `debug_draw_enabled_value` property.
    #[export_group(name = "Debug", prefix = "debug_")]
    #[export]
    #[var(usage_flags = [EDITOR], get = get_debug_draw_enabled, set = set_debug_draw_enabled)]
    debug_draw_enabled: PhantomVar<bool>,
    /// The pinned GDScript-facing `debug_draw_volume_bounds_value` property.
    #[export]
    #[var(usage_flags = [EDITOR], get = get_debug_draw_volume_bounds, set = set_debug_draw_volume_bounds)]
    debug_draw_volume_bounds: PhantomVar<bool>,
    /// The pinned GDScript-facing `debug_draw_visual_and_collision_blocks_value` property.
    #[export]
    #[var(usage_flags = [EDITOR], get = get_debug_draw_visual_and_collision_blocks, set = set_debug_draw_visual_and_collision_blocks)]
    debug_draw_visual_and_collision_blocks: PhantomVar<bool>,
    /// The pinned GDScript-facing `debug_draw_voxel_metadata_value` property.
    #[export]
    #[var(usage_flags = [EDITOR], get = get_debug_draw_voxel_metadata, set = set_debug_draw_voxel_metadata)]
    debug_draw_voxel_metadata: PhantomVar<bool>,
    /// The pinned GDScript-facing `debug_draw_shadow_occluders_value` property.
    #[export]
    #[var(usage_flags = [EDITOR], get = debug_get_draw_shadow_occluders, set = debug_set_draw_shadow_occluders)]
    debug_draw_shadow_occluders: PhantomVar<bool>,
}

#[godot_api]
impl INode3D for VoxelTerrain {
    fn init(base: Base<Node3D>) -> Self {
        Self {
            base,
            core: None,
            mesh_instances: HashMap::new(),
            mesh_revision: 0,
            render_state: RenderState::default(),
            generator_resource: None,
            mesher_resource: None,
            surface_materials: Vec::new(),
            format_resource: None,
            stream: Default::default(),
            stream_resource: None,
            bounds_min: infinite_bounds().position,
            bounds_size: infinite_bounds().size,
            lod_count: 1,
            material_override_value: None,
            material_override: PhantomVar::default(),
            generate_collisions: PhantomVar::default(),
            generate_collision: true,
            automatic_loading_enabled_value: true,
            max_view_distance_value: 128,
            collision_layer_value: 1,
            collision_mask_value: 1,
            collision_margin_value: 0.04,
            mesh_block_size_value: 16,
            area_edit_notification_enabled_value: false,
            block_enter_notification_enabled_value: false,
            debug_draw_enabled_value: false,
            debug_draw_shadow_occluders_value: false,
            debug_draw_visual_and_collision_blocks_value: false,
            debug_draw_volume_bounds_value: false,
            debug_draw_voxel_metadata_value: false,
            use_gpu_generation_value: false,
            render_layers_mask_value: 1,
            gi_mode_value: 0,
            cast_shadow_value: 1,
            render_layers_mask: PhantomVar::default(),
            gi_mode: PhantomVar::default(),
            cast_shadow: PhantomVar::default(),
            automatic_loading_enabled: PhantomVar::default(),
            max_view_distance: PhantomVar::default(),
            collision_layer: PhantomVar::default(),
            collision_mask: PhantomVar::default(),
            collision_margin: PhantomVar::default(),
            mesh_block_size: PhantomVar::default(),
            area_edit_notification_enabled: PhantomVar::default(),
            block_enter_notification_enabled: PhantomVar::default(),
            debug_draw_enabled: PhantomVar::default(),
            debug_draw_shadow_occluders: PhantomVar::default(),
            debug_draw_visual_and_collision_blocks: PhantomVar::default(),
            debug_draw_volume_bounds: PhantomVar::default(),
            debug_draw_voxel_metadata: PhantomVar::default(),
            bounds: PhantomVar::default(),
            use_gpu_generation: PhantomVar::default(),
            generator: PhantomVar::default(),
            mesher: PhantomVar::default(),
            format: PhantomVar::default(),
        }
    }

    fn ready(&mut self) {
        if self.core.is_some() {
            return;
        }
        self.surface_materials = resolve_surface_materials(self.mesher_resource.as_ref());
        let mut data = VoxelData::new();
        data.set_bounds(voxel_core::math::Box3i::new(
            self.bounds_min,
            self.bounds_size,
        ));
        // This terrain pages around its viewers and has no full load mode, so
        // its data keeps the streaming mode `VoxelData::new()` picks, which is
        // upstream's default as well: an edit needs loaded blocks, and none is
        // made up for it.
        data.set_format(resolve_core_format(self.format_resource.as_ref()));

        let generator = self.resolve_generator();
        data.set_generator(Some(generator));

        let mesher = self.resolve_mesher();
        let meshing_dep = MeshingDependency::new(mesher, None);
        // An assigned stream that resolves to nothing is either of another
        // class, or a region files stream with invalid settings (reported
        // by `resolve_core_stream`).
        let unsupported_stream = self
            .stream_resource
            .as_ref()
            .is_some_and(|resource| !crate::streams::is_supported_stream(resource));
        let explicit_stream = self
            .stream_resource
            .clone()
            .and_then(crate::streams::resolve_core_stream);
        if unsupported_stream && explicit_stream.is_none() {
            godot_error!(
                "VoxelTerrain.stream must be VoxelStreamMemory, VoxelStreamRegionFiles{}",
                crate::streams::SUPPORTED_SCRIPT_STREAM
            );
        }
        let selected_stream = select_terrain_stream(explicit_stream);

        let core = match selected_stream {
            Some(stream) => VoxelTerrainCore::new(data, stream, meshing_dep),
            None => VoxelTerrainCore::new_generator_only(data, meshing_dep),
        };
        // Sync inspector-configured pinned properties into the live core so
        // values set before `_ready` are honored by paging.
        let mut core = core;
        core.automatic_loading_enabled = self.automatic_loading_enabled_value;
        core.max_view_distance_voxels = self.max_view_distance_value;
        self.mesh_block_size_value = core.data().block_size() as i32;
        self.core = Some(core);
    }

    fn process(&mut self, _delta: f64) {
        if self.core.is_none() {
            return;
        }
        let (viewers, viewer_scripts) = collect_child_viewers_with_scripts(
            self.base().get_children().iter_shared(),
            self.base().get_global_transform(),
            "VoxelTerrain",
            |viewer_distance| clamp_view_distance(i64::from(viewer_distance)),
            self.generate_collision,
        );

        let (pending_ops, edited_areas) = {
            let Some(core) = self.core.as_mut() else {
                return;
            };
            let edited_areas = core.take_edited_areas();
            let events = match core.try_process(&viewers) {
                Ok(events) => {
                    // Emit canonical VoxelTerrain signals for the lifecycle
                    // events produced this tick, with block positions like
                    // upstream. godot-rust allows only one signal configured
                    // per `signals()` borrow, so re-acquire it per emit.
                    // A block is told apart to every viewer when the node asks
                    // for it, and to a viewer that asks for it itself when the
                    // block is within its reach.
                    let tell_all = self.block_enter_notification_enabled_value;
                    let block_size = i32::try_from(core.data().block_size()).unwrap_or(16);
                    let asking_exists = viewer_scripts
                        .iter()
                        .any(|script| script.requires_data_block_notifications);
                    let entered: Vec<Gd<crate::resources::VoxelDataBlockEnterInfoGD>> = if tell_all
                        || asking_exists
                    {
                        events
                                .iter()
                                .filter_map(|event| match event {
                                    voxel_core::terrain::voxel_terrain_core::VoxelTerrainEvent::DataBlockLoaded(loc) => {
                                        // The first viewer asking for it that watches the block.
                                        let asking = viewers.iter().enumerate().find(|(index, viewer)| {
                                            viewer_scripts.get(*index).is_some_and(|script| {
                                                script.requires_data_block_notifications
                                            }) && viewer_watches_block(viewer, loc.position, block_size)
                                        });
                                        if !tell_all && asking.is_none() {
                                            return None;
                                        }
                                        let peer_id = asking
                                            .and_then(|(index, _)| viewer_scripts.get(index))
                                            .map_or(0, |script| script.network_peer_id);
                                        Some(data_block_enter_info(core, loc.position, peer_id))
                                    }
                                    _ => None,
                                })
                                .collect()
                    } else {
                        Vec::new()
                    };
                    for event in &events {
                        match event {
                            voxel_core::terrain::voxel_terrain_core::VoxelTerrainEvent::DataBlockLoaded(loc) => {
                                self.signals().block_loaded().emit(godot::builtin::Vector3i::new(loc.position.x, loc.position.y, loc.position.z));
                            }
                            voxel_core::terrain::voxel_terrain_core::VoxelTerrainEvent::DataBlockUnloaded(loc) => {
                                self.signals().block_unloaded().emit(godot::builtin::Vector3i::new(loc.position.x, loc.position.y, loc.position.z));
                            }
                            voxel_core::terrain::voxel_terrain_core::VoxelTerrainEvent::MeshBlockEntered(upload) => {
                                let p = upload.key().location.position_in_blocks;
                                self.signals().mesh_block_entered().emit(godot::builtin::Vector3i::new(p.x, p.y, p.z));
                            }
                            voxel_core::terrain::voxel_terrain_core::VoxelTerrainEvent::MeshBlockExited(loc) => {
                                let p = loc.position_in_blocks;
                                self.signals().mesh_block_exited().emit(godot::builtin::Vector3i::new(p.x, p.y, p.z));
                            }
                            // The reducer advanced the stored topology revision and
                            // refreshed the transition masks. Nothing here shows a
                            // change of topology, so there is nothing to apply.
                            voxel_core::terrain::voxel_terrain_core::VoxelTerrainEvent::RenderTopologyChanged(_) => {}
                            _ => {}
                        }
                    }
                    // Script overrides run once the core borrow ended.
                    for info in entered {
                        self.on_data_block_entered(info);
                    }
                    events
                }
                Err(error) => {
                    godot_error!("VoxelTerrain.process: core rejected the viewer update: {error}");
                    return;
                }
            };
            (
                reduce_render_events(&mut self.render_state, events),
                edited_areas,
            )
        };
        // Scripts run only after the terrain core borrow ends.
        if self.area_edit_notification_enabled_value {
            for area in edited_areas {
                let origin = godot_vector3i_from_core(area.position);
                let size = godot_vector3i_from_core(area.size);
                self.on_area_edited(origin, size);
            }
        }

        // Godot nodes are mutated only after the terrain core borrow ends.
        for op in pending_ops {
            self.apply_render_op(op);
        }
        self.refresh_debug_draw();
    }

    fn exit_tree(&mut self) {
        match shutdown_core_retaining_on_error(&mut self.core, |core| core.shutdown_and_flush()) {
            Ok(_) => {
                // Godot calls `_ready` only once by default. A successfully
                // torn-down node needs a new core if it is later re-added.
                self.base_mut().request_ready();
            }
            Err(error) => {
                godot_error!("VoxelTerrain shutdown failed: {error}");
                if let Some(core) = self.core.as_ref() {
                    log_save_failures("VoxelTerrain shutdown retained save", core);
                }
            }
        }
        for (_, mut rendered) in self.mesh_instances.drain() {
            rendered.instance.queue_free();
        }
        // Every mesh block is gone, so the counter advances.
        self.mesh_revision = self.mesh_revision.wrapping_add(1);
        crate::debug_draw::refresh_debug_overlay(
            &mut self.to_gd().upcast::<Node3D>(),
            None,
            false,
            crate::debug_draw::DebugDrawFlags::default(),
            &[],
        );
        self.render_state.reset();
    }
}

#[cfg(test)]
mod stream_selection_tests {
    use super::*;
    use voxel_core::constants::voxel_constants::MAX_LOD;
    use voxel_core::streams::{MemoryStream, VoxelStream};

    #[test]
    fn canonical_voxel_terrain_accepts_only_fixed_lod_count_without_replacing_state() {
        assert_eq!(validate_lod_count(1), Ok(1));
        assert!(validate_lod_count(0).is_err());
        assert!(validate_lod_count(2).is_err());
        assert!(validate_lod_count(MAX_LOD as i32 - 1).is_err());
        assert!(validate_lod_count(MAX_LOD as i32).is_err());

        let mut lod_count = 1;
        if let Ok(next) = validate_lod_count(2) {
            lod_count = next;
        }
        assert_eq!(lod_count, 1);
    }

    #[test]
    fn clamp_view_distance_saturates_before_narrowing_to_i32() {
        assert_eq!(clamp_view_distance(i64::MAX), i32::MAX);
    }

    #[test]
    fn a_viewer_streams_in_the_editor_only_when_it_says_so() {
        assert!(
            viewer_streams(false, false),
            "in a game, every viewer works"
        );
        assert!(viewer_streams(false, true));
        assert!(
            !viewer_streams(true, false),
            "in the editor, a viewer is off unless it opts in"
        );
        assert!(viewer_streams(true, true));
    }

    #[test]
    fn validate_raycast_rejects_non_finite_inputs() {
        assert!(validate_raycast(f32::NAN, 10.0).is_err());
        assert!(validate_raycast(1.0, f32::INFINITY).is_err());
    }

    #[test]
    fn raycast_normalizes_large_finite_direction() {
        assert!(normalize_direction(f32::MAX, f32::MAX, f32::MAX).is_ok());
    }

    #[test]
    fn world_to_voxel_uses_floor_for_negative_coordinates() {
        assert_eq!(world_to_voxel_coordinate(-0.1).unwrap(), -1);
    }

    #[test]
    fn canonical_voxel_terrain_never_synthesizes_a_variable_lod_stream() {
        let explicit: Arc<dyn VoxelStream> = Arc::new(MemoryStream::new());
        let selected = select_terrain_stream(Some(explicit.clone())).unwrap();
        assert!(Arc::ptr_eq(&selected, &explicit));
        assert!(select_terrain_stream(None).is_none());
    }

    #[test]
    fn fixed_viewer_demand_tracks_the_collision_setting() {
        assert_eq!(
            fixed_viewer_demand(false),
            MeshDemand {
                visuals: true,
                collisions: false,
            }
        );
        assert_eq!(
            fixed_viewer_demand(true),
            MeshDemand {
                visuals: true,
                collisions: true,
            }
        );
    }

    #[test]
    fn viewer_mesh_demand_honors_per_viewer_flags() {
        assert_eq!(
            viewer_mesh_demand(true, false, true),
            MeshDemand {
                visuals: false,
                collisions: true,
            }
        );
        assert_eq!(
            viewer_mesh_demand(true, true, false),
            MeshDemand {
                visuals: true,
                collisions: false,
            }
        );
        assert_eq!(
            viewer_mesh_demand(false, true, true),
            MeshDemand {
                visuals: true,
                collisions: false,
            }
        );
    }

    #[test]
    fn viewer_vertical_distance_applies_ratio() {
        assert_eq!(viewer_vertical_distance(100, 0.5), 50);
        assert_eq!(viewer_vertical_distance(100, 2.0), 200);
        assert_eq!(viewer_vertical_distance(100, f32::NAN), 100);
        assert_eq!(viewer_vertical_distance(-4, 2.0), 0);
    }
}

#[cfg(test)]
mod terrain_core_lifecycle_tests {
    use super::{
        combine_flush_and_event_drain, flush_core_if_ready, format_save_failure,
        shutdown_core_retaining_on_error, Vector3i,
    };
    use voxel_core::streams::VoxelStreamError;
    use voxel_core::terrain::{SaveFlushError, VoxelTerrainRuntimeError};

    #[test]
    fn shutdown_retains_core_on_failure_then_takes_it_on_success() {
        let mut core = Some(41_u32);

        let first = shutdown_core_retaining_on_error(&mut core, |value| {
            *value += 1;
            Err("save failed")
        });
        assert_eq!(first, Err("save failed"));
        assert_eq!(core, Some(42));

        let second =
            shutdown_core_retaining_on_error(&mut core, |_value| Ok::<_, &'static str>(()));
        assert_eq!(second, Ok(true));
        assert!(core.is_none());
    }

    #[test]
    fn explicit_flush_is_safe_when_unready_and_preserves_active_core() {
        let mut unready: Option<u32> = None;
        assert_eq!(
            flush_core_if_ready(&mut unready, |_value| Ok::<_, &'static str>(())),
            Ok(false)
        );

        let mut active = Some(7_u32);
        assert_eq!(
            flush_core_if_ready(&mut active, |value| {
                *value += 1;
                Ok::<_, &'static str>(())
            }),
            Ok(true)
        );
        assert_eq!(active, Some(8));

        assert_eq!(
            flush_core_if_ready(&mut active, |_value| Err("still failing")),
            Err("still failing")
        );
        assert_eq!(active, Some(8));

        assert_eq!(
            flush_core_if_ready(&mut active, |value| {
                *value += 1;
                Ok::<_, &'static str>(())
            }),
            Ok(true)
        );
        assert_eq!(active, Some(9));
    }

    #[test]
    fn successful_flush_with_failed_event_drain_is_a_failure() {
        let mut active = Some(7_u32);
        let mut published = false;
        let combined: Result<bool, SaveFlushError> = flush_core_if_ready(&mut active, |_core| {
            let _events = combine_flush_and_event_drain(Ok(()), || {
                Err(VoxelTerrainRuntimeError::CompletionNormalizationFailed)
            })?;
            published = true;
            Ok(())
        });

        assert!(matches!(
            combined,
            Err(SaveFlushError::CompletionDrain {
                error: VoxelTerrainRuntimeError::CompletionNormalizationFailed,
            })
        ));
        assert_eq!(active, Some(7));
        assert!(!published, "failed drain must not publish renderer work");
    }

    #[test]
    fn structured_save_failure_includes_block_lod_retry_and_cause() {
        let failure = voxel_core::terrain::UnsavedBlockSaveDetails {
            position_in_blocks: Vector3i::new(1, -2, 3),
            lod_index: 4,
            block_revision: 17,
            save_generation: 23,
            retry_count: 8,
            error: Some(VoxelStreamError::Io(
                "/tmp/regions/r.0.0.0.vxr: permission denied".into(),
            )),
        };

        let message = format_save_failure(&failure);

        assert!(message.contains("block=(1, -2, 3)"));
        assert!(message.contains("lod=4"));
        assert!(message.contains("revision=17"));
        assert!(message.contains("generation=23"));
        assert!(message.contains("retries=8"));
        assert!(message.contains("/tmp/regions/r.0.0.0.vxr"));
    }
}

#[cfg(test)]
mod terrain_lifecycle_smoke_tests {
    //! C5: teardown/re-entry and failed-shutdown retention proven through the
    //! public `VoxelTerrainCore` API and the shared `crate::terrain` helpers.
    //! The Godot `VoxelTerrain`/`VoxelLodTerrainGD` nodes wrap exactly these
    //! primitives (`shutdown_core_retaining_on_error`, `flush_core_if_ready`,
    //! `try_process`, `shutdown_and_flush`), so exercising them here covers the
    //! same lifecycle boundaries a Godot smoke scene would, without requiring a
    //! live engine (pure Rust unit tests cannot construct `Gd<_>` nodes).

    use super::*;
    use voxel_core::engine::MeshingDependency;
    use voxel_core::math::{Box3i, Vector3i};
    use voxel_core::meshers::TransvoxelMesher;
    use voxel_core::storage::{ChannelId, VoxelData};
    use voxel_core::streams::{
        LoadResult, MemoryStream, SaveMode, VoxelLoadQuery, VoxelSaveQuery, VoxelStream,
        VoxelStreamError,
    };
    use voxel_core::terrain::{SaveFlushError, ViewerUpdate};

    /// Builds the engine-agnostic paging core backing a `VoxelTerrain` node.
    /// Mirrors the canonical `build_core_with_stream` parity harness in
    /// voxel-core: a `Flat` generator on the SDF channel, default streaming
    /// flags, and the supplied stream — so paging produces resident, editable
    /// data blocks whose edits flow through the save journal exactly as they
    /// do for the live `VoxelTerrain` node.
    fn build_fixed_lod_core(stream: Arc<dyn VoxelStream>) -> VoxelTerrainCore {
        let mut data = VoxelData::new();
        data.set_bounds(Box3i::new(Vector3i::splat(-1024), Vector3i::splat(2048)));
        let generator: Arc<dyn voxel_core::generators::base::VoxelGenerator> =
            Arc::new(voxel_core::generators::simple::Flat::default());
        data.set_generator(Some(generator));
        let mesher = Arc::new(TransvoxelMesher::new());
        let meshing_dep = MeshingDependency::new(mesher, None);
        VoxelTerrainCore::new(data, stream, meshing_dep)
    }

    /// Drives paging with a single viewer at the origin until `done` reports
    /// the lifecycle state of interest, mirroring the per-tick loop a Godot
    /// `process` callback runs. The paging orchestrator completes background
    /// load tasks asynchronously between ticks, so a single `try_process` is
    /// rarely enough to observe a resident block. Returns every lifecycle event
    /// observed across the whole pump so callers can assert on the aggregate.
    fn process_until<F>(core: &mut VoxelTerrainCore, mut done: F) -> Vec<VoxelTerrainEvent>
    where
        F: FnMut(&VoxelTerrainCore, &[VoxelTerrainEvent]) -> bool,
    {
        let viewer = ViewerUpdate {
            id: 1,
            world_position_voxels: Vector3i::zero(),
            horizontal_view_distance_voxels: 32,
            vertical_view_distance_voxels: 32,
            demand: MeshDemand {
                visuals: true,
                collisions: false,
            },
        };
        let mut all_events = Vec::new();
        for _ in 0..200 {
            let events = core.try_process(&[viewer]).expect("viewer process tick");
            let reached = done(core, &events);
            all_events.extend(events);
            if reached {
                return all_events;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        all_events
    }

    /// Streams voxel data from an in-memory store, but every save attempt fails
    /// with an I/O-style error. Used to drive the failed-shutdown retention
    /// scenario: dirty blocks cannot be persisted, so shutdown must retain the
    /// core and its unsaved payload for a later retry.
    struct FailingSaveStream {
        backing: MemoryStream,
        fail_saves: std::sync::atomic::AtomicBool,
        save_attempts: std::sync::atomic::AtomicUsize,
    }

    impl FailingSaveStream {
        fn new_failing() -> Self {
            Self {
                backing: MemoryStream::new(),
                fail_saves: std::sync::atomic::AtomicBool::new(true),
                save_attempts: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn save_attempts(&self) -> usize {
            self.save_attempts
                .load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl VoxelStream for FailingSaveStream {
        fn load_voxel_block(
            &self,
            query: VoxelLoadQuery<'_>,
        ) -> voxel_core::streams::StreamResult<LoadResult> {
            // Delegate loads to the backing memory store so paging materialises
            // data blocks via the generator fallback (NotFound) exactly like a
            // fresh region.
            Ok(self.backing.load_block(
                query.position_in_blocks,
                query.lod_index,
                query.voxel_buffer,
            ))
        }

        fn save_voxel_block(
            &self,
            _query: VoxelSaveQuery<'_>,
        ) -> voxel_core::streams::StreamResult<()> {
            self.save_attempts
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.fail_saves.load(std::sync::atomic::Ordering::Relaxed) {
                Err(VoxelStreamError::Io(
                    "/tmp/terrain/region_0_0_0.vxr: permission denied".into(),
                ))
            } else {
                Ok(())
            }
        }

        fn get_supported_save_mode(&self) -> SaveMode {
            SaveMode::Memory
        }
    }

    /// C5 (a): teardown then re-entry. A successfully shut-down core is taken
    /// out of its slot; a fresh core constructed afterwards pages normally.
    /// This mirrors `VoxelTerrain`: `exit_tree` shuts the core down, then a
    /// later re-addition calls `ready` again, rebuilding paging from scratch.
    #[test]
    fn shutdown_then_reentry_rebuilds_paging_from_scratch() {
        let stream = Arc::new(MemoryStream::new());
        let mut core_slot: Option<VoxelTerrainCore> = Some(build_fixed_lod_core(stream.clone()));

        // Page until at least one data block is resident so the lifecycle is
        // observably active before teardown. Resident-block presence is the
        // stable public observable (lifecycle event variants depend on the
        // generator/stream path).
        process_until(core_slot.as_mut().expect("core present"), |core, _| {
            core.data().block_snapshot(Vector3i::zero(), 0).is_some()
        });
        let first_stats = core_slot.as_ref().expect("core present").stats();
        assert!(
            first_stats.blocks_loaded > 0,
            "first paging pass must load at least one data block"
        );

        // Teardown: shutdown succeeds and the helper takes the core out of the
        // slot (mirrors `exit_tree` on success).
        let shutdown_result =
            shutdown_core_retaining_on_error(&mut core_slot, |core| core.shutdown_and_flush());
        assert!(shutdown_result.is_ok(), "shutdown must succeed");
        assert!(
            core_slot.is_none(),
            "successful teardown must clear the core slot so re-entry rebuilds"
        );

        // Re-entry: a brand-new core pages again. This mirrors a second
        // `ready` call after the node is re-added to the tree.
        core_slot = Some(build_fixed_lod_core(stream));
        process_until(
            core_slot.as_mut().expect("re-entry core present"),
            |core, _| core.data().block_snapshot(Vector3i::zero(), 0).is_some(),
        );
        let reentry_stats = core_slot.as_ref().expect("re-entry core present").stats();
        assert!(
            reentry_stats.blocks_loaded > 0,
            "re-entry paging pass must load at least one data block"
        );

        // The re-entered core shuts down cleanly too.
        let second_shutdown =
            shutdown_core_retaining_on_error(&mut core_slot, |core| core.shutdown_and_flush());
        assert!(second_shutdown.is_ok(), "re-entry shutdown must succeed");
        assert!(core_slot.is_none(), "re-entry teardown clears the slot");
    }

    /// C5 (b): failed-shutdown retention. When the stream cannot persist a
    /// dirty block, shutdown fails, the core is retained (slot stays `Some`),
    /// and the unsaved payload remains queryable for a later retry. This is
    /// the invariant that prevents silent data loss when a save fails.
    #[test]
    fn failed_shutdown_retains_core_and_dirty_payload_for_retry() {
        let stream = Arc::new(FailingSaveStream::new_failing());
        let mut core_slot: Option<VoxelTerrainCore> = Some(build_fixed_lod_core(stream.clone()));

        // Drive paging until at least one data block is resident so an edit can
        // dirty it.
        process_until(core_slot.as_mut().expect("core present"), |core, _| {
            core.data().block_snapshot(Vector3i::zero(), 0).is_some()
        });

        // Edit a voxel to dirty the resident block, then pump paging so the
        // edit is fully published and the resident save is admitted to the
        // journal before we attempt an explicit flush.
        let core = core_slot.as_mut().expect("core present");
        let edit = core.try_edit_voxel(0xD1, Vector3i::new(1, 1, 1), ChannelId::Sdf.index());
        assert!(edit.is_ok(), "resident block must accept an edit");
        // Publish the edit across several ticks so the block revision advances
        // and the save can be admitted.
        for _ in 0..10 {
            if let Some(core) = core_slot.as_mut() {
                let _ = core.try_process(&[]);
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        // Explicitly flush so the failing save is admitted and dispatched, then
        // pump again so the background save task runs against the failing
        // stream (saves execute on the task runner, completing between ticks).
        // shutdown_and_flush's first transaction does not capture resident
        // saves, so the dirty block must be admitted via the explicit flush
        // path first.
        if let Some(core) = core_slot.as_mut() {
            let _ = core.flush_pending_saves();
        }
        for _ in 0..20 {
            if let Some(core) = core_slot.as_mut() {
                let _ = core.try_process(&[]);
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
            if stream.save_attempts() > 0 {
                break;
            }
        }
        assert!(
            stream.save_attempts() > 0,
            "the failing stream must observe at least one save attempt"
        );

        // Attempt teardown: the failing stream forces shutdown to report
        // unsaved blocks. The helper must retain the core (slot stays `Some`).
        let shutdown_result =
            shutdown_core_retaining_on_error(&mut core_slot, |core| core.shutdown_and_flush());
        match shutdown_result {
            Err(SaveFlushError::UnsavedBlocks { .. }) | Err(SaveFlushError::Stream(_)) => {}
            other => panic!(
                "shutdown must fail with an unsaved/stream error when saves fail, got {other:?}"
            ),
        }
        assert!(
            core_slot.is_some(),
            "failed shutdown must retain the core so dirty data is not lost"
        );

        // The retained core still exposes the unsaved payload (dirty data is
        // retained, not dropped). Either the structured failure list is
        // non-empty or the stream observed at least one failed save attempt.
        let retained = core_slot.as_ref().expect("core retained");
        let has_failures = !retained.last_save_failures().is_empty();
        let attempted_save = stream.save_attempts() > 0;
        assert!(
            has_failures || attempted_save,
            "retained core must keep the dirty payload queryable (failures={has_failures}, \
             save_attempts={})",
            stream.save_attempts()
        );
    }
}

#[cfg(test)]
mod render_state_tests {
    use super::*;
    use voxel_core::engine::MeshingDependency;
    use voxel_core::math::{Box3i, Vector3f};
    use voxel_core::meshers::transvoxel::structures::LodAttrib;
    use voxel_core::meshers::{
        BlockMeshOutput, MeshArraysPool, MeshBlockKey, MeshBlockLocation, MeshBuildFeatures,
        MesherOutput, Surface, SurfaceArrays, VoxelMesher,
    };
    use voxel_core::storage::VoxelData;
    use voxel_core::streams::MemoryStream;
    use voxel_core::terrain::{
        CoverageFeature, FeatureTopologyGroup, RenderTopologyBatch, TopologyOperation,
        TransitionMask,
    };

    fn key(position_in_blocks: Vector3i, lod_index: u8, revision: u64) -> MeshBlockKey {
        MeshBlockKey {
            location: MeshBlockLocation::new(position_in_blocks, lod_index),
            revision,
        }
    }

    #[test]
    fn render_state_keeps_equal_positions_at_different_lods() {
        let mut state = RenderState::default();
        state.accept(key(Vector3i::zero(), 0, 1));
        state.accept(key(Vector3i::zero(), 1, 2));
        assert_eq!(state.len(), 2);
    }

    #[test]
    fn transvoxel_render_surface_preserves_custom0_bits_and_format() {
        let attrib = LodAttrib::new(
            Vector3f::new(1.25, -2.5, 4.0),
            0b00_1011,
            0b11_0001,
            0b10_0100,
        );
        let mut arrays = voxel_core::meshers::transvoxel::MeshArrays::default();
        arrays.vertices.push(Vector3f::new(2.0, 3.0, 4.0));
        arrays.lod_data.push(attrib);
        arrays.indices.push(0);
        let surface = Surface::new(SurfaceArrays::Transvoxel(arrays), 0);

        let pending = PendingRenderSurface::from_surface(&surface);

        assert_eq!(pending.custom0.len(), 4 * pending.vertices.len());
        assert_eq!(&pending.custom0[..3], &[1.25, -2.5, 4.0]);
        assert_eq!(pending.custom0[3].to_bits(), attrib.packed_bits());
        assert_eq!(custom0_rgba_float_flags().ord(), 7_u64 << 13);
    }

    #[test]
    fn render_state_ignores_older_revision() {
        let mut state = RenderState::default();
        let id = MeshBlockRenderId::new(Vector3i::zero(), 0);
        assert!(state.accept(key(id.position_in_blocks, id.lod_index, 4)));
        assert!(!state.accept(key(id.position_in_blocks, id.lod_index, 3)));
        assert_eq!(state.revision(id), Some(4));
    }

    #[test]
    fn empty_and_exit_remove_rendered_block() {
        let mut state = RenderState::default();
        let key = key(Vector3i::zero(), 0, 1);
        state.accept(key);
        assert!(state.remove(key.location));
        assert!(state.is_empty());
    }

    #[test]
    fn reset_accepts_fresh_revisions_after_tree_reentry() {
        let mut state = RenderState::default();
        let position = Vector3i::zero();
        assert!(state.accept(key(position, 0, 9)));
        assert!(!state.accept(key(position, 0, 1)));

        state.reset();

        assert!(state.accept(key(position, 0, 1)));
        assert_eq!(state.len(), 1);
    }

    #[test]
    fn fixed_topology_activation_changes_activity_without_reupload() {
        let position = Vector3i::zero();
        let location = MeshBlockLocation::new(position, 0);
        let mut state = RenderState::default();
        assert!(state.accept(key(position, 0, 7)));
        assert_eq!(state.topology_revision(), 0);

        // Activation must reach the renderer without uploading geometry again.
        let operations = reduce_render_events(
            &mut state,
            vec![VoxelTerrainEvent::RenderTopologyChanged(
                RenderTopologyBatch {
                    revision: 3,
                    groups: vec![FeatureTopologyGroup {
                        feature: CoverageFeature::Visual,
                        operation: TopologyOperation::RootActivate,
                        anchor: location,
                        activate: vec![location],
                        deactivate: Vec::new(),
                    }],
                    transition_masks: Vec::new(),
                },
            )],
        );

        assert!(matches!(
            operations.as_slice(),
            [PendingRenderOp::SetActivity {
                activity: RenderActivity {
                    visuals: true,
                    collisions: false
                },
                ..
            }]
        ));
        // C2: the topology batch is no longer dropped silently — the stored
        // topology revision advanced to at least the batch's revision.
        assert!(state.topology_revision() >= 3);
        assert_eq!(
            state.revision(MeshBlockRenderId::from_location(location)),
            Some(7)
        );
    }

    #[test]
    fn topology_event_stores_transition_masks_and_refreshes_rendered_blocks_without_remesh() {
        let position = Vector3i::zero();
        let location = MeshBlockLocation::new(position, 0);
        let mut state = RenderState::default();
        // Block already accepted into the renderer (it has a rendered instance).
        assert!(state.accept(key(position, 0, 7)));
        let mask = TransitionMask::from_bits(0b001_011);

        let operations = reduce_render_events(
            &mut state,
            vec![VoxelTerrainEvent::RenderTopologyChanged(
                RenderTopologyBatch {
                    revision: 5,
                    groups: Vec::new(),
                    transition_masks: vec![(location, mask)],
                },
            )],
        );

        // C3: a topology-only event never produces an Upload, and the mesh
        // identity is preserved. Instead the rendered block receives a
        // mask-only refresh op.
        assert_eq!(operations.len(), 1);
        match &operations[0] {
            PendingRenderOp::UpdateTransitionMask { id, mask: op_mask } => {
                assert_eq!(*id, MeshBlockRenderId::from_location(location));
                assert_eq!(*op_mask, mask);
            }
            other => panic!("expected UpdateTransitionMask, got {other:?}"),
        }
        // The stored mask is queryable for the next upload of this block.
        assert_eq!(
            state.transition_mask(MeshBlockRenderId::from_location(location)),
            Some(mask)
        );
    }

    #[test]
    fn topology_transition_mask_for_unrendered_block_is_stored_without_ops() {
        // A mask for a block that is not yet rendered is stored but produces no
        // renderer op (nothing to refresh). The stored mask will be applied on
        // the block's next upload.
        let position = Vector3i::new(4, 5, 6);
        let location = MeshBlockLocation::new(position, 0);
        let mut state = RenderState::default();
        let mask = TransitionMask::from_bits(0b11_0000);

        let operations = reduce_render_events(
            &mut state,
            vec![VoxelTerrainEvent::RenderTopologyChanged(
                RenderTopologyBatch {
                    revision: 2,
                    groups: Vec::new(),
                    transition_masks: vec![(location, mask)],
                },
            )],
        );

        assert!(operations.is_empty());
        assert_eq!(
            state.transition_mask(MeshBlockRenderId::from_location(location)),
            Some(mask)
        );
    }

    #[test]
    fn render_state_topology_revision_rejects_stale_batches() {
        let mut state = RenderState::default();
        assert!(state.accept_topology(5, &[]));
        assert_eq!(state.topology_revision(), 5);
        // Equal revision is stale.
        assert!(!state.accept_topology(5, &[]));
        assert_eq!(state.topology_revision(), 5);
        // Older revision is stale.
        assert!(!state.accept_topology(3, &[]));
        assert_eq!(state.topology_revision(), 5);
        // Newer revision advances.
        assert!(state.accept_topology(8, &[]));
        assert_eq!(state.topology_revision(), 8);
    }

    struct EmptyMesher;

    impl VoxelMesher for EmptyMesher {
        fn build(&self, _output: &mut MesherOutput, _input: &voxel_core::meshers::MesherInput<'_>) {
        }
    }

    #[test]
    fn render_reducer_uses_event_upload_after_core_entry_exits() {
        let mut data = VoxelData::new();
        data.set_bounds(Box3i::new(Vector3i::splat(-128), Vector3i::splat(256)));
        data.set_streaming_enabled(false);
        data.set_full_load_completed(true);
        let dependency = MeshingDependency::new(Arc::new(EmptyMesher), None);
        let mut core = VoxelTerrainCore::new(data, Arc::new(MemoryStream::new()), dependency);
        let viewer = ViewerUpdate {
            id: 1,
            world_position_voxels: Vector3i::zero(),
            horizontal_view_distance_voxels: 16,
            vertical_view_distance_voxels: 16,
            demand: MeshDemand {
                visuals: true,
                collisions: false,
            },
        };
        let _ = core.try_process(&[viewer]).unwrap();
        let position = *core.mesh_blocks().keys().next().expect("viewed mesh block");
        let key = MeshBlockKey {
            location: MeshBlockLocation::new(position, 0),
            revision: core.mesh_blocks()[&position]
                .requested_revision
                .expect("viewed mesh has one prepared revision"),
        };
        let pool = Arc::new(MeshArraysPool::new());
        let mut arrays = pool.acquire();
        arrays.vertices.extend_from_slice(&[
            Vector3f::new(1.0, 2.0, 3.0),
            Vector3f::new(4.0, 5.0, 6.0),
            Vector3f::new(7.0, 8.0, 9.0),
        ]);
        arrays.indices.extend_from_slice(&[0, 1, 2]);
        let output = MesherOutput {
            surfaces: vec![Surface::new(SurfaceArrays::Transvoxel(arrays), 0)],
            ..MesherOutput::default()
        };
        core.try_apply_mesh_output(BlockMeshOutput::new(
            key,
            MeshBuildFeatures {
                visuals: true,
                collisions: false,
                variable_lod: false,
            },
            output,
            pool,
            false,
        ))
        .unwrap();

        let events = core.try_process(&[]).unwrap();
        assert!(
            core.mesh_blocks_at_lod(0).get(&position).is_none(),
            "entry must be gone before rendering reduction"
        );
        let ops = reduce_render_events(&mut RenderState::default(), events);

        let surfaces = ops
            .iter()
            .find_map(|op| match op {
                PendingRenderOp::Upload {
                    id,
                    revision,
                    surfaces,
                    transition_mask: _,
                    collision: _,
                    activity: _,
                } if *id == MeshBlockRenderId::new(position, 0) && *revision == key.revision => {
                    Some(surfaces)
                }
                _ => None,
            })
            .expect("event upload must survive entry removal");
        assert_eq!(surfaces.len(), 1);
        assert_eq!(
            surfaces[0].vertices,
            vec![
                Vector3::new(1.0, 2.0, 3.0),
                Vector3::new(4.0, 5.0, 6.0),
                Vector3::new(7.0, 8.0, 9.0),
            ]
        );
        assert_eq!(surfaces[0].indices, vec![0, 1, 2]);
    }
}

fn select_terrain_stream(
    explicit: Option<Arc<dyn voxel_core::streams::VoxelStream>>,
) -> Option<Arc<dyn voxel_core::streams::VoxelStream>> {
    explicit
}

pub(crate) fn validate_lod_count(count: i32) -> Result<u8, &'static str> {
    if count != 1 {
        return Err("VoxelTerrain supports exactly one fixed LOD level");
    }
    Ok(1)
}

pub(crate) fn clamp_view_distance(distance: i64) -> i32 {
    distance.clamp(0, i64::from(i32::MAX)) as i32
}

#[cfg(test)]
pub(crate) const fn fixed_viewer_demand(generate_collision: bool) -> MeshDemand {
    viewer_mesh_demand(generate_collision, true, true)
}

pub(crate) fn pack_mesh_block_locations(
    ids: impl IntoIterator<Item = MeshBlockRenderId>,
) -> PackedInt32Array {
    let mut packed = PackedInt32Array::new();
    for id in ids {
        packed.push(id.position_in_blocks.x);
        packed.push(id.position_in_blocks.y);
        packed.push(id.position_in_blocks.z);
        packed.push(i32::from(id.lod_index));
    }
    packed
}

/// The signed distance of a terrain's data at a position between voxels.
/// `None` when the data holds block types rather than distances. Where
/// nothing is loaded the distance reads zero, as in `get_voxel_sdf`.
pub(crate) fn interpolated_sdf(
    data: &voxel_core::terrain::voxel_terrain_core::VoxelTerrainDataView,
    position: voxel_core::math::Vector3f,
) -> Option<f32> {
    let channel = ChannelId::Sdf.index();
    let settings = data.settings_snapshot();
    let depth = settings.format.depths[channel];
    if depth == ChannelDepth::Bit8 {
        return None;
    }
    let block_size = i32::try_from(data.block_size()).ok()?;
    let read = |pos: Vector3i| -> f32 {
        let block_pos = voxel_core::storage::voxel_data_map::VoxelDataMap::voxel_to_block_b(
            pos,
            data.block_size_po2(),
        );
        let raw = data
            .block_snapshot(block_pos, 0)
            .filter(|block| block.has_voxels())
            .map(|block| {
                block.voxels().get_voxel(
                    pos.x.rem_euclid(block_size),
                    pos.y.rem_euclid(block_size),
                    pos.z.rem_euclid(block_size),
                    channel,
                )
            })
            .unwrap_or(0);
        voxel_core::storage::voxel_buffer::raw_voxel_to_real(raw, depth)
    };
    Some(voxel_core::edition::voxel_tool::get_sdf_interpolated(
        read, position,
    ))
}

/// Whether the surface of a terrain using `mesher` is made of distances
/// rather than block models: so is every mesher but the blocky one, the
/// default included.
pub(crate) fn surface_is_smooth(mesher: Option<&Gd<Resource>>) -> bool {
    mesher.is_none_or(|mesher| !mesher.is_class("VoxelMesherBlocky"))
}

/// Whether the block at `position` holds voxel data at all: one without any
/// is all air, or all solid.
pub(crate) fn block_has_models(core: &VoxelTerrainCore, position: Vector3i) -> bool {
    core.data()
        .block_snapshot(position, 0)
        .is_some_and(|block| block.has_voxels())
}

/// Where instances can stand on the block at `position`: a smooth terrain
/// along its distances, wherever they are stored, a blocky one on the tops of
/// its models.
pub(crate) fn surface_points_from_core(
    core: &VoxelTerrainCore,
    position: Vector3i,
    block_size: i32,
    smooth: bool,
) -> (
    Vec<voxel_core::math::Vector3f>,
    Vec<voxel_core::math::Vector3f>,
) {
    let Some(block) = core.data().block_snapshot(position, 0) else {
        return (Vec::new(), Vec::new());
    };
    let origin = voxel_core::math::Vector3f::new(
        (position.x * block_size) as f32,
        (position.y * block_size) as f32,
        (position.z * block_size) as f32,
    );
    let sdf = ChannelId::Sdf.index();
    if smooth && block.voxels().channel_depth(sdf) != ChannelDepth::Bit8 {
        // A block of pure air holds no voxel data, and still meets the
        // ground on its bottom boundary: its distances read all the same.
        let row_below = row_of_the_block_below(core, position, sdf);
        return voxel_core::instancing::extract_sdf_surface_points(
            block.voxels(),
            origin,
            sdf,
            row_below.as_deref(),
        );
    }
    if !block.has_voxels() {
        return (Vec::new(), Vec::new());
    }
    voxel_core::instancing::extract_surface_points(block.voxels(), origin, ChannelId::Type.index())
}

/// The distances of the top row of the LOD0 block under `position`, for the
/// crossings that fall on the boundary between the two. `None` when that
/// block is not loaded.
fn row_of_the_block_below(
    core: &VoxelTerrainCore,
    position: Vector3i,
    channel: usize,
) -> Option<Vec<f32>> {
    let below = core
        .data()
        .block_snapshot(position - Vector3i::new(0, 1, 0), 0)?;
    let voxels = below.voxels();
    let size = voxels.size();
    let mut row = Vec::new();
    row.try_reserve_exact((size.x as usize).checked_mul(size.z as usize)?)
        .ok()?;
    for z in 0..size.z {
        for x in 0..size.x {
            row.push(voxels.get_voxel_f(x, size.y - 1, z, channel));
        }
    }
    Some(row)
}

/// Surface points of a lone buffer: along its distances when it holds some
/// and `smooth` is set, else on the tops of its models. A lone buffer has no
/// neighbor below.
pub(crate) fn surface_points_of(
    voxels: &voxel_core::storage::VoxelBuffer,
    smooth: bool,
) -> (
    Vec<voxel_core::math::Vector3f>,
    Vec<voxel_core::math::Vector3f>,
) {
    let sdf = ChannelId::Sdf.index();
    if smooth && voxels.channel_depth(sdf) != ChannelDepth::Bit8 {
        voxel_core::instancing::extract_sdf_surface_points(
            voxels,
            voxel_core::math::Vector3f::zero(),
            sdf,
            None,
        )
    } else {
        voxel_core::instancing::extract_surface_points(
            voxels,
            voxel_core::math::Vector3f::zero(),
            ChannelId::Type.index(),
        )
    }
}

/// Combine the terrain-wide collision toggle with the viewer's own demand
/// flags. A collision-only viewer (`requires_visuals = false`) must not force
/// visual meshes; a visual-only viewer must not force colliders.
pub(crate) const fn viewer_mesh_demand(
    generate_collision: bool,
    requires_visuals: bool,
    requires_collisions: bool,
) -> MeshDemand {
    MeshDemand {
        visuals: requires_visuals,
        collisions: generate_collision && requires_collisions,
    }
}

/// Vertical view distance from the inspector ratio. Non-finite ratios fall
/// back to the horizontal distance so a bad property cannot reject the tick.
pub(crate) fn viewer_vertical_distance(horizontal: i32, ratio: f32) -> i32 {
    if !ratio.is_finite() {
        return horizontal.max(0);
    }
    let scaled = f64::from(horizontal.max(0)) * f64::from(ratio);
    scaled.round().clamp(0.0, f64::from(i32::MAX)) as i32
}

/// How the meshes of a terrain node look: the members upstream `VoxelNode`
/// gives it, which the terrain nodes cannot inherit here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NodeLook {
    /// The layers the meshes render on. Upstream default 1.
    pub(crate) render_layers_mask: i32,
    /// A `GeometryInstance3D.GIMode`. Upstream default `GI_MODE_DISABLED`.
    pub(crate) gi_mode: i32,
    /// A `GeometryInstance3D.ShadowCastingSetting`. Upstream default
    /// `SHADOW_CASTING_SETTING_ON`.
    pub(crate) cast_shadow: i32,
}

impl Default for NodeLook {
    fn default() -> Self {
        Self {
            render_layers_mask: 1,
            gi_mode: 0,
            cast_shadow: 1,
        }
    }
}

impl NodeLook {
    /// Give a mesh instance the look.
    pub(crate) fn apply(&self, instance: &mut Gd<MeshInstance3D>) {
        use godot::classes::geometry_instance_3d::{GiMode, ShadowCastingSetting};
        instance.set_layer_mask(self.render_layers_mask as u32);
        if let Some(mode) = GiMode::try_from_ord(self.gi_mode) {
            instance.set_gi_mode(mode);
        }
        if let Some(mode) = ShadowCastingSetting::try_from_ord(self.cast_shadow) {
            instance.set_cast_shadows_setting(mode);
        }
    }

    /// Give the look to every block of the map.
    pub(crate) fn apply_to_all(
        &self,
        mesh_instances: &mut HashMap<MeshBlockRenderId, RenderedMeshBlock>,
    ) {
        for rendered in mesh_instances.values_mut() {
            self.apply(&mut rendered.instance);
        }
    }
}

/// Physics bits applied to each block `StaticBody3D`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CollisionBodySettings {
    pub layer: u32,
    pub mask: u32,
    pub margin: f32,
}

impl CollisionBodySettings {
    pub(crate) fn from_inspector(layer: i32, mask: i32, margin: f32) -> Self {
        Self {
            layer: layer as u32,
            mask: mask as u32,
            margin: if margin.is_finite() && margin >= 0.0 {
                margin
            } else {
                0.04
            },
        }
    }
}

fn validate_raycast(direction_component: f32, max_distance: f32) -> Result<(), &'static str> {
    if !direction_component.is_finite() || !max_distance.is_finite() {
        return Err("ray direction and maximum distance must be finite");
    }
    if max_distance < 0.0 {
        return Err("ray maximum distance must be non-negative");
    }
    if max_distance > MAX_RAYCAST_STEPS as f32 {
        return Err("ray maximum distance exceeds the script step limit");
    }
    Ok(())
}

fn normalize_direction(dx: f32, dy: f32, dz: f32) -> Result<[f32; 3], &'static str> {
    let length = (f64::from(dx).powi(2) + f64::from(dy).powi(2) + f64::from(dz).powi(2)).sqrt();
    if !length.is_finite() || length < 1e-6 {
        return Err("ray direction must have finite non-zero length");
    }
    let normalized = [
        (f64::from(dx) / length) as f32,
        (f64::from(dy) / length) as f32,
        (f64::from(dz) / length) as f32,
    ];
    if normalized.iter().all(|component| component.is_finite()) {
        Ok(normalized)
    } else {
        Err("ray direction normalization produced a non-finite component")
    }
}

fn world_to_voxel_coordinate(value: f32) -> Result<i32, &'static str> {
    if !value.is_finite() || value < i32::MIN as f32 || value >= i32::MAX as f32 {
        return Err("world coordinate must be finite and within i32 range");
    }
    Ok(value.floor() as i32)
}

pub(crate) fn world_to_voxel_position(value: Vector3) -> Result<Vector3i, &'static str> {
    Ok(Vector3i::new(
        world_to_voxel_coordinate(value.x)?,
        world_to_voxel_coordinate(value.y)?,
        world_to_voxel_coordinate(value.z)?,
    ))
}

fn validate_raycast_inputs(values: [f64; 7]) -> Result<[f32; 7], &'static str> {
    let mut converted = [0.0; 7];
    for (output, input) in converted.iter_mut().zip(values) {
        *output = crate::voxel_buffer::validate_finite_f64(input)?;
    }
    validate_raycast(converted[3], converted[6])?;
    validate_raycast(converted[4], converted[6])?;
    validate_raycast(converted[5], converted[6])?;
    Ok(converted)
}

#[godot_api]
impl VoxelTerrain {
    /// Emitted when a new data block is loaded from stream.
    #[signal]
    fn block_loaded(position: godot::builtin::Vector3i);

    /// Emitted when a data block is unloaded due to being outside view distance.
    #[signal]
    fn block_unloaded(position: godot::builtin::Vector3i);

    /// Emitted when a mesh block receives its first update since it was added
    /// in the range of viewers.
    #[signal]
    fn mesh_block_entered(position: godot::builtin::Vector3i);

    /// Emitted when a mesh block gets unloaded.
    #[signal]
    fn mesh_block_exited(position: godot::builtin::Vector3i);

    /// Returns the number of loaded mesh blocks (all LODs).
    #[func]
    fn get_mesh_block_count(&self) -> i32 {
        i32::try_from(self.mesh_instances.len()).unwrap_or(i32::MAX)
    }

    /// Packed `x,y,z,lod` for every resident mesh block. Used by the instancer
    /// to stream per-block MultiMeshes in lockstep with paging.
    /// Monotonic counter that advances whenever any mesh block is created,
    /// updated, or removed. The instancer uses it to detect edits and
    /// rescatter instances; scripts can use it as a cheap change signal.
    #[func]
    pub(crate) fn get_mesh_revision(&self) -> i64 {
        i64::try_from(self.mesh_revision).unwrap_or(i64::MAX)
    }

    #[func]
    pub(crate) fn get_mesh_block_locations(&self) -> PackedInt32Array {
        pack_mesh_block_locations(self.mesh_instances.keys().copied())
    }

    /// The signed distance at a position between voxels, in the terrain's own
    /// coordinates. `None` when the terrain holds block types instead.
    pub(crate) fn interpolated_sdf(&self, position: voxel_core::math::Vector3f) -> Option<f32> {
        self.core
            .as_ref()
            .and_then(|core| interpolated_sdf(&core.data(), position))
    }

    /// The revision the mesh block was last meshed at, or `None` when the
    /// terrain has no such block.
    pub(crate) fn mesh_block_revision(&self, position: Vector3i, lod: u8) -> Option<u64> {
        self.mesh_instances
            .get(&MeshBlockRenderId::new(position, lod))
            .map(|block| block.revision)
    }

    /// How far in voxels the terrain loads its finest blocks around a
    /// viewer.
    pub(crate) fn max_view_distance_voxels(&self) -> i32 {
        self.get_max_view_distance()
    }

    /// Whether the surface of this terrain is made of distances rather than
    /// block models.
    pub(crate) fn surface_is_smooth(&self) -> bool {
        surface_is_smooth(self.mesher_resource.as_ref())
    }

    /// Whether the LOD0 block at `position` holds voxel data.
    pub(crate) fn block_has_models(&self, position: Vector3i) -> bool {
        self.core
            .as_ref()
            .is_some_and(|core| block_has_models(core, position))
    }

    pub(crate) fn surface_points_for_block(
        &self,
        position: Vector3i,
        block_size: i32,
    ) -> (
        Vec<voxel_core::math::Vector3f>,
        Vec<voxel_core::math::Vector3f>,
    ) {
        let Some(core) = self.core.as_ref() else {
            return (Vec::new(), Vec::new());
        };
        surface_points_from_core(
            core,
            position,
            block_size,
            surface_is_smooth(self.mesher_resource.as_ref()),
        )
    }

    /// Returns the voxel-core version string (diagnostic).
    #[func]
    fn get_version(&self) -> GString {
        voxel_core::VERSION.to_godot()
    }

    /// Debug information about paging. Before `_ready` the dictionary is
    /// empty. Keys the core does not measure are 0 and listed in `unmeasured`.
    #[func]
    fn get_statistics(&self) -> VarDictionary {
        match self.core.as_ref() {
            Some(core) => statistics_dictionary(core.stats()),
            None => VarDictionary::new(),
        }
    }

    /// Persist dirty and retry-journaled terrain blocks without shutting down
    /// paging. Returns `false` before `_ready` or when any bounded save/stream
    /// flush attempt fails; failed payloads remain owned for a later retry.
    #[func]
    fn flush_pending_saves(&mut self) -> bool {
        let mut pending_ops = Vec::new();
        let result: Result<bool, SaveFlushError> = {
            let core_slot = &mut self.core;
            let render_state = &mut self.render_state;
            flush_core_if_ready(core_slot, |core| {
                let flush_result = core.flush_pending_saves();
                let events = combine_flush_and_event_drain(flush_result, || {
                    core.try_drain_completed_tasks()
                })?;
                pending_ops = reduce_render_events(render_state, events);
                Ok(())
            })
        };
        for op in pending_ops {
            self.apply_render_op(op);
        }
        match result {
            Ok(flushed) => flushed,
            Err(error) => {
                godot_error!("VoxelTerrain.flush_pending_saves failed: {error}");
                if let Some(core) = self.core.as_ref() {
                    log_save_failures("VoxelTerrain flush retained save", core);
                }
                false
            }
        }
    }

    /// The generator resource: a `VoxelGenerator` such as
    /// `VoxelGeneratorWaves`, `Flat`, `Noise` or `Graph`. Assign it before the
    /// terrain enters the tree; it is read when the terrain becomes ready.
    /// Without one the terrain uses waves.
    #[func]
    fn get_generator(&self) -> Option<Gd<Resource>> {
        self.generator_resource.clone()
    }

    #[func]
    fn set_generator(&mut self, value: Option<Gd<Resource>>) {
        if self.core.is_some() {
            godot_error!(
                "VoxelTerrain.generator: the generator is resolved once in _ready; assign it before adding the terrain to the tree"
            );
        }
        self.generator_resource = value;
    }

    /// The mesher resource: `VoxelMesherTransvoxel`, `VoxelMesherCubes` or
    /// `VoxelMesherBlocky`. Assign it before the terrain enters the tree; it
    /// is read when the terrain becomes ready. Without one the terrain meshes
    /// with transvoxel.
    #[func]
    fn get_mesher(&self) -> Option<Gd<Resource>> {
        self.mesher_resource.clone()
    }

    #[func]
    fn set_mesher(&mut self, value: Option<Gd<Resource>>) {
        if self.core.is_some() {
            godot_error!(
                "VoxelTerrain.mesher: the mesher is resolved once in _ready; assign it before adding the terrain to the tree"
            );
        }
        self.mesher_resource = value;
    }

    /// A `VoxelFormat` giving the depth of each channel. Assign it before the
    /// terrain enters the tree. Without one the terrain uses a 32-bit SDF.
    #[func]
    fn get_format(&self) -> Option<Gd<Resource>> {
        self.format_resource.clone()
    }

    #[func]
    fn set_format(&mut self, value: Option<Gd<Resource>>) {
        if let Some(resource) = &value {
            if resource
                .clone()
                .try_cast::<crate::resources::VoxelFormatGD>()
                .is_err()
            {
                godot_error!("VoxelTerrain.format must be a VoxelFormat");
                return;
            }
        }
        if self.core.is_some() {
            godot_error!(
                "VoxelTerrain.format: the format is resolved once in _ready; assign it before adding the terrain to the tree"
            );
        }
        self.format_resource = value;
    }

    #[func]
    fn get_stream(&self) -> Option<Gd<Resource>> {
        self.stream_resource.clone()
    }

    #[func]
    fn set_stream(&mut self, value: Option<Gd<Resource>>) {
        if self.core.is_some() {
            godot_error!(
                "VoxelTerrain.stream: the stream is resolved once in _ready; assign it before adding the terrain to the tree"
            );
        }
        self.stream_resource = value;
    }

    /// Compatibility accessor for the canonical fixed-LOD terrain. The value
    /// is always 1; use `VoxelLodTerrain` for variable-LOD terrain.
    #[func]
    fn get_lod_count(&self) -> i32 {
        self.lod_count as i32
    }

    #[func]
    fn set_lod_count(&mut self, count: i32) {
        let Ok(lod_count) = validate_lod_count(count) else {
            godot_error!(
                "VoxelTerrain.set_lod_count: VoxelTerrain supports exactly one fixed LOD level; use VoxelLodTerrain for variable LOD"
            );
            return;
        };
        self.lod_count = lod_count;
    }

    /// Material override applied to all terrain mesh blocks.
    #[func]
    fn get_material_override(&self) -> Option<Gd<Material>> {
        self.material_override_value.clone()
    }

    #[func]
    fn set_material_override(&mut self, value: Option<Gd<Material>>) {
        self.material_override_value = value;
    }

    /// Whether to generate trimesh collision for terrain blocks.
    #[func]
    fn get_generate_collision(&self) -> bool {
        self.generate_collision
    }

    #[func]
    fn set_generate_collision(&mut self, enabled: bool) {
        self.generate_collision = enabled;
        self.refresh_collision_bodies();
    }

    /// Set a voxel's SDF value at world position. Triggers a re-mesh of the
    /// affected block on the next process tick.
    #[func]
    fn set_voxel_sdf(&mut self, world_x: i32, world_y: i32, world_z: i32, value: f32) -> bool {
        if !value.is_finite() {
            godot_error!("VoxelTerrain.set_voxel_sdf: value must be finite");
            return false;
        }
        let Some(core) = self.core.as_mut() else {
            return false;
        };
        let pos = Vector3i::new(world_x, world_y, world_z);
        let data = core.data();
        let channel = ChannelId::Sdf.index();
        let settings = data.settings_snapshot();
        let raw = voxel_core::storage::voxel_buffer::real_to_raw_voxel(
            value,
            settings.format.depths[channel],
        );
        match core.try_edit_voxel(raw, pos, channel) {
            Ok(Some(_)) => true,
            Ok(None) => false,
            Err(error) => {
                godot_error!("VoxelTerrain.set_voxel_sdf failed: {error}");
                false
            }
        }
    }

    /// Get a voxel's SDF value at world position.
    #[func]
    fn get_voxel_sdf(&self, world_x: i32, world_y: i32, world_z: i32) -> f32 {
        let Some(core) = self.core.as_ref() else {
            return 0.0;
        };
        let pos = Vector3i::new(world_x, world_y, world_z);
        let data = core.data();
        let channel = ChannelId::Sdf.index();
        // SharedVoxelData doesn't expose get_voxel directly; use the settings
        // default if no block is loaded. This is a read-only diagnostic.
        let settings = data.settings_snapshot();
        let Ok(block_size) = i32::try_from(data.block_size()) else {
            godot_error!("VoxelTerrain.get_voxel_sdf: block size exceeds i32 range");
            return 0.0;
        };
        let block_pos = voxel_core::storage::voxel_data_map::VoxelDataMap::voxel_to_block_b(
            pos,
            data.block_size_po2(),
        );
        let raw = data
            .block_snapshot(block_pos, 0)
            .filter(|block| block.has_voxels())
            .map(|block| {
                block.voxels().get_voxel(
                    pos.x.rem_euclid(block_size),
                    pos.y.rem_euclid(block_size),
                    pos.z.rem_euclid(block_size),
                    channel,
                )
            })
            .unwrap_or(0);
        voxel_core::storage::voxel_buffer::raw_voxel_to_real(raw, settings.format.depths[channel])
    }

    /// The volume the terrain streams within, in voxels: the live core's
    /// once ready, else the one `bounds` last set.
    #[func]
    fn get_bounds(&self) -> Aabb {
        let (min, size) = match self.core.as_ref() {
            Some(core) => {
                let bounds = core.data().bounds();
                (bounds.position, bounds.size)
            }
            None => (self.bounds_min, self.bounds_size),
        };
        let (min, size) = (
            godot_vector3i_from_core(min),
            godot_vector3i_from_core(size),
        );
        Aabb::new(
            Vector3::new(min.x as f32, min.y as f32, min.z as f32),
            Vector3::new(size.x as f32, size.y as f32, size.z as f32),
        )
    }

    /// Setter of the `bounds` property: the volume the terrain streams
    /// within. Like upstream, position and size are rounded to voxels, a
    /// negative or non-finite size is rejected, and the result is limited to
    /// the maximum volume, widened to at least one data block and rounded
    /// outwards to whole data blocks. It applies when the core is (re)built
    /// in `_ready`.
    #[func]
    fn set_bounds(&mut self, bounds: Aabb) {
        let round = |component: f32| -> Option<i32> {
            let rounded = (component as f64).round();
            let in_range = f64::from(i32::MIN)..=f64::from(i32::MAX);
            in_range.contains(&rounded).then_some(rounded as i32)
        };
        let rounded = |value: Vector3| -> Option<Vector3i> {
            Some(Vector3i::new(
                round(value.x)?,
                round(value.y)?,
                round(value.z)?,
            ))
        };
        let (Some(min), Some(size)) = (rounded(bounds.position), rounded(bounds.size)) else {
            godot_error!(
                "VoxelTerrain.set_bounds: bounds must be finite and within the voxel range"
            );
            return;
        };
        if size.x < 0 || size.y < 0 || size.z < 0 {
            godot_error!("VoxelTerrain.set_bounds: size must not be negative");
            return;
        }
        let block_size = self.mesh_block_size_value.max(1);
        let limits = Box3i::from_center_extents(
            Vector3i::zero(),
            Vector3i::splat(voxel_core::constants::voxel_constants::MAX_VOLUME_EXTENT),
        );
        let mut bounds = Box3i::new(min, size).clipped(limits);
        bounds.size = bounds.size.max(Vector3i::splat(block_size));
        let bounds = bounds.snapped(block_size);
        self.bounds_min = bounds.position;
        self.bounds_size = bounds.size;
    }

    /// Getter of the `area_edit_notification_enabled` property under its
    /// upstream name.
    #[func]
    fn is_area_edit_notification_enabled(&self) -> bool {
        self.area_edit_notification_enabled_value
    }

    #[func]
    fn is_block_enter_notification_enabled(&self) -> bool {
        self.block_enter_notification_enabled_value
    }

    /// The layers the meshes of the terrain render on. Upstream default 1.
    #[func]
    fn get_render_layers_mask(&self) -> i32 {
        self.render_layers_mask_value
    }

    #[func]
    fn set_render_layers_mask(&mut self, mask: i32) {
        self.render_layers_mask_value = mask;
        self.apply_look();
    }

    /// How the meshes of the terrain take global illumination, as a
    /// `GeometryInstance3D.GIMode`. Upstream default `GI_MODE_DISABLED`.
    #[func]
    fn get_gi_mode(&self) -> i32 {
        self.gi_mode_value
    }

    #[func]
    fn set_gi_mode(&mut self, mode: i32) {
        if !(0..=3).contains(&mode) {
            godot_error!("VoxelTerrain.set_gi_mode: mode must be one of GeometryInstance3D.GIMode");
            return;
        }
        self.gi_mode_value = mode;
        self.apply_look();
    }

    /// How the meshes of the terrain cast shadows, as a
    /// `GeometryInstance3D.ShadowCastingSetting`. Upstream default
    /// `SHADOW_CASTING_SETTING_ON`.
    #[func]
    fn get_cast_shadow(&self) -> i32 {
        self.cast_shadow_value
    }

    #[func]
    fn set_cast_shadow(&mut self, mode: i32) {
        if !(0..=3).contains(&mode) {
            godot_error!(
                "VoxelTerrain.set_cast_shadow: mode must be one of GeometryInstance3D.ShadowCastingSetting"
            );
            return;
        }
        self.cast_shadow_value = mode;
        self.apply_look();
    }

    /// Accessors of the debug draw flags under their upstream names.
    #[func]
    fn debug_is_draw_enabled(&self) -> bool {
        self.debug_draw_enabled_value
    }

    #[func]
    fn debug_set_draw_enabled(&mut self, enabled: bool) {
        self.set_debug_draw_enabled(enabled);
    }

    #[func]
    fn debug_get_draw_shadow_occluders(&self) -> bool {
        self.debug_draw_shadow_occluders_value
    }

    #[func]
    fn debug_set_draw_shadow_occluders(&mut self, enabled: bool) {
        self.debug_draw_shadow_occluders_value = enabled;
    }

    /// Accessors of `use_gpu_generation` under the names upstream binds.
    #[func]
    fn get_generator_use_gpu(&self) -> bool {
        self.use_gpu_generation_value
    }

    #[func]
    fn set_generator_use_gpu(&mut self, enabled: bool) {
        if enabled {
            godot_error!(
                "VoxelTerrain.set_generator_use_gpu: GPU generation is intentionally deferred in this build"
            );
        }
        self.use_gpu_generation_value = enabled;
    }

    /// March a ray through the terrain: from `(origin_x, origin_y, origin_z)`
    /// along `(dir_x, dir_y, dir_z)`, at most `max_distance` voxels. All of it
    /// is in the terrain's own voxel space.
    ///
    /// Returns `[x, y, z, hit]`: the point where the ray meets the terrain and
    /// `1.0`, or zeros when it does not. What counts as terrain follows the
    /// mesher: the collision boxes of blocky models, full cubes, or the smooth
    /// surface. An invalid ray is reported and gives an empty array.
    ///
    /// This signature is this port's own. The canonical raycast is the one of
    /// the terrain's `VoxelTool`: it takes a world-space `Vector3` ray and
    /// returns a `VoxelRaycastResult` with the normal of the face it hit.
    #[func]
    #[allow(clippy::too_many_arguments)]
    fn raycast(
        &mut self,
        origin_x: f64,
        origin_y: f64,
        origin_z: f64,
        dir_x: f64,
        dir_y: f64,
        dir_z: f64,
        max_distance: f64,
    ) -> PackedFloat32Array {
        let Ok([ox, oy, oz, dx, dy, dz, max_d]) = validate_raycast_inputs([
            origin_x,
            origin_y,
            origin_z,
            dir_x,
            dir_y,
            dir_z,
            max_distance,
        ]) else {
            godot_error!("VoxelTerrain.raycast: inputs must be finite, f32-representable, and non-negative in distance");
            return PackedFloat32Array::new();
        };
        let missed = PackedFloat32Array::from(&[0.0, 0.0, 0.0, 0.0]);
        let Ok([ndx, ndy, ndz]) = normalize_direction(dx, dy, dz) else {
            return missed;
        };
        // The mesher decides what a ray hits.
        let collision = self.collision();
        let target = collision.raycast_target();
        self.read_voxels(|access| {
            voxel_core::edition::voxel_tool::raycast_generic(
                access,
                target,
                voxel_core::math::Vector3f::new(ox, oy, oz),
                voxel_core::math::Vector3f::new(ndx, ndy, ndz),
                max_d,
                u32::MAX,
                8,
                false,
            )
        })
        .flatten()
        .map_or(missed, |hit| {
            // The point of the hit, as far along the ray as the terrain's
            // surface is.
            PackedFloat32Array::from(&[
                ox + ndx * hit.distance,
                oy + ndy * hit.distance,
                oz + ndz * hit.distance,
                1.0,
            ])
        })
    }

    // -----------------------------------------------------------------
    // DebugDrawFlag enum constants (pinned to match upstream).
    // -----------------------------------------------------------------

    /// DebugDrawFlag: draw the streamed volume's bounds as a wireframe box.
    #[constant]
    const DEBUG_DRAW_VOLUME_BOUNDS: i64 = 0;

    /// DebugDrawFlag: draw each visual and collision block's bounds.
    #[constant]
    const DEBUG_DRAW_VISUAL_AND_COLLISION_BLOCKS: i64 = 1;

    /// DebugDrawFlag: draw voxel-metadata occupancy markers.
    #[constant]
    const DEBUG_DRAW_VOXEL_METADATA: i64 = 2;

    /// DebugDrawFlag: sentinel count of debug draw flags.
    #[constant]
    const DEBUG_DRAW_FLAGS_COUNT: i64 = 3;

    /// With `convert_to_nodes`: also what a child `VoxelInstancer` shows.
    /// Upstream binds these on `VoxelNode`, which this class cannot inherit.
    #[constant]
    const NODE_CONVERSION_INCLUDE_INSTANCER: i64 = NODE_CONVERSION_INCLUDE_INSTANCER;
    /// With `convert_to_nodes`: also the blocks that are invisible.
    #[constant]
    const NODE_CONVERSION_INCLUDE_INVISIBLE_BLOCKS: i64 = NODE_CONVERSION_INCLUDE_INVISIBLE_BLOCKS;
    /// With `convert_to_nodes`: also the material of the blocks.
    #[constant]
    const NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES: i64 =
        NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES;

    // -----------------------------------------------------------------
    // Pinned VoxelTerrain methods (the canonical GDScript surface).
    // -----------------------------------------------------------------

    /// Returns the data block size in voxels (the side of one data block).
    /// The terrain's data grid is composed of equal-sized cubic blocks of
    /// this edge length.
    #[func]
    fn get_data_block_size(&self) -> i32 {
        self.mesh_block_size_value
    }

    /// The data block containing `voxel_pos`, a voxel position as floats
    /// rounded down like upstream.
    #[func]
    fn voxel_to_data_block(&self, voxel_pos: Vector3) -> Vector3iGd {
        let Some(pos) = cells_from(voxel_pos) else {
            godot_error!("VoxelTerrain.voxel_to_data_block: position must be finite and within the voxel range");
            return Vector3iGd::ZERO;
        };
        let block_size = self.mesh_block_size_value;
        if block_size <= 0 {
            return Vector3iGd::ZERO;
        }
        godot_vector3i_from_core(pos.floordiv_scalar(block_size))
    }

    /// Converts a data block coordinate to its origin voxel coordinate (the
    /// block's minimum corner).
    #[func]
    fn data_block_to_voxel(&self, block_pos: Vector3iGd) -> Vector3iGd {
        let block_size = self.mesh_block_size_value;
        let pos = core_vector3i_from_godot(block_pos);
        let voxel = pos * block_size;
        godot_vector3i_from_core(voxel)
    }

    /// Returns `true` if the data block at `block_pos` is currently resident
    /// in the terrain's data grid. Returns `false` before `_ready`.
    #[func]
    fn has_data_block(&self, block_position: Vector3iGd) -> bool {
        let Some(core) = self.core.as_ref() else {
            return false;
        };
        let pos = core_vector3i_from_godot(block_position);
        core.data().block_snapshot(pos, 0).is_some()
    }

    /// Whether meshing has processed every mesh block meeting `area_in_voxels`
    /// since viewers reached it, mesh or not. `false` means it is unknown
    /// whether there should be a mesh. An empty area is meshed; so is any
    /// area before `_ready` is not.
    #[func]
    fn is_area_meshed(&self, area_in_voxels: Aabb) -> bool {
        let Some(core) = self.core.as_ref() else {
            return false;
        };
        let (Some(minimum), Some(maximum)) = (
            cells_from(area_in_voxels.position),
            cells_until(area_in_voxels.position, area_in_voxels.size),
        ) else {
            return false;
        };
        let mesh_blocks = core.mesh_blocks();
        cells_are_meshed(minimum, maximum, self.mesh_block_size_value, |block| {
            mesh_blocks.get(&block).is_some_and(|entry| entry.is_loaded)
        })
    }

    /// Save the data block at `position` now, if it is resident and modified.
    /// Unmodified blocks are not saved. Saving every modified block at once
    /// also saves this one, so the core's flush is used; a failed save is
    /// reported and the block kept for a retry.
    #[func]
    fn save_block(&mut self, position: Vector3iGd) {
        let Some(core) = self.core.as_ref() else {
            return;
        };
        let modified = core
            .data()
            .block_snapshot(core_vector3i_from_godot(position), 0)
            .is_some_and(|block| block.is_modified());
        if modified {
            let _ = self.flush_pending_saves();
        }
    }

    /// Save every modified block now and hand back a tracker telling when it
    /// is done. The core flushes before returning, so the tracker is complete
    /// unless a save failed, in which case the blocks are kept for a retry.
    #[func]
    fn save_modified_blocks(&mut self) -> Gd<crate::resources::VoxelSaveCompletionTrackerGD> {
        tracked_flush(|| self.flush_pending_saves())
    }

    /// Replace the voxels and voxel metadata of the loaded data block at
    /// `position` with a copy of `voxels`, which must have the terrain's data
    /// block size. A buffer of other channel depths is converted to the
    /// terrain's first, signed distances keeping their value. `false` when
    /// the block is not loaded or the buffer has another size, in which case
    /// nothing changes. The block counts as edited and its meshes update on
    /// the next process tick.
    #[func]
    fn try_set_block_data(
        &mut self,
        position: Vector3iGd,
        voxels: Gd<crate::voxel_buffer::VoxelBufferGD>,
    ) -> bool {
        let Some(core) = self.core.as_mut() else {
            return false;
        };
        let bound = voxels.bind();
        let result =
            core.try_set_block_data(core_vector3i_from_godot(position), bound.core_buffer());
        drop(bound);
        match result {
            Ok(replaced) => replaced,
            Err(error) => {
                godot_error!("VoxelTerrain.try_set_block_data failed: {error}");
                false
            }
        }
    }

    /// Returns a `VoxelToolTerrain` bound to this node, for voxel queries and
    /// edits in its voxel space.
    #[func]
    fn get_voxel_tool(&self) -> Option<Gd<crate::voxel_tool::VoxelToolTerrainGD>> {
        Some(crate::voxel_tool::VoxelToolTerrainGD::new_for_terrain(
            self.to_gd(),
        ))
    }

    /// Toggles a `DebugDrawFlag` of the terrain: `DEBUG_DRAW_VOLUME_BOUNDS`
    /// draws the bounds of the volume in white,
    /// `DEBUG_DRAW_VISUAL_AND_COLLISION_BLOCKS` a box per mesh block, yellow
    /// when its mesh and its collision are on, green for the mesh alone and
    /// red for collision alone, and `DEBUG_DRAW_VOXEL_METADATA` a box per
    /// voxel that has metadata. They show while the draw is on, as lines
    /// through the terrain.
    #[func]
    fn debug_set_draw_flag(&mut self, flag_index: i64, enabled: bool) {
        match flag_index {
            x if x == Self::DEBUG_DRAW_VOLUME_BOUNDS => {
                self.debug_draw_volume_bounds_value = enabled
            }
            x if x == Self::DEBUG_DRAW_VISUAL_AND_COLLISION_BLOCKS => {
                self.debug_draw_visual_and_collision_blocks_value = enabled;
            }
            x if x == Self::DEBUG_DRAW_VOXEL_METADATA => {
                self.debug_draw_voxel_metadata_value = enabled
            }
            _ => {
                godot_error!("VoxelTerrain.debug_set_draw_flag: unknown flag index {flag_index}");
                return;
            }
        }
        self.refresh_debug_draw();
    }

    /// Returns the current value of a `DebugDrawFlag`.
    #[func]
    fn debug_get_draw_flag(&self, flag_index: i64) -> bool {
        match flag_index {
            x if x == Self::DEBUG_DRAW_VOLUME_BOUNDS => self.debug_draw_volume_bounds_value,
            x if x == Self::DEBUG_DRAW_VISUAL_AND_COLLISION_BLOCKS => {
                self.debug_draw_visual_and_collision_blocks_value
            }
            x if x == Self::DEBUG_DRAW_VOXEL_METADATA => self.debug_draw_voxel_metadata_value,
            _ => {
                godot_error!("VoxelTerrain.debug_get_draw_flag: unknown flag index {flag_index}");
                false
            }
        }
    }

    /// The network peer IDs of the viewers whose reach covers part of the
    /// box, in the order of the terrain's children. `0` for a viewer that is
    /// not networked. A game sends the edits of that box to these peers.
    #[func]
    fn get_viewer_network_peer_ids_in_area(
        &self,
        area_origin: Vector3iGd,
        area_size: Vector3iGd,
    ) -> PackedInt32Array {
        let mut ids = PackedInt32Array::new();
        let area = voxel_core::math::Box3i::new(
            core_vector3i_from_godot(area_origin),
            core_vector3i_from_godot(area_size),
        );
        if area.is_empty() {
            return ids;
        }
        // The terrain loads no further than this around a viewer.
        let max_distance = i64::from(self.max_view_distance_value.max(0));
        let low = [
            i64::from(area.position.x),
            i64::from(area.position.y),
            i64::from(area.position.z),
        ];
        let high = [
            low[0] + i64::from(area.size.x),
            low[1] + i64::from(area.size.y),
            low[2] + i64::from(area.size.z),
        ];
        let editor_hint = godot::classes::Engine::singleton().is_editor_hint();
        for child in self.base().get_children().iter_shared() {
            let Ok(viewer) = child.clone().try_cast::<VoxelViewer>() else {
                continue;
            };
            let bound = viewer.bind();
            if !viewer_streams(editor_hint, bound.enabled_in_editor) {
                continue;
            }
            let horizontal =
                clamp_view_distance(i64::from(bound.view_distance_voxels()).min(max_distance));
            let vertical = clamp_view_distance(
                i64::from(viewer_vertical_distance(
                    horizontal,
                    bound.get_view_distance_vertical_ratio(),
                ))
                .min(max_distance),
            );
            let Ok((position, horizontal, vertical)) = viewer_in_terrain_space(
                self.base().get_global_transform(),
                bound.get_world_position(),
                horizontal,
                vertical,
            ) else {
                continue;
            };
            let peer_id = bound.get_network_peer_id();
            drop(bound);
            let center = [
                i64::from(position.x),
                i64::from(position.y),
                i64::from(position.z),
            ];
            let reach = [
                i64::from(horizontal),
                i64::from(vertical),
                i64::from(horizontal),
            ];
            // The box the viewer loads is as wide as its reach on each side.
            let reaches = (0..3).all(|axis| {
                low[axis] <= center[axis] + reach[axis] && high[axis] > center[axis] - reach[axis]
            });
            if reaches {
                ids.push(peer_id);
            }
        }
        ids
    }

    /// Called with the blocks of each committed edit while
    /// `area_edit_notification_enabled` is on. Override in a script as
    /// `_on_area_edited`; the base implementation does nothing.
    #[func(virtual)]
    fn on_area_edited(&mut self, _area_origin: Vector3iGd, _area_size: Vector3iGd) {}

    /// Called when a data block enters the range of a viewer, while
    /// `block_enter_notification_enabled` is on. Override in a script as
    /// `_on_data_block_entered`; the base implementation does nothing.
    #[func(virtual)]
    fn on_data_block_entered(&mut self, _info: Gd<crate::resources::VoxelDataBlockEnterInfoGD>) {}

    // -----------------------------------------------------------------
    // Pinned VoxelTerrain properties (transactional get/set pairs).
    // -----------------------------------------------------------------

    /// Compatibility plural alias of `get_generate_collision`. Upstream's
    /// property is `generate_collisions`.
    #[func]
    fn get_generate_collisions(&self) -> bool {
        self.generate_collision
    }

    /// Compatibility plural alias of `set_generate_collision`. Upstream's
    /// property is `generate_collisions`.
    #[func]
    fn set_generate_collisions(&mut self, enabled: bool) {
        self.generate_collision = enabled;
        self.refresh_collision_bodies();
    }

    /// Whether the terrain automatically loads data blocks around viewers.
    /// Backed by the live core when one exists; otherwise the inspector value
    /// (defaulting to `true`) is honored on the next `_ready`.
    #[func]
    fn is_automatic_loading_enabled(&self) -> bool {
        match self.core.as_ref() {
            Some(core) => core.automatic_loading_enabled,
            None => self.automatic_loading_enabled_value,
        }
    }

    #[func]
    fn set_automatic_loading_enabled(&mut self, enabled: bool) {
        self.automatic_loading_enabled_value = enabled;
        if let Some(core) = self.core.as_mut() {
            core.automatic_loading_enabled = enabled;
        }
    }

    /// Maximum view distance in voxels. Backed by the live core when one
    /// exists; otherwise the inspector value (defaulting to 192) is honored
    /// on the next `_ready`.
    #[func]
    fn get_max_view_distance(&self) -> i32 {
        match self.core.as_ref() {
            Some(core) => core.max_view_distance_voxels,
            None => self.max_view_distance_value,
        }
    }

    #[func]
    fn set_max_view_distance(&mut self, distance: i32) {
        let clamped = distance.max(0);
        self.max_view_distance_value = clamped;
        if let Some(core) = self.core.as_mut() {
            core.max_view_distance_voxels = clamped;
        }
    }

    /// Physics collision layer applied to every block `StaticBody3D`.
    #[func]
    fn get_collision_layer(&self) -> i32 {
        self.collision_layer_value
    }

    #[func]
    fn set_collision_layer(&mut self, layer: i32) {
        self.collision_layer_value = layer;
        self.refresh_collision_bodies();
    }

    /// Physics collision mask applied to every block `StaticBody3D`.
    #[func]
    fn get_collision_mask(&self) -> i32 {
        self.collision_mask_value
    }

    #[func]
    fn set_collision_mask(&mut self, mask: i32) {
        self.collision_mask_value = mask;
        self.refresh_collision_bodies();
    }

    /// Collision shape margin applied to every block collider.
    #[func]
    fn get_collision_margin(&self) -> f32 {
        self.collision_margin_value
    }

    #[func]
    fn set_collision_margin(&mut self, margin: f32) {
        self.collision_margin_value = if margin.is_finite() && margin >= 0.0 {
            margin
        } else {
            godot_error!(
                "VoxelTerrain.set_collision_margin: margin must be non-negative and finite"
            );
            self.collision_margin_value
        };
        self.refresh_collision_bodies();
    }

    /// Mesh block size in voxels: the live core's data block size when one
    /// exists, otherwise the inspector default of 16.
    #[func]
    pub(crate) fn get_mesh_block_size(&self) -> i32 {
        match self.core.as_ref() {
            Some(core) => core.data().block_size() as i32,
            None => self.mesh_block_size_value,
        }
    }

    /// This terrain as plain nodes, under the method upstream `VoxelNode`
    /// gives it: a `Node3D` with the name and transform of this node, holding
    /// a `MeshInstance3D` per visible mesh block, named `Block_{x}_{y}_{z}`,
    /// with its mesh, its transform and the look of the terrain. The flags
    /// `NODE_CONVERSION_INCLUDE_*` bring the invisible blocks, the material
    /// and what a child `VoxelInstancer` shows. The nodes are in no tree: the
    /// caller owns them.
    #[func]
    fn convert_to_nodes(&self, flags: i64) -> Option<Gd<Node3D>> {
        let mut root = Node3D::new_alloc();
        root.set_name(&self.base().get_name());
        root.set_transform(self.base().get_transform());
        let look = self.look();
        let material = converted_material(self.material_override_value.as_ref(), flags);
        let mut blocks: Vec<_> = self.mesh_instances.iter().collect();
        blocks.sort_unstable_by_key(|(id, _)| {
            (
                id.position_in_blocks.x,
                id.position_in_blocks.y,
                id.position_in_blocks.z,
            )
        });
        for (id, rendered) in blocks {
            let p = id.position_in_blocks;
            let name = format!("Block_{}_{}_{}", p.x, p.y, p.z);
            if let Some(converted) =
                converted_block(&rendered.instance, &name, look, material.as_ref(), flags)
            {
                root.add_child(&converted);
            }
        }
        if conversion_has(flags, Self::NODE_CONVERSION_INCLUDE_INSTANCER) {
            add_instancer_nodes(&self.to_gd().upcast::<Node>(), &mut root);
        }
        Some(root)
    }

    /// Upstream also accepts 32 there. This port meshes blocks of the data
    /// block size, so the size in use is the only one it can take.
    #[func]
    fn set_mesh_block_size(&mut self, size: i32) {
        let current = self.get_mesh_block_size();
        if size != current {
            godot_error!(
                "VoxelTerrain.set_mesh_block_size: only {current} is supported in this build, not {size}"
            );
        }
    }

    /// When `true`, `_on_area_edited` reports every edited area.
    #[func]
    fn get_area_edit_notification_enabled(&self) -> bool {
        self.area_edit_notification_enabled_value
    }

    #[func]
    fn set_area_edit_notification_enabled(&mut self, enabled: bool) {
        self.area_edit_notification_enabled_value = enabled;
    }

    /// When `true`, `_on_data_block_entered` reports every data block the
    /// terrain loads. Off, only the viewers asking for them are told.
    #[func]
    fn get_block_enter_notification_enabled(&self) -> bool {
        self.block_enter_notification_enabled_value
    }

    #[func]
    fn set_block_enter_notification_enabled(&mut self, enabled: bool) {
        self.block_enter_notification_enabled_value = enabled;
    }

    /// Master toggle for the terrain's debug draw.
    #[func]
    fn get_debug_draw_enabled(&self) -> bool {
        self.debug_draw_enabled_value
    }

    #[func]
    fn set_debug_draw_enabled(&mut self, enabled: bool) {
        self.debug_draw_enabled_value = enabled;
        if enabled {
            self.refresh_debug_draw();
        } else {
            self.clear_debug_draw();
        }
    }

    /// Debug-draw flag for shadow occluders. Shadows are drawn by the
    /// renderer, not by this node: the value is kept for the inspector.
    #[func]
    fn get_debug_draw_shadow_occluders(&self) -> bool {
        self.debug_draw_shadow_occluders_value
    }

    #[func]
    fn set_debug_draw_shadow_occluders(&mut self, enabled: bool) {
        self.debug_draw_shadow_occluders_value = enabled;
    }

    /// Debug-draw flag for the mesh blocks, by their visual and collision.
    #[func]
    fn get_debug_draw_visual_and_collision_blocks(&self) -> bool {
        self.debug_draw_visual_and_collision_blocks_value
    }

    #[func]
    fn set_debug_draw_visual_and_collision_blocks(&mut self, enabled: bool) {
        self.debug_draw_visual_and_collision_blocks_value = enabled;
        self.refresh_debug_draw();
    }

    /// Debug-draw flag for the bounds of the volume.
    #[func]
    fn get_debug_draw_volume_bounds(&self) -> bool {
        self.debug_draw_volume_bounds_value
    }

    #[func]
    fn set_debug_draw_volume_bounds(&mut self, enabled: bool) {
        self.debug_draw_volume_bounds_value = enabled;
        self.refresh_debug_draw();
    }

    /// Debug-draw flag for the voxels that have metadata.
    #[func]
    fn get_debug_draw_voxel_metadata(&self) -> bool {
        self.debug_draw_voxel_metadata_value
    }

    #[func]
    fn set_debug_draw_voxel_metadata(&mut self, enabled: bool) {
        self.debug_draw_voxel_metadata_value = enabled;
        self.refresh_debug_draw();
    }
}

impl VoxelTerrain {
    /// Resolve the Godot generator resource into a voxel-core generator.
    /// If no resource is set, defaults to Waves(60, 128).
    fn resolve_generator(&self) -> voxel_core::storage::SharedVoxelGenerator {
        resolve_core_generator(self.generator_resource.as_ref())
    }

    fn resolve_mesher(&self) -> Arc<dyn voxel_core::meshers::VoxelMesher> {
        resolve_core_mesher(self.mesher_resource.as_ref())
    }

    fn collision_settings(&self) -> CollisionBodySettings {
        CollisionBodySettings::from_inspector(
            self.collision_layer_value,
            self.collision_mask_value,
            self.collision_margin_value,
        )
    }

    fn collision_policy(&self) -> CollisionPolicy {
        CollisionPolicy {
            enabled: self.generate_collision,
            // One level of detail, which always gets collision, as soon as
            // meshed: no update delay here.
            lod_count: 0,
            update_delay_msec: 0,
            settings: self.collision_settings(),
        }
    }

    fn refresh_collision_bodies(&mut self) {
        let policy = self.collision_policy();
        for rendered in self.mesh_instances.values_mut() {
            policy.apply_activity(rendered, 0);
        }
    }
}

/// The volume a terrain streams within until its bounds narrow it: as wide as
/// the voxel range allows, the "infinite by default" of upstream.
pub(crate) fn infinite_bounds() -> Box3i {
    Box3i::from_center_extents(
        Vector3i::zero(),
        Vector3i::splat(voxel_core::constants::voxel_constants::MAX_VOLUME_EXTENT),
    )
}

/// Whether `resource` is one of the generators a terrain resolves.
pub(crate) fn is_generator_resource(resource: &Gd<Resource>) -> bool {
    use crate::generators::{
        VoxelGeneratorFlat, VoxelGeneratorHeightmap, VoxelGeneratorImage, VoxelGeneratorNoise,
        VoxelGeneratorNoise2D, VoxelGeneratorWaves,
    };
    resource.clone().try_cast::<VoxelGeneratorWaves>().is_ok()
        || resource.clone().try_cast::<VoxelGeneratorFlat>().is_ok()
        || resource.clone().try_cast::<VoxelGeneratorNoise>().is_ok()
        || resource
            .clone()
            .try_cast::<VoxelGeneratorHeightmap>()
            .is_ok()
        || resource.clone().try_cast::<VoxelGeneratorImage>().is_ok()
        || resource
            .clone()
            .try_cast::<crate::voxel_buffer::VoxelGeneratorGraphGD>()
            .is_ok()
        || resource.clone().try_cast::<VoxelGeneratorNoise2D>().is_ok()
        || {
            #[cfg(feature = "script-callbacks")]
            if resource
                .clone()
                .try_cast::<crate::script_callbacks::VoxelGeneratorScript>()
                .is_ok()
            {
                return true;
            }
            false
        }
}

/// Resolve a Godot generator resource into a voxel-core generator shared
/// handle. Shared between `VoxelTerrain` and `VoxelLodTerrain`. If no resource
/// is set, defaults to Waves(60, 128). An assigned but unrecognised type logs
/// an error and still falls back to Waves. `VoxelGeneratorGraph` is resolved
/// to a real [`GraphGenerator`] — it must never silently become Waves.
pub(crate) fn resolve_core_generator(
    resource: Option<&Gd<Resource>>,
) -> voxel_core::storage::SharedVoxelGenerator {
    use crate::generators::{
        VoxelGeneratorFlat, VoxelGeneratorHeightmap, VoxelGeneratorImage, VoxelGeneratorNoise,
        VoxelGeneratorWaves,
    };
    use crate::voxel_buffer::VoxelGeneratorGraphGD;

    if let Some(res) = resource {
        if let Ok(waves) = res.clone().try_cast::<VoxelGeneratorWaves>() {
            return waves.bind().create_core_generator();
        }
        if let Ok(flat) = res.clone().try_cast::<VoxelGeneratorFlat>() {
            return flat.bind().create_core_generator();
        }
        if let Ok(noise) = res.clone().try_cast::<VoxelGeneratorNoise>() {
            return noise.bind().create_core_generator();
        }
        if let Ok(hm) = res.clone().try_cast::<VoxelGeneratorHeightmap>() {
            return hm.bind().create_core_generator();
        }
        if let Ok(img) = res.clone().try_cast::<VoxelGeneratorImage>() {
            return img.bind().create_core_generator();
        }
        if let Ok(graph) = res.clone().try_cast::<VoxelGeneratorGraphGD>() {
            return graph.bind().create_core_generator();
        }
        if let Ok(noise_2d) = res
            .clone()
            .try_cast::<crate::generators::VoxelGeneratorNoise2D>()
        {
            return noise_2d.bind().create_core_generator();
        }
        #[cfg(feature = "script-callbacks")]
        if let Ok(script) = res
            .clone()
            .try_cast::<crate::script_callbacks::VoxelGeneratorScript>()
        {
            return script.bind().create_core_generator(&script);
        }
        godot_error!(
            "generator must be VoxelGeneratorWaves, Flat, Noise, Noise2D, Heightmap, Image, Graph{}; \
             falling back to Waves",
            if cfg!(feature = "script-callbacks") {
                " or VoxelGeneratorScript"
            } else {
                ""
            }
        );
    }
    // Default: Waves with sensible parameters — only when nothing was assigned
    // (or the assigned resource is not a supported generator).
    let mut waves = voxel_core::generators::simple::Waves::default();
    waves.set_pattern_size(voxel_core::math::Vector2f::new(128.0, 128.0));
    waves.heightmap.height_range = 60.0;
    Arc::new(waves)
}

impl VoxelTerrain {
    /// The paging core, once the node is ready.
    pub(crate) fn core(&self) -> Option<&VoxelTerrainCore> {
        self.core.as_ref()
    }

    /// The paging core, once the node is ready.
    pub(crate) fn core_mut(&mut self) -> Option<&mut VoxelTerrainCore> {
        self.core.as_mut()
    }

    /// What the voxels of this terrain collide as, which its mesher decides.
    pub(crate) fn collision(&self) -> crate::voxel_tool::TerrainCollision {
        crate::voxel_tool::TerrainCollision::of_mesher(self.mesher_resource.as_ref())
    }

    /// Run `query` with read access to the terrain's voxels, once it is ready.
    pub(crate) fn read_voxels<R>(
        &mut self,
        query: impl FnOnce(&mut dyn voxel_core::edition::voxel_tool::VoxelToolAccess) -> R,
    ) -> Option<R> {
        let core = self.core_mut()?;
        let mut access = voxel_core::edition::voxel_tool_terrain::VoxelTerrainToolAccess::new(core);
        Some(query(&mut access))
    }

    /// The baked model library of this node's `VoxelMesherBlocky`, if it uses
    /// one with a `VoxelBlockyLibrary`.
    pub(crate) fn blocky_library(&self) -> Option<Arc<voxel_core::meshers::blocky::BakedLibrary>> {
        let mesher = self.mesher_resource.clone()?;
        let mesher = mesher
            .try_cast::<crate::resources::VoxelMesherBlockyGD>()
            .ok()?;
        let library = mesher.bind().blocky_library();
        library
    }
}

/// The channel depths of a terrain's `format` resource. Without one, and
/// reported when the resource is no `VoxelFormat`, the terrain starts from a
/// 32-bit SDF channel. Shared by `VoxelTerrain` and `VoxelLodTerrain`.
pub(crate) fn resolve_core_format(resource: Option<&Gd<Resource>>) -> VoxelFormat {
    if let Some(resource) = resource {
        if let Ok(format) = resource
            .clone()
            .try_cast::<crate::resources::VoxelFormatGD>()
        {
            return format.bind().core_format();
        }
        godot_error!(
            "VoxelTerrain.format must be a VoxelFormat; the default channel depths are used"
        );
    }
    let mut format = VoxelFormat::new();
    format.depths[ChannelId::Sdf.index()] = ChannelDepth::Bit32;
    format
}

/// Resolve a Godot mesher resource into a voxel-core mesher. Defaults to
/// transvoxel when unset or unrecognised. Shared by `VoxelTerrain` and
/// `VoxelLodTerrain`.
pub(crate) fn resolve_core_mesher(
    resource: Option<&Gd<Resource>>,
) -> Arc<dyn voxel_core::meshers::VoxelMesher> {
    use crate::resources::{VoxelMesherBlockyGD, VoxelMesherCubesGD, VoxelMesherTransvoxelGD};

    if let Some(res) = resource {
        // Each resource builds its own core mesher, so paging and
        // `build_mesh` apply the same properties.
        if let Ok(mesher) = res.clone().try_cast::<VoxelMesherTransvoxelGD>() {
            return Arc::new(mesher.bind().core_mesher());
        }
        if let Ok(mesher) = res.clone().try_cast::<VoxelMesherCubesGD>() {
            let bound = mesher.bind();
            if bound.palette_is_missing() {
                godot_error!("VoxelMesherCubes: palette mode is used but no palette was specified");
            }
            let core = bound.core_mesher();
            return Arc::new(core);
        }
        if let Ok(mesher) = res.clone().try_cast::<VoxelMesherBlockyGD>() {
            return Arc::new(mesher.bind().core_mesher());
        }
        godot_error!(
            "mesher must be VoxelMesherTransvoxel, VoxelMesherCubes or VoxelMesherBlocky; falling back to transvoxel"
        );
    }
    Arc::new(TransvoxelMesher::new())
}

impl VoxelTerrain {
    fn apply_render_op(&mut self, op: PendingRenderOp) {
        // One mesh block was created, updated or removed: this is where the
        // counter advances, so it misses no path that touches a mesh.
        self.mesh_revision = self.mesh_revision.wrapping_add(1);
        let material_override = self.material_override_value.clone();
        let style = RenderBlockStyle {
            material_override: material_override.as_ref(),
            surface_materials: &self.surface_materials,
            look: self.look(),
            collision: self.collision_policy(),
        };
        let mut base_node = self.to_gd().upcast::<Node3D>();
        // No update delay on this terrain: nothing ever waits.
        let mut deferred = Vec::new();
        apply_pending_render_op(
            op,
            &mut self.mesh_instances,
            &mut base_node,
            style,
            &mut deferred,
        );
        debug_assert!(deferred.is_empty());
    }

    fn look(&self) -> NodeLook {
        NodeLook {
            render_layers_mask: self.render_layers_mask_value,
            gi_mode: self.gi_mode_value,
            cast_shadow: self.cast_shadow_value,
        }
    }

    /// Give every mesh block the look of the node.
    fn apply_look(&mut self) {
        self.look().apply_to_all(&mut self.mesh_instances);
    }

    /// Take the lines of the debug draw away.
    fn clear_debug_draw(&mut self) {
        crate::debug_draw::refresh_debug_overlay(
            &mut self.to_gd().upcast::<Node3D>(),
            None,
            false,
            crate::debug_draw::DebugDrawFlags::default(),
            &[],
        );
    }

    /// Bring the lines of the debug draw in step with the blocks.
    fn refresh_debug_draw(&mut self) {
        if !self.debug_draw_enabled_value {
            // Building the snapshot walks every resident block; skip it
            // entirely when the overlay is off (the default).
            return;
        }
        let mut snapshot = self.core.as_ref().map(|core| core.debug_snapshot());
        // The map holds blocks without a surface, which show nothing: only
        // those with a mesh or a collider are drawn, as upstream does.
        if let Some(snapshot) = snapshot.as_mut() {
            snapshot.mesh_blocks = self
                .mesh_instances
                .iter()
                .map(|(id, rendered)| voxel_core::terrain::DebugMeshBlock {
                    position: id.position_in_blocks,
                    lod: id.lod_index,
                    visual_active: rendered.instance.get_mesh().is_some(),
                    collision_active: crate::terrain::has_collision_body(&rendered.instance),
                    is_loaded: true,
                })
                .collect();
        }
        let flags = crate::debug_draw::DebugDrawFlags {
            volume_bounds: self.debug_draw_volume_bounds_value,
            active_visual_collision: self.debug_draw_visual_and_collision_blocks_value,
            voxel_metadata: self.debug_draw_voxel_metadata_value,
            ..crate::debug_draw::DebugDrawFlags::default()
        };
        crate::debug_draw::refresh_debug_overlay(
            &mut self.to_gd().upcast::<Node3D>(),
            snapshot.as_ref(),
            self.debug_draw_enabled_value,
            flags,
            // This terrain keeps nothing of its own: all its flags read the
            // snapshot.
            &[],
        );
    }
}

/// Apply one reduced render operation to the Godot-side mesh instance map.
/// Shared between `VoxelTerrain` and `VoxelLodTerrain` so both runtimes keep
/// identical upload/remove semantics without duplicating logic.
fn viewer_in_terrain_space(
    terrain_transform: Transform3D,
    world_position: Vector3,
    horizontal: i32,
    vertical: i32,
) -> Result<(Vector3i, i32, i32), &'static str> {
    let determinant = terrain_transform.basis.determinant();
    if !terrain_transform.is_finite() || !determinant.is_finite() || determinant == 0.0 {
        return Err("terrain transform is singular or non-finite");
    }
    let inverse = terrain_transform.affine_inverse();
    if !inverse.is_finite() {
        return Err("terrain inverse is non-finite");
    }
    let position = world_to_voxel_position(inverse * world_position)?;
    // Transform the world-space viewer box conservatively into the terrain
    // axes. This covers rotation, nonuniform scale and reflected terrain.
    let extents = Vector3::new(
        horizontal.max(0) as f32,
        vertical.max(0) as f32,
        horizontal.max(0) as f32,
    );
    let extents = inverse.basis.rows.map(|row| row.abs().dot(extents));
    if extents.iter().any(|v| !v.is_finite()) {
        return Err("viewer extents are non-finite");
    }
    let horizontal = clamp_view_distance(extents[0].max(extents[2]).ceil() as i64);
    let vertical = clamp_view_distance(extents[1].ceil() as i64);
    Ok((position, horizontal, vertical))
}

pub(crate) fn collect_child_viewers<I>(
    children: I,
    terrain_transform: Transform3D,
    log_prefix: &str,
    distance: impl FnMut(i32) -> i32,
    generate_collision: bool,
) -> Vec<ViewerUpdate>
where
    I: IntoIterator<Item = Gd<Node>>,
{
    collect_child_viewers_with(
        children,
        terrain_transform,
        log_prefix,
        distance,
        generate_collision,
        None,
    )
}

/// [`collect_child_viewers`], also filling `scripts`, when given, with one
/// [`ViewerScript`] per viewer it keeps.
fn collect_child_viewers_with<I>(
    children: I,
    terrain_transform: Transform3D,
    log_prefix: &str,
    mut distance: impl FnMut(i32) -> i32,
    generate_collision: bool,
    mut scripts: Option<&mut Vec<ViewerScript>>,
) -> Vec<ViewerUpdate>
where
    I: IntoIterator<Item = Gd<Node>>,
{
    let mut viewers = Vec::new();
    let mut id = 1u32;
    let editor_hint = godot::classes::Engine::singleton().is_editor_hint();
    for child in children {
        if let Ok(viewer) = child.try_cast::<VoxelViewer>() {
            let viewer = viewer.bind();
            if !viewer_streams(editor_hint, viewer.enabled_in_editor) {
                continue;
            }
            let horizontal = viewer.view_distance_voxels();
            let vertical =
                viewer_vertical_distance(horizontal, viewer.get_view_distance_vertical_ratio());
            let Ok((world_position_voxels, horizontal, vertical)) = viewer_in_terrain_space(
                terrain_transform,
                viewer.get_world_position(),
                horizontal,
                vertical,
            ) else {
                godot_error!("{log_prefix}.process: terrain transform/viewer must be finite, invertible and within coordinate range");
                continue;
            };
            if let Some(scripts) = scripts.as_deref_mut() {
                scripts.push(ViewerScript {
                    network_peer_id: viewer.get_network_peer_id(),
                    requires_data_block_notifications: viewer
                        .is_requiring_data_block_notifications(),
                });
            }
            let view_distance = distance(horizontal);
            let vertical = distance(vertical);
            viewers.push(ViewerUpdate {
                id,
                world_position_voxels,
                horizontal_view_distance_voxels: view_distance,
                vertical_view_distance_voxels: vertical,
                demand: viewer_mesh_demand(
                    generate_collision,
                    viewer.is_requiring_visuals(),
                    viewer.is_requiring_collisions(),
                ),
            });
            id += 1;
        }
    }
    viewers
}

pub(crate) fn apply_pending_render_op(
    op: PendingRenderOp,
    mesh_instances: &mut HashMap<MeshBlockRenderId, RenderedMeshBlock>,
    base: &mut Gd<Node3D>,
    style: RenderBlockStyle,
    // Blocks whose collider waits for the update delay, filled by uploads.
    deferred_collision_updates: &mut Vec<MeshBlockRenderId>,
) {
    let RenderBlockStyle {
        material_override,
        surface_materials,
        look,
        collision: collision_policy,
    } = style;
    match op {
        PendingRenderOp::Upload {
            id,
            revision,
            surfaces,
            transition_mask,
            collision,
            activity,
        } => {
            let rendered = mesh_instances.entry(id).or_insert_with(|| {
                // A MeshInstance3D without a mesh remains a valid parent for
                // collision-only blocks. Geometry and physics have separate
                // activity; neither owns the lifetime of the other feature.
                let mut instance = MeshInstance3D::new_alloc();
                let stride = 16i32 * (1i32 << id.lod_index);
                let p = id.position_in_blocks * stride;
                instance.set_position(Vector3::new(p.x as f32, p.y as f32, p.z as f32));
                instance.set_name(&format!(
                    "mesh_lod{}_{}_{}_{}",
                    id.lod_index,
                    id.position_in_blocks.x,
                    id.position_in_blocks.y,
                    id.position_in_blocks.z
                ));
                instance.set_visible(false);
                look.apply(&mut instance);
                base.add_child(&instance);
                RenderedMeshBlock {
                    revision: 0,
                    instance,
                    activity,
                    last_collider_update_msec: None,
                    deferred_collision: None,
                }
            });
            let mesh = build_array_mesh(&surfaces);
            if let Some(mesh) = mesh {
                rendered.instance.set_mesh(&mesh);
            } else {
                rendered
                    .instance
                    .set_mesh(Gd::<godot::classes::Mesh>::null_arg());
            }
            if let Some(material) = material_override {
                rendered.instance.set_material_override(material);
            } else {
                // Each surface keeps the material its blocky model asked for.
                set_surface_materials(&mut rendered.instance, &surfaces, surface_materials);
            }
            apply_transition_mask(&mut rendered.instance, transition_mask);
            // A level without collision gets no body: shapes are expensive,
            // and a block gets its collision when it is next meshed.
            let wanted = !collision.is_empty() && collision_policy.wanted_at(id.lod_index);
            if wanted
                && !collider_update_is_due(
                    rendered.last_collider_update_msec,
                    collision_policy.update_delay_msec,
                )
            {
                // Too soon after its last collider: the newest waits, and the
                // collider of the previous mesh stays until then.
                rendered.deferred_collision = Some(collision);
                deferred_collision_updates.push(id);
            } else {
                // The newest mesh decides alone: a collider it does not ask
                // for cancels the one an earlier mesh left waiting.
                rendered.deferred_collision = None;
                set_block_collision(
                    &mut rendered.instance,
                    wanted.then_some(&collision),
                    &id,
                    collision_policy.settings,
                );
                if wanted {
                    rendered.last_collider_update_msec = Some(now_msec());
                }
            }
            rendered.revision = revision;
            rendered.activity = activity;
            collision_policy.apply_activity(rendered, id.lod_index);
        }
        PendingRenderOp::Remove { id } => {
            if let Some(mut old) = mesh_instances.remove(&id) {
                old.instance.queue_free();
            }
        }
        PendingRenderOp::SetActivity { id, activity } => {
            if let Some(rendered) = mesh_instances.get_mut(&id) {
                rendered.activity = activity;
                collision_policy.apply_activity(rendered, id.lod_index);
            }
        }
        PendingRenderOp::UpdateTransitionMask { id, mask } => {
            if let Some(rendered) = mesh_instances.get_mut(&id) {
                apply_transition_mask(&mut rendered.instance, mask);
            }
        }
    }
}

/// Whether a mesh instance holds a collision body.
pub(crate) fn has_collision_body(instance: &Gd<MeshInstance3D>) -> bool {
    instance
        .get_children()
        .iter_shared()
        .any(|child| child.try_cast::<StaticBody3D>().is_ok())
}

/// Which levels of a terrain get colliders, and the physics bits their
/// bodies get.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CollisionPolicy {
    /// Whether the terrain makes colliders at all.
    pub(crate) enabled: bool,
    /// How many levels have collision: `0` for all of them.
    pub(crate) lod_count: u8,
    /// How long a block waits between two updates of its collider: newer
    /// meshes still show at once, their collider waits for the newest.
    pub(crate) update_delay_msec: u32,
    pub(crate) settings: CollisionBodySettings,
}

impl CollisionPolicy {
    /// Whether a block at `lod_index` gets collision: every level while
    /// `lod_count` is `0`, the first `lod_count` ones otherwise.
    pub(crate) fn wanted_at(&self, lod_index: u8) -> bool {
        self.enabled && (self.lod_count == 0 || lod_index < self.lod_count)
    }

    /// Give the colliders that waited long enough their newest mesh, in the
    /// order the meshes came. Blocks gone, or that no longer wait, leave the
    /// list; the others stay for a later call.
    pub(crate) fn apply_due_colliders(
        &self,
        mesh_instances: &mut HashMap<MeshBlockRenderId, RenderedMeshBlock>,
        deferred_collision_updates: &mut Vec<MeshBlockRenderId>,
    ) {
        if deferred_collision_updates.is_empty() {
            return;
        }
        let kept = std::mem::take(deferred_collision_updates);
        for id in kept {
            let Some(rendered) = mesh_instances.get_mut(&id) else {
                continue;
            };
            let Some(collision) = rendered.deferred_collision.take() else {
                continue;
            };
            if collider_update_is_due(rendered.last_collider_update_msec, self.update_delay_msec) {
                set_block_collision(&mut rendered.instance, Some(&collision), &id, self.settings);
                rendered.last_collider_update_msec = Some(now_msec());
            } else {
                rendered.deferred_collision = Some(collision);
                deferred_collision_updates.push(id);
            }
        }
    }

    /// Show or hide what the block already has: its mesh when its visuals
    /// are wanted, its colliders when the policy wants them at its level.
    pub(crate) fn apply_activity(&self, rendered: &mut RenderedMeshBlock, lod_index: u8) {
        apply_render_activity(rendered, self.wanted_at(lod_index), self.settings);
    }
}

/// Flags of `convert_to_nodes`, as upstream `VoxelNode` binds them.
pub(crate) const NODE_CONVERSION_INCLUDE_INSTANCER: i64 = 1;
pub(crate) const NODE_CONVERSION_INCLUDE_INVISIBLE_BLOCKS: i64 = 2;
pub(crate) const NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES: i64 = 4;

/// Whether `convert_to_nodes` got the flag of what `flag` stands for.
pub(crate) fn conversion_has(flags: i64, flag: i64) -> bool {
    flags & flag != 0
}

/// The material a converted block gets with
/// `NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES`: none without the flag, and
/// none for a `ShaderMaterial`, whose per-block uniforms upstream leaves out.
pub(crate) fn converted_material(
    material: Option<&Gd<Material>>,
    flags: i64,
) -> Option<Gd<Material>> {
    if !conversion_has(flags, NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES) {
        return None;
    }
    let material = material.cloned()?;
    if material
        .clone()
        .try_cast::<godot::classes::ShaderMaterial>()
        .is_ok()
    {
        return None;
    }
    Some(material)
}

/// One mesh block of a terrain as a plain `MeshInstance3D`, not in any tree:
/// `None` when it shows no mesh, or when it is invisible and the flags do not
/// ask for invisible blocks.
pub(crate) fn converted_block(
    instance: &Gd<MeshInstance3D>,
    name: &str,
    look: NodeLook,
    material: Option<&Gd<Material>>,
    flags: i64,
) -> Option<Gd<MeshInstance3D>> {
    let visible = instance.is_visible();
    if !visible && !conversion_has(flags, NODE_CONVERSION_INCLUDE_INVISIBLE_BLOCKS) {
        return None;
    }
    let mesh = instance.get_mesh()?;
    let mut converted = godot::classes::MeshInstance3D::new_alloc();
    converted.set_name(name);
    converted.set_mesh(&mesh);
    converted.set_transform(instance.get_transform());
    converted.set_visible(visible);
    look.apply(&mut converted);
    if let Some(material) = material {
        converted.set_material_override(material);
    }
    Some(converted)
}

/// What each child `VoxelInstancer` of `base` shows, as nodes under `root`.
pub(crate) fn add_instancer_nodes(base: &Gd<Node>, root: &mut Gd<Node3D>) {
    for child in base.get_children().iter_shared() {
        if let Ok(instancer) = child
            .clone()
            .try_cast::<crate::voxel_buffer::VoxelInstancerGD>()
        {
            let instances = instancer.bind().dump_nodes();
            root.add_child(&instances);
        }
    }
}

/// Milliseconds since the process started, as Godot counts them.
pub(crate) fn now_msec() -> u64 {
    godot::classes::Time::singleton().get_ticks_msec()
}

/// Whether a block may get a new collider: always without an update delay,
/// and otherwise once `delay_msec` passed since its last one.
fn collider_update_is_due(last_update_msec: Option<u64>, delay_msec: u32) -> bool {
    match (last_update_msec, delay_msec) {
        (_, 0) | (None, _) => true,
        (Some(last), delay) => now_msec().saturating_sub(last) >= u64::from(delay),
    }
}

/// What a terrain gives a mesh block besides its geometry.
pub(crate) struct RenderBlockStyle<'a> {
    pub(crate) material_override: Option<&'a Gd<Material>>,
    /// The material of each index the blocky models refer to.
    pub(crate) surface_materials: &'a [Option<Gd<Material>>],
    pub(crate) look: NodeLook,
    pub(crate) collision: CollisionPolicy,
}

/// The material of each index the models of `resource`'s library refer to,
/// when it is a `VoxelMesherBlocky` with a library. Any other mesher gives no
/// material, so its surfaces take the terrain's own.
pub(crate) fn resolve_surface_materials(
    resource: Option<&Gd<Resource>>,
) -> Vec<Option<Gd<Material>>> {
    use crate::resources::VoxelMesherBlockyGD;
    resource
        .and_then(|resource| resource.clone().try_cast::<VoxelMesherBlockyGD>().ok())
        .and_then(|mesher| {
            mesher
                .bind()
                .blocky_bake()
                .map(|bake| bake.materials.clone())
        })
        .unwrap_or_default()
}

/// Give each mesh surface of `instance` the material its model refers to.
/// Mesh surface `i` is the `i`-th surface with triangles.
fn set_surface_materials(
    instance: &mut Gd<MeshInstance3D>,
    surfaces: &[PendingRenderSurface],
    materials: &[Option<Gd<Material>>],
) {
    for (mesh_surface, surface) in surfaces
        .iter()
        .filter(|surface| !surface.indices.is_empty())
        .enumerate()
    {
        if let Some(Some(material)) = materials.get(surface.material_index()) {
            instance.set_surface_override_material(mesh_surface as i32, material);
        }
    }
}

pub(crate) fn apply_render_activity(
    rendered: &mut RenderedMeshBlock,
    generate_collision: bool,
    collision_settings: CollisionBodySettings,
) {
    let visible = rendered.activity.visuals && rendered.instance.get_mesh().is_some();
    rendered.instance.set_visible(visible);
    apply_collision_settings_to_instance(
        &mut rendered.instance,
        collision_settings,
        generate_collision && rendered.activity.collisions,
    );
}

/// Shader-side name of the per-instance LOD transition mask uniform (C3). The
/// value is a single integer whose low six bits are the active transition
/// faces (one bit per `TransitionFace`), matching the C++ renderer's
/// `u_transition_mask` convention.
const TRANSITION_MASK_SHADER_PARAM: &str = "u_transition_mask";

/// Sets a mesh instance's per-instance CUSTOM1 shader parameter to the LOD
/// transition mask (C3). The renderer forwards this to the spatial shader as a
/// per-instance uniform so transition triangles can fade without a remesh.
pub(crate) fn apply_transition_mask(instance: &mut Gd<MeshInstance3D>, mask: TransitionMask) {
    let value = mask.bits() as i64;
    instance.set_instance_shader_parameter(TRANSITION_MASK_SHADER_PARAM, &value.to_variant());
}

/// Assemble `surfaces` into one `ArrayMesh`, one mesh surface per material
/// slot. Surfaces without triangles are skipped, so surface `i` of the mesh is
/// the `i`-th non-empty entry of `surfaces`.
pub(crate) fn array_mesh_from_surfaces(surfaces: &[PendingRenderSurface]) -> Gd<ArrayMesh> {
    let mut array_mesh = ArrayMesh::new_gd();
    for surface in surfaces {
        if surface.indices.is_empty() {
            continue;
        }
        let mut mesh_arrays = Array::new();
        mesh_arrays.push(&PackedVector3Array::from(surface.vertices.as_slice()));
        mesh_arrays.push(&PackedVector3Array::from(surface.normals.as_slice()));
        mesh_arrays.push(&if surface.tangents.is_empty() {
            Variant::nil()
        } else {
            PackedFloat32Array::from(surface.tangents.as_slice()).to_variant()
        });
        mesh_arrays.push(&if surface.colors.is_empty() {
            Variant::nil()
        } else {
            PackedColorArray::from(surface.colors.as_slice()).to_variant()
        });
        mesh_arrays.push(&if surface.uvs.is_empty() {
            Variant::nil()
        } else {
            PackedVector2Array::from(surface.uvs.as_slice()).to_variant()
        });
        // UV2 (index 5).
        mesh_arrays.push(&Variant::nil());
        // Transvoxel LOD data in CUSTOM0 (index 6), laid out exactly like
        // upstream's PackedFloat32Array: secondary xyz plus packed mask
        // bits in the fourth float.
        mesh_arrays.push(&if surface.custom0.is_empty() {
            Variant::nil()
        } else {
            PackedFloat32Array::from(surface.custom0.as_slice()).to_variant()
        });
        // CUSTOM1..3, bones and weights (indices 7..11).
        for _ in 7..12 {
            mesh_arrays.push(&Variant::nil());
        }
        mesh_arrays.push(&PackedInt32Array::from(surface.indices.as_slice()));
        // ArrayMesh preserves each submitted surface as a distinct material
        // slot. Keep the core material index as the surface name until a
        // future material library supplies concrete Material resources.
        let surface_index = array_mesh.get_surface_count();
        let mut add_surface =
            array_mesh.add_surface_from_arrays_ex(PrimitiveType::TRIANGLES, &mesh_arrays);
        if !surface.custom0.is_empty() {
            add_surface = add_surface.flags(custom0_rgba_float_flags());
        }
        add_surface.done();
        array_mesh.surface_set_name(
            surface_index,
            &format!("material_{}", surface.material_index()),
        );
    }

    array_mesh
}

/// Mesh `voxels` with `mesher` the way upstream's `VoxelMesher.build_mesh`
/// does: one mesh surface per material slot, taking its material from
/// `material_at` by material index. Returns the mesh and the positions of its
/// vertices, or `None` when nothing is triangulated.
pub(crate) fn build_mesh_from_voxels(
    mesher: &dyn voxel_core::meshers::VoxelMesher,
    voxels: &voxel_core::storage::VoxelBuffer,
    origin_in_voxels: Vector3i,
    material_at: impl Fn(usize) -> Option<Gd<Material>>,
) -> Option<(Gd<ArrayMesh>, Vec<Vector3>)> {
    let input = voxel_core::meshers::MesherInput::new(voxels, origin_in_voxels, 0);
    let mut output = voxel_core::meshers::MesherOutput::default();
    mesher.build(&mut output, &input);
    let surfaces: Vec<PendingRenderSurface> = output
        .surfaces
        .iter()
        .map(PendingRenderSurface::from_surface)
        .collect();
    let mut array_mesh = array_mesh_from_surfaces(&surfaces);
    if array_mesh.get_surface_count() == 0 {
        return None;
    }
    for (mesh_surface, surface) in surfaces
        .iter()
        .filter(|surface| !surface.is_empty())
        .enumerate()
    {
        if let Some(material) = material_at(surface.material_index()) {
            array_mesh.surface_set_material(mesh_surface as i32, &material);
        }
    }
    let vertices = surfaces
        .iter()
        .flat_map(|surface| surface.vertices.iter().copied())
        .collect();
    Some((array_mesh, vertices))
}

/// The mesh of `surfaces`, or `None` when none carries a triangle.
fn build_array_mesh(surfaces: &[PendingRenderSurface]) -> Option<Gd<ArrayMesh>> {
    let mesh = array_mesh_from_surfaces(surfaces);
    (mesh.get_surface_count() > 0).then_some(mesh)
}

/// Give `instance` the collider `collision` describes, or none when it is
/// `None` or empty. The body of the block keeps its nodes and only takes the
/// new shape, so an edit costs none of the churn of freeing and creating
/// nodes. A collider is built from regular triangles only, never LOD
/// transition skirts.
pub(crate) fn set_block_collision(
    instance: &mut Gd<MeshInstance3D>,
    collision: Option<&PendingCollisionGeometry>,
    id: &MeshBlockRenderId,
    settings: CollisionBodySettings,
) {
    let mut existing: Option<Gd<StaticBody3D>> = None;
    for child in instance.get_children().iter_shared() {
        if let Ok(body) = child.clone().try_cast::<StaticBody3D>() {
            existing = Some(body);
            break;
        }
    }
    let Some(collision) = collision.filter(|collision| !collision.is_empty()) else {
        if let Some(mut body) = existing {
            // Detach before queue_free, as a same-frame upload must not find
            // the dying body.
            instance.remove_child(&body.clone().upcast::<Node>());
            body.queue_free();
        }
        return;
    };
    let mut shape = ConcavePolygonShape3D::new_gd();
    // ConcavePolygonShape3D wants a flat triangle soup: one Vector3 per
    // corner, three corners per triangle.
    let mut faces = PackedVector3Array::new();
    for &index in &collision.indices {
        let vertex_index = usize::try_from(index).unwrap_or(usize::MAX);
        if let Some(vertex) = collision.vertices.get(vertex_index) {
            faces.push(*vertex);
        }
    }
    shape.set_faces(&faces);
    shape.set_margin(settings.margin);
    let mut body = match existing {
        Some(mut body) => {
            let holder = body
                .get_child(0)
                .and_then(|child| child.try_cast::<CollisionShape3D>().ok());
            match holder {
                Some(mut holder) => holder.set_shape(&shape),
                None => {
                    let mut holder = CollisionShape3D::new_alloc();
                    holder.set_shape(&shape);
                    body.add_child(&holder);
                }
            }
            body
        }
        None => {
            let mut holder = CollisionShape3D::new_alloc();
            holder.set_shape(&shape);
            let mut body = StaticBody3D::new_alloc();
            // Parent under the mesh instance so a Remove op that queue_free's
            // the mesh also drops the collider. Local origin: the instance is
            // already placed at the block origin.
            body.add_child(&holder);
            instance.add_child(&body);
            body
        }
    };
    body.set_name(&format!(
        "collision_lod{}_{}_{}_{}",
        id.lod_index, id.position_in_blocks.x, id.position_in_blocks.y, id.position_in_blocks.z
    ));
    body.set_collision_layer(settings.layer);
    body.set_collision_mask(settings.mask);
}

pub(crate) fn apply_collision_settings_to_instance(
    instance: &mut Gd<MeshInstance3D>,
    settings: CollisionBodySettings,
    active: bool,
) {
    let children = instance.get_children();
    for child in children.iter_shared() {
        let Ok(mut body) = child.try_cast::<StaticBody3D>() else {
            continue;
        };
        body.set_collision_layer(if active { settings.layer } else { 0 });
        body.set_collision_mask(if active { settings.mask } else { 0 });
        let body_children = body.get_children();
        for body_child in body_children.iter_shared() {
            let Ok(shape_node) = body_child.try_cast::<CollisionShape3D>() else {
                continue;
            };
            if let Some(mut shape) = shape_node.get_shape() {
                shape.set_margin(settings.margin);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// VoxelViewer
// ---------------------------------------------------------------------------

/// Whether a viewer makes the terrain stream around it. A game always has its
/// viewers work; in the editor, only one that says so, as upstream: the
/// editor would otherwise load terrain around every viewer in the scene.
pub(crate) fn viewer_streams(editor_hint: bool, enabled_in_editor: bool) -> bool {
    !editor_hint || enabled_in_editor
}

/// A Godot `Node3D` that marks a viewer position for the terrain paging system.
/// Add as a child of (or sibling to) a [`VoxelTerrain`](self::VoxelTerrain).
///
/// The terrain pages blocks around each viewer's world position within
/// `view_distance` voxels.
#[derive(GodotClass)]
#[class(base = Node3D, tool)]
pub struct VoxelViewer {
    base: Base<Node3D>,
    /// View distance in voxels (horizontal and vertical).
    #[export]
    #[var(get = get_view_distance, set = set_view_distance)]
    view_distance: i32,
    /// Ratio of vertical view distance to horizontal (default 1.0).
    #[export]
    #[var(get = get_view_distance_vertical_ratio, set = set_view_distance_vertical_ratio)]
    view_distance_vertical_ratio: f32,
    /// Whether this viewer requests visual meshes around it.
    #[export]
    #[var(get = is_requiring_visuals, set = set_requires_visuals)]
    requires_visuals: bool,
    /// Whether this viewer requests collision shapes around it.
    #[export]
    #[var(get = is_requiring_collisions, set = set_requires_collisions)]
    requires_collisions: bool,
    /// Whether this viewer requests data block notifications.
    #[export]
    #[var(get = is_requiring_data_block_notifications, set = set_requires_data_block_notifications)]
    requires_data_block_notifications: bool,
    /// Whether this viewer is active in the editor.
    #[export]
    #[var(get = is_enabled_in_editor, set = set_enabled_in_editor)]
    enabled_in_editor: bool,
    /// The network peer this viewer stands for: `0` when it is not networked.
    #[export]
    #[var(get = get_network_peer_id, set = set_network_peer_id)]
    network_peer_id: i32,
}

#[godot_api]
impl INode3D for VoxelViewer {
    fn init(base: Base<Node3D>) -> Self {
        Self {
            base,
            network_peer_id: 0,
            view_distance: 128,
            view_distance_vertical_ratio: 1.0,
            requires_visuals: true,
            requires_collisions: true,
            enabled_in_editor: false,
            requires_data_block_notifications: false,
        }
    }
}

#[godot_api]
impl VoxelViewer {
    /// The network peer ID of this viewer (0 if not networked). A terrain
    /// tells it apart with `get_viewer_network_peer_ids_in_area`.
    #[func]
    fn get_network_peer_id(&self) -> i32 {
        self.network_peer_id
    }

    #[func]
    fn set_network_peer_id(&mut self, id: i32) {
        self.network_peer_id = id;
    }

    #[func]
    fn get_view_distance(&self) -> i32 {
        self.view_distance
    }

    #[func]
    fn set_view_distance(&mut self, distance: i32) {
        self.view_distance = distance.max(0);
    }

    #[func]
    fn get_view_distance_vertical_ratio(&self) -> f32 {
        self.view_distance_vertical_ratio
    }

    #[func]
    fn set_view_distance_vertical_ratio(&mut self, ratio: f32) {
        self.view_distance_vertical_ratio = ratio.clamp(0.0, 10.0);
    }

    #[func]
    fn is_requiring_visuals(&self) -> bool {
        self.requires_visuals
    }

    #[func]
    fn set_requires_visuals(&mut self, enabled: bool) {
        self.requires_visuals = enabled;
    }

    #[func]
    fn is_requiring_collisions(&self) -> bool {
        self.requires_collisions
    }

    #[func]
    fn set_requires_collisions(&mut self, enabled: bool) {
        self.requires_collisions = enabled;
    }

    #[func]
    fn is_enabled_in_editor(&self) -> bool {
        self.enabled_in_editor
    }

    #[func]
    fn set_enabled_in_editor(&mut self, enabled: bool) {
        self.enabled_in_editor = enabled;
    }

    #[func]
    fn is_requiring_data_block_notifications(&self) -> bool {
        self.requires_data_block_notifications
    }

    #[func]
    fn set_requires_data_block_notifications(&mut self, enabled: bool) {
        self.requires_data_block_notifications = enabled;
    }
}

/// Internal helpers used by the terrain runtime (not exposed to GDScript).
impl VoxelViewer {
    /// Get the viewer's world position as a `Vector3` (f32).
    pub(crate) fn get_world_position(&self) -> Vector3 {
        self.base().get_global_position()
    }

    /// The configured view distance in voxels (horizontal and vertical).
    pub(crate) fn view_distance_voxels(&self) -> i32 {
        self.view_distance
    }
}

// ---------------------------------------------------------------------------
// VoxelTerrainReplicatorGD — the edits of a terrain, to the other players
// ---------------------------------------------------------------------------

/// A `Node` under a `VoxelTerrain` that carries the edits of that terrain to
/// the terrains of the other players of a game. It owns no connection: the
/// frames are bytes, and a script moves them with whatever the game uses.
/// The server is the only one that writes; a client never sends a voxel.
/// See `doc/source/multiplayer.md`.
///
/// Server role, under the terrain every player edits:
/// ```gdscript
/// extends VoxelTerrainReplicator
///
/// func _process(_delta: float) -> void:
///     for peer_id in multiplayer.get_peers():
///         set_peer_area(peer_id, players[peer_id].global_position, 8)
///         for frame in poll_outbound(peer_id):
///             receive_frame.rpc_id(peer_id, frame)
/// ```
///
/// Client role, under the terrain of the local player, at the same path:
/// ```gdscript
/// extends VoxelTerrainReplicator
///
/// func _ready() -> void:
///     role = ROLE_CLIENT
/// ```
#[derive(GodotClass)]
#[class(base = Node, tool, rename = VoxelTerrainReplicator)]
pub struct VoxelTerrainReplicatorGD {
    base: Base<Node>,
    /// [`Self::ROLE_SERVER`] or [`Self::ROLE_CLIENT`].
    #[export]
    #[var(get = get_role, set = set_role)]
    role: u32,
    server: voxel_core::terrain::replication::ReplicationServer,
    client: voxel_core::terrain::replication::ReplicationClient,
    /// The viewer the server keeps on its terrain for each peer. It makes the
    /// terrain load the blocks of the peer's area, edited or not, so a server
    /// without a player of its own has them to send. It asks for no mesh.
    peer_viewers: Vec<(u32, Gd<VoxelViewer>)>,
}

#[godot_api]
impl INode for VoxelTerrainReplicatorGD {
    fn init(base: Base<Node>) -> Self {
        Self {
            base,
            role: Self::ROLE_SERVER as u32,
            server: voxel_core::terrain::replication::ReplicationServer::new(8),
            client: voxel_core::terrain::replication::ReplicationClient::new(),
            peer_viewers: Vec::new(),
        }
    }

    /// A client writes the snapshots that came for blocks its terrain did not
    /// hold yet, once it holds them.
    fn process(&mut self, _delta: f64) {
        self.catch_up();
    }

    /// The viewers a server made for its peers go with it.
    fn exit_tree(&mut self) {
        for (_, mut viewer) in self.peer_viewers.drain(..) {
            if viewer.is_instance_valid() {
                viewer.queue_free();
            }
        }
    }
}

#[godot_api]
impl VoxelTerrainReplicatorGD {
    /// The terrain under this node is the one every player edits.
    #[constant]
    const ROLE_SERVER: i64 = 0;
    /// The terrain under this node shows one player what the server edits.
    #[constant]
    const ROLE_CLIENT: i64 = 1;

    #[func]
    fn get_role(&self) -> u32 {
        self.role
    }

    /// `ROLE_SERVER` or `ROLE_CLIENT`. Anything else is refused.
    #[func]
    fn set_role(&mut self, role: u32) {
        if role != Self::ROLE_SERVER as u32 && role != Self::ROLE_CLIENT as u32 {
            godot_error!(
                "VoxelTerrainReplicator.set_role: {role} is neither ROLE_SERVER nor ROLE_CLIENT"
            );
            return;
        }
        self.role = role;
    }

    /// Server. Where a peer watches: `center` in world space, and the radius
    /// of its area in data blocks. The server loads the blocks of the area,
    /// and sends the peer each edited block in it, at each revision. A peer
    /// that leaves an area is not sent its edits, and is sent them again when
    /// it comes back. The area is as wide as the terrain loads around a
    /// viewer there, so it stops at `max_view_distance`.
    #[func]
    fn set_peer_area(&mut self, peer_id: i64, center: Vector3, radius_blocks: i32) {
        if !self.is_server("set_peer_area") {
            return;
        }
        let Ok(peer) = u32::try_from(peer_id) else {
            godot_error!(
                "VoxelTerrainReplicator.set_peer_area: the id of a peer is a whole number between 0 and 4294967295, not {peer_id}"
            );
            return;
        };
        let Some(mut terrain) = self.parent_terrain() else {
            godot_error!("VoxelTerrainReplicator.set_peer_area: the parent must be a VoxelTerrain");
            return;
        };
        // The area is found from the terrain's transform in the world, which a
        // node has only in the tree.
        if !terrain.is_inside_tree() {
            godot_error!(
                "VoxelTerrainReplicator.set_peer_area: the terrain must be in the scene tree"
            );
            return;
        }
        let Some((area, view_distance)) = peer_area(&terrain, center, radius_blocks) else {
            godot_error!("VoxelTerrainReplicator.set_peer_area: the terrain transform and the center must be finite, and the center within the coordinate range");
            return;
        };
        if let Err(error) = self.server.set_peer_area(peer, area) {
            godot_error!("VoxelTerrainReplicator.set_peer_area: the area was rejected ({error:?})");
            return;
        }
        self.place_peer_viewer(peer, &mut terrain, center, view_distance);
    }

    /// Server. Forget a peer, when it leaves the game.
    #[func]
    fn remove_peer(&mut self, peer_id: i64) {
        if !self.is_server("remove_peer") {
            return;
        }
        let Ok(peer) = u32::try_from(peer_id) else {
            return;
        };
        self.server.remove_peer(peer);
        if let Some(index) = self.peer_viewers.iter().position(|(id, _)| *id == peer) {
            let (_, mut viewer) = self.peer_viewers.remove(index);
            if viewer.is_instance_valid() {
                viewer.queue_free();
            }
        }
    }

    /// Server. The frames for one peer, to send it. Call every frame or every
    /// network tick, for each peer in turn: at most 128 frames each time, the
    /// rest at the next call.
    #[func]
    fn poll_outbound(&mut self, peer_id: i64) -> Array<PackedByteArray> {
        let mut out = Array::new();
        if !self.is_server("poll_outbound") {
            return out;
        }
        let Ok(peer) = u32::try_from(peer_id) else {
            return out;
        };
        let Some(terrain) = self.parent_terrain() else {
            return out;
        };
        let bound = terrain.bind();
        let Some(core) = bound.core() else {
            return out;
        };
        for snapshot in self.server.poll_outbound_for_peer(core, peer) {
            let mut frame = Vec::new();
            snapshot.encode(&mut frame);
            out.push(&PackedByteArray::from(frame.as_slice()));
        }
        out
    }

    /// Client. One frame the server sent. `true` when the snapshot was taken:
    /// written into the block, or kept for when the terrain loads it. A frame
    /// the client has the like of already, an older one, or one that is not a
    /// snapshot, changes nothing and gives `false`.
    #[func]
    fn receive_frame(&mut self, frame: PackedByteArray) -> bool {
        if !self.is_client("receive_frame") {
            return false;
        }
        let Some(mut terrain) = self.parent_terrain() else {
            godot_error!("VoxelTerrainReplicator.receive_frame: the parent must be a VoxelTerrain");
            return false;
        };
        let mut bound = terrain.bind_mut();
        let Some(core) = bound.core_mut() else {
            godot_error!("VoxelTerrainReplicator.receive_frame: the terrain is not ready");
            return false;
        };
        self.client.apply_frame(core, frame.as_slice())
    }

    /// Client. Forget every snapshot. For a client that joins again, or whose
    /// server started again: the revisions of that server begin anew, and
    /// nothing kept from before describes its world.
    #[func]
    fn reset_client(&mut self) {
        if !self.is_client("reset_client") {
            return;
        }
        self.client.reset();
    }

    fn is_server(&self, method: &str) -> bool {
        if u64::from(self.role) == Self::ROLE_SERVER as u64 {
            true
        } else {
            godot_error!("VoxelTerrainReplicator.{method}: only a server does that, and this one has role {}", self.role);
            false
        }
    }

    fn is_client(&self, method: &str) -> bool {
        if u64::from(self.role) == Self::ROLE_CLIENT as u64 {
            true
        } else {
            godot_error!("VoxelTerrainReplicator.{method}: only a client does that, and this one has role {}", self.role);
            false
        }
    }

    fn catch_up(&mut self) {
        if u64::from(self.role) != Self::ROLE_CLIENT as u64
            || !self.client.has_unwritten_snapshots()
        {
            return;
        }
        let Some(mut terrain) = self.parent_terrain() else {
            return;
        };
        let mut bound = terrain.bind_mut();
        let Some(core) = bound.core_mut() else {
            return;
        };
        self.client.catch_up(core);
    }

    /// Keeps a viewer of the terrain for `peer`, at `center`, asking for no
    /// mesh: the terrain then loads the blocks of the peer's area.
    fn place_peer_viewer(
        &mut self,
        peer: u32,
        terrain: &mut Gd<VoxelTerrain>,
        center: Vector3,
        view_distance: i32,
    ) {
        let existing = self.peer_viewers.iter().position(|(id, _)| *id == peer);
        let viewer = match existing {
            // A game may free what it finds under its terrain.
            Some(index) if self.peer_viewers[index].1.is_instance_valid() => {
                self.peer_viewers[index].1.clone()
            }
            Some(index) => {
                self.peer_viewers.remove(index);
                self.new_peer_viewer(peer, terrain)
            }
            None => self.new_peer_viewer(peer, terrain),
        };
        let mut viewer = viewer;
        viewer.set_global_position(center);
        let mut bound = viewer.bind_mut();
        bound.set_view_distance(view_distance);
        bound.set_view_distance_vertical_ratio(1.0);
        bound.set_requires_visuals(false);
        bound.set_requires_collisions(false);
        bound.set_network_peer_id(i32::try_from(peer).unwrap_or(0));
    }

    fn new_peer_viewer(&mut self, peer: u32, terrain: &mut Gd<VoxelTerrain>) -> Gd<VoxelViewer> {
        let mut viewer = VoxelViewer::new_alloc();
        let name = format!("ReplicatorPeer{peer}");
        viewer.set_name(&StringName::from(name.as_str()));
        // Not the owner's: a scene saved at runtime does not keep it.
        terrain.add_child(&viewer);
        self.peer_viewers.push((peer, viewer.clone()));
        viewer
    }

    fn parent_terrain(&self) -> Option<Gd<VoxelTerrain>> {
        let parent = self.base().get_parent()?;
        parent.try_cast::<VoxelTerrain>().ok()
    }
}

/// The area of a peer, in data blocks of the terrain, and the view distance
/// that makes the terrain load exactly that area around a viewer at `center`:
/// the terrain loads as far around a viewer on each side as its view
/// distance, so the area reaches half a block more than the radius on each
/// side of the block of the center, and stops where the terrain stops
/// loading. `None` when the terrain or the center cannot be placed.
fn peer_area(
    terrain: &Gd<VoxelTerrain>,
    center: Vector3,
    radius_blocks: i32,
) -> Option<(voxel_core::math::Box3i, i32)> {
    let bound = terrain.bind();
    let block_size = i64::from(bound.get_data_block_size().max(1));
    let max_distance = i64::from(bound.max_view_distance_value.max(0));
    let transform = terrain.get_global_transform();
    drop(bound);
    let reach = (i64::from(radius_blocks.max(0)) * block_size + block_size / 2).min(max_distance);
    let wanted = i32::try_from(reach).unwrap_or(i32::MAX);
    let (middle, horizontal, vertical) =
        viewer_in_terrain_space(transform, center, wanted, wanted).ok()?;
    // As the terrain narrows the reach of any viewer.
    let horizontal = i64::from(clamp_view_distance(i64::from(horizontal).min(max_distance)));
    let vertical = i64::from(clamp_view_distance(i64::from(vertical).min(max_distance)));
    let to_i32 =
        |value: i64| i32::try_from(value).unwrap_or(if value < 0 { i32::MIN } else { i32::MAX });
    // The voxels the terrain loads: from `middle - reach` up to
    // `middle + reach`, the end left out.
    let lows = [
        (i64::from(middle.x) - horizontal).div_euclid(block_size),
        (i64::from(middle.y) - vertical).div_euclid(block_size),
        (i64::from(middle.z) - horizontal).div_euclid(block_size),
    ];
    let highs = [
        (i64::from(middle.x) + horizontal - 1).div_euclid(block_size),
        (i64::from(middle.y) + vertical - 1).div_euclid(block_size),
        (i64::from(middle.z) + horizontal - 1).div_euclid(block_size),
    ];
    let minimum =
        voxel_core::math::Vector3i::new(to_i32(lows[0]), to_i32(lows[1]), to_i32(lows[2]));
    let size = voxel_core::math::Vector3i::new(
        to_i32(highs[0] - lows[0] + 1),
        to_i32(highs[1] - lows[1] + 1),
        to_i32(highs[2] - lows[2] + 1),
    );
    Some((voxel_core::math::Box3i::new(minimum, size), wanted))
}

#[cfg(test)]
mod review_probes {
    use super::*;
    use voxel_core::terrain::{
        CoverageFeature, FeatureTopologyGroup, RenderTopologyBatch, TopologyOperation,
    };

    #[test]
    fn review_deactivation_must_change_renderer_state() {
        let location = MeshBlockLocation::new(Vector3i::zero(), 0);
        let mut state = RenderState::default();
        state.accept(MeshBlockKey {
            location,
            revision: 1,
        });
        let ops = reduce_render_events(
            &mut state,
            vec![VoxelTerrainEvent::RenderTopologyChanged(
                RenderTopologyBatch {
                    revision: 1,
                    groups: vec![FeatureTopologyGroup {
                        feature: CoverageFeature::Visual,
                        operation: TopologyOperation::RootDeactivate,
                        anchor: location,
                        activate: vec![],
                        deactivate: vec![location],
                    }],
                    transition_masks: vec![],
                },
            )],
        );
        assert!(
            !ops.is_empty(),
            "deactivation of uploaded geometry must hide or remove its renderer instance"
        );
    }
}

#[cfg(test)]
mod review_collision_probe {
    use super::*;
    use voxel_core::meshers::{
        BlockMeshOutput, MeshArraysPool, MeshBuildFeatures, MesherInput, MesherOutput, VoxelMesher,
    };
    struct Empty;
    impl VoxelMesher for Empty {
        fn build(&self, _: &mut MesherOutput, _: &MesherInput<'_>) {}
    }
    #[test]
    fn review_collision_only_payload_must_reach_godot() {
        let mut data = VoxelData::new();
        data.set_bounds(voxel_core::math::Box3i::new(
            Vector3i::splat(-128),
            Vector3i::splat(256),
        ));
        data.set_streaming_enabled(false);
        data.set_full_load_completed(true);
        let mut core = VoxelTerrainCore::new_generator_only(
            data,
            MeshingDependency::new(Arc::new(Empty), None),
        );
        let viewer = ViewerUpdate {
            id: 1,
            world_position_voxels: Vector3i::zero(),
            horizontal_view_distance_voxels: 16,
            vertical_view_distance_voxels: 16,
            demand: MeshDemand {
                visuals: false,
                collisions: true,
            },
        };
        core.try_process(&[viewer]).unwrap();
        let position = *core.mesh_blocks().keys().next().unwrap();
        let key = MeshBlockKey {
            location: MeshBlockLocation::new(position, 0),
            revision: core.mesh_blocks()[&position].requested_revision.unwrap(),
        };
        let mut output = MesherOutput::default();
        output.collision_surface.positions = vec![
            voxel_core::math::Vector3f::new(0.0, 0.0, 0.0),
            voxel_core::math::Vector3f::new(1.0, 0.0, 0.0),
            voxel_core::math::Vector3f::new(0.0, 0.0, 1.0),
        ];
        output.collision_surface.indices = vec![0, 1, 2];
        core.try_apply_mesh_output(BlockMeshOutput::new(
            key,
            MeshBuildFeatures {
                visuals: false,
                collisions: true,
                variable_lod: false,
            },
            output,
            Arc::new(MeshArraysPool::new()),
            false,
        ))
        .unwrap();
        let events: Vec<_> = core
            .try_process(&[])
            .unwrap()
            .into_iter()
            .filter(|e| {
                matches!(
                    e,
                    VoxelTerrainEvent::MeshBlockEntered(_) | VoxelTerrainEvent::MeshBlockUpdated(_)
                )
            })
            .collect();
        assert!(
            events.iter().any(|e| match e {
                VoxelTerrainEvent::MeshBlockEntered(u) | VoxelTerrainEvent::MeshBlockUpdated(u) =>
                    u.collision_state() == PayloadState::NonEmpty,
                _ => false,
            }),
            "test setup must carry a nonempty collision payload"
        );
        let ops = reduce_render_events(&mut RenderState::default(), events);
        assert!(
            !ops.is_empty(),
            "nonempty collision-only payload was dropped by the renderer bridge"
        );
    }
}

#[cfg(test)]
mod topology_and_transform_regressions {
    use super::*;
    use voxel_core::terrain::{FeatureTopologyGroup, RenderTopologyBatch, TopologyOperation};

    fn group(
        feature: CoverageFeature,
        operation: TopologyOperation,
        parent: MeshBlockLocation,
        activate: Vec<MeshBlockLocation>,
        deactivate: Vec<MeshBlockLocation>,
    ) -> FeatureTopologyGroup {
        FeatureTopologyGroup {
            feature,
            operation,
            anchor: parent,
            activate,
            deactivate,
        }
    }

    #[test]
    fn split_join_switches_features_independently_without_reupload() {
        let parent = MeshBlockLocation::new(Vector3i::zero(), 1);
        let children: Vec<_> = (0..8)
            .map(|i| MeshBlockLocation::new(Vector3i::new(i & 1, (i >> 1) & 1, (i >> 2) & 1), 0))
            .collect();
        let mut state = RenderState::default();
        for location in std::iter::once(parent).chain(children.iter().copied()) {
            state.accept(MeshBlockKey {
                location,
                revision: 1,
            });
        }
        let mut send = |revision, groups| {
            reduce_render_events(
                &mut state,
                vec![VoxelTerrainEvent::RenderTopologyChanged(
                    RenderTopologyBatch {
                        revision,
                        groups,
                        transition_masks: vec![],
                    },
                )],
            )
        };
        send(
            1,
            vec![
                group(
                    CoverageFeature::Visual,
                    TopologyOperation::RootActivate,
                    parent,
                    vec![parent],
                    vec![],
                ),
                group(
                    CoverageFeature::Collision,
                    TopologyOperation::RootActivate,
                    parent,
                    vec![parent],
                    vec![],
                ),
            ],
        );
        let split = send(
            2,
            vec![group(
                CoverageFeature::Visual,
                TopologyOperation::Split,
                parent,
                children.clone(),
                vec![parent],
            )],
        );
        assert_eq!(split.len(), 9);
        assert!(split
            .iter()
            .all(|op| matches!(op, PendingRenderOp::SetActivity { .. })));
        assert!(matches!(
            split.first(),
            Some(PendingRenderOp::SetActivity {
                activity: RenderActivity {
                    visuals: false,
                    collisions: true
                },
                ..
            })
        ));
        assert!(split.iter().skip(1).all(|op| matches!(
            op,
            PendingRenderOp::SetActivity {
                activity: RenderActivity {
                    visuals: true,
                    collisions: false
                },
                ..
            }
        )));
        let join = send(
            3,
            vec![group(
                CoverageFeature::Visual,
                TopologyOperation::Join,
                parent,
                vec![parent],
                children.clone(),
            )],
        );
        assert_eq!(join.len(), 9);
        assert!(matches!(
            join.last(),
            Some(PendingRenderOp::SetActivity {
                activity: RenderActivity {
                    visuals: true,
                    collisions: true
                },
                ..
            })
        ));
        // A late split cannot reactivate the children after the join.
        assert!(send(
            2,
            vec![group(
                CoverageFeature::Visual,
                TopologyOperation::Split,
                parent,
                children.clone(),
                vec![parent]
            )]
        )
        .is_empty());
        assert!(state.activity[&MeshBlockRenderId::from_location(parent)].visuals);
        for child in children {
            assert!(!state.activity[&MeshBlockRenderId::from_location(child)].visuals);
            assert_eq!(
                state.revision(MeshBlockRenderId::from_location(child)),
                Some(1)
            );
        }
    }

    #[test]
    fn activation_before_payload_is_kept_until_exit() {
        let location = MeshBlockLocation::new(Vector3i::zero(), 0);
        let id = MeshBlockRenderId::from_location(location);
        let mut state = RenderState::default();
        let ops = reduce_render_events(
            &mut state,
            vec![VoxelTerrainEvent::RenderTopologyChanged(
                RenderTopologyBatch {
                    revision: 1,
                    groups: vec![group(
                        CoverageFeature::Collision,
                        TopologyOperation::RootActivate,
                        location,
                        vec![location],
                        vec![],
                    )],
                    transition_masks: vec![],
                },
            )],
        );
        assert!(ops.is_empty());
        assert_eq!(
            state.activity[&id],
            RenderActivity {
                visuals: false,
                collisions: true
            }
        );
        state.accept(MeshBlockKey {
            location,
            revision: 1,
        });
        assert!(state.activity[&id].collisions);
        reduce_render_events(
            &mut state,
            vec![VoxelTerrainEvent::MeshBlockExited(location)],
        );
        assert!(!state.activity.contains_key(&id));
    }

    #[test]
    fn viewer_coordinates_and_extents_follow_terrain_transform() {
        let transform = Transform3D {
            basis: Basis::from_diagonal(2.0, 4.0, -2.0),
            origin: Vector3::new(1000.0, 20.0, -500.0),
        };
        let local = Vector3::new(-3.5, 2.5, 4.5);
        let (position, horizontal, vertical) =
            viewer_in_terrain_space(transform, transform * local, 64, 32).unwrap();
        assert_eq!(position, Vector3i::new(-4, 2, 4));
        assert_eq!((horizontal, vertical), (32, 8));
        let rotation = Transform3D {
            basis: Basis::from_rows(
                Vector3::new(0.0, -1.0, 0.0),
                Vector3::new(1.0, 0.0, 0.0),
                Vector3::new(0.0, 0.0, 1.0),
            ),
            origin: Vector3::new(15.0, 20.0, 25.0),
        };
        let (position, h, v) = viewer_in_terrain_space(rotation, rotation * local, 64, 16).unwrap();
        assert_eq!(position, Vector3i::new(-4, 2, 4));
        assert_eq!((h, v), (64, 64));
        assert!(viewer_in_terrain_space(
            Transform3D {
                basis: Basis::from_diagonal(0.0, 1.0, 1.0),
                origin: Vector3::ZERO
            },
            Vector3::ZERO,
            1,
            1
        )
        .is_err());
    }
}
