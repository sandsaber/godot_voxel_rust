//! Wireframe AABB overlay for terrain debug-draw flags.
//!
//! Clipbox streaming has no legacy octree. "Octree nodes" are drawn as the
//! resident mesh-block leaves. Viewer clipboxes and volume bounds come from
//! [`voxel_core::terrain::TerrainDebugSnapshot`].

use godot::classes::mesh::PrimitiveType;
use godot::classes::resource_saver::SaverFlags;
use godot::classes::{
    ArrayMesh, MeshInstance3D, Node, PackedScene, Resource, ResourceSaver, StandardMaterial3D,
};
use godot::prelude::*;
use voxel_core::math::Box3i;
use voxel_core::terrain::TerrainDebugSnapshot;

const DEBUG_NODE_NAME: &str = "__voxel_debug_draw";
const MAX_DEBUG_BOXES: usize = 4_096;

/// World-space AABB in voxel units.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DebugBox {
    pub origin: [f32; 3],
    pub size: [f32; 3],
    pub color: [f32; 4],
}

/// 12 edges × 2 endpoints.
pub(crate) fn aabb_line_vertices(origin: [f32; 3], size: [f32; 3]) -> [[f32; 3]; 24] {
    let x0 = origin[0];
    let y0 = origin[1];
    let z0 = origin[2];
    let x1 = origin[0] + size[0];
    let y1 = origin[1] + size[1];
    let z1 = origin[2] + size[2];
    let c = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    let mut out = [[0.0; 3]; 24];
    for (i, (a, b)) in edges.iter().enumerate() {
        out[i * 2] = c[*a];
        out[i * 2 + 1] = c[*b];
    }
    out
}

pub(crate) fn lod_wire_color(lod: u8, lod_count: u8) -> [f32; 4] {
    let denom = f32::from(lod_count.max(1));
    let g = (1.0 - f32::from(lod) / denom).max(0.0);
    let g = g * g;
    [1.0, g, 0.0, 1.0]
}

pub(crate) fn clipbox_wire_color(lod: u8, lod_count: u8) -> [f32; 4] {
    let denom = f32::from(lod_count.max(1));
    let g = (1.0 - f32::from(lod) / denom).max(0.0);
    let g = g * g;
    [g, 32.0 / 255.0, 1.0, 1.0]
}

fn box3i_to_debug(box3: Box3i, color: [f32; 4]) -> Option<DebugBox> {
    if box3.size.x <= 0 || box3.size.y <= 0 || box3.size.z <= 0 {
        return None;
    }
    Some(DebugBox {
        origin: [
            box3.position.x as f32,
            box3.position.y as f32,
            box3.position.z as f32,
        ],
        size: [box3.size.x as f32, box3.size.y as f32, box3.size.z as f32],
        color,
    })
}

fn block_box(position: voxel_core::math::Vector3i, lod: u8, mesh_block_size: i32) -> Box3i {
    let size = mesh_block_size
        .checked_shl(u32::from(lod))
        .unwrap_or(i32::MAX)
        .max(1);
    Box3i::new(
        voxel_core::math::Vector3i::new(
            position.x.saturating_mul(size),
            position.y.saturating_mul(size),
            position.z.saturating_mul(size),
        ),
        voxel_core::math::Vector3i::splat(size),
    )
}

/// Collect the boxes that the current flag set wants to show, the ones the
/// node holds itself last.
pub(crate) fn collect_debug_boxes(
    snapshot: &TerrainDebugSnapshot,
    flags: DebugDrawFlags,
    node_boxes: &[DebugBox],
) -> Vec<DebugBox> {
    let mut boxes = Vec::new();
    let push = |boxes: &mut Vec<DebugBox>, debug_box: Option<DebugBox>| {
        if boxes.len() >= MAX_DEBUG_BOXES {
            return;
        }
        if let Some(debug_box) = debug_box {
            boxes.push(debug_box);
        }
    };

    if flags.volume_bounds || flags.octree_bounds {
        push(
            &mut boxes,
            box3i_to_debug(snapshot.volume_bounds, [1.0, 1.0, 1.0, 1.0]),
        );
    }
    if flags.viewer_clipboxes {
        for &(lod, mesh_box) in &snapshot.viewer_mesh_boxes {
            let size = snapshot
                .mesh_block_size
                .checked_shl(u32::from(lod))
                .unwrap_or(i32::MAX)
                .max(1);
            let world = Box3i::new(
                voxel_core::math::Vector3i::new(
                    mesh_box.position.x.saturating_mul(size),
                    mesh_box.position.y.saturating_mul(size),
                    mesh_box.position.z.saturating_mul(size),
                ),
                voxel_core::math::Vector3i::new(
                    mesh_box.size.x.saturating_mul(size),
                    mesh_box.size.y.saturating_mul(size),
                    mesh_box.size.z.saturating_mul(size),
                ),
            );
            push(
                &mut boxes,
                box3i_to_debug(world, clipbox_wire_color(lod, snapshot.lod_count)),
            );
        }
    }
    if flags.octree_nodes || flags.active_mesh_blocks {
        for block in &snapshot.mesh_blocks {
            // The active blocks are those whose visuals are on.
            if flags.active_mesh_blocks && !block.visual_active && !flags.octree_nodes {
                continue;
            }
            push(
                &mut boxes,
                box3i_to_debug(
                    block_box(block.position, block.lod, snapshot.mesh_block_size),
                    lod_wire_color(block.lod, snapshot.lod_count),
                ),
            );
        }
    }
    if flags.loaded_visual_collision {
        for block in &snapshot.mesh_blocks {
            push(
                &mut boxes,
                box3i_to_debug(
                    block_box(block.position, block.lod, snapshot.mesh_block_size),
                    block_use_color(block.visual_active, block.collision_active),
                ),
            );
        }
    }
    if flags.active_visual_collision {
        for block in &snapshot.mesh_blocks {
            // A block with neither use on is not one of them.
            if block.visual_active || block.collision_active {
                push(
                    &mut boxes,
                    box3i_to_debug(
                        block_box(block.position, block.lod, snapshot.mesh_block_size),
                        block_use_color(block.visual_active, block.collision_active),
                    ),
                );
            }
        }
    }
    if flags.edited_blocks {
        for block in &snapshot.edited_blocks {
            let color = if block.modified {
                [1.0, 1.0, 0.0, 1.0]
            } else {
                [0.0, 1.0, 0.0, 1.0]
            };
            push(
                &mut boxes,
                box3i_to_debug(
                    block_box(block.position, block.lod, snapshot.mesh_block_size),
                    color,
                ),
            );
        }
    }
    if flags.voxel_metadata {
        // One box of a voxel around each voxel that has metadata.
        for pos in &snapshot.metadata_voxels {
            push(
                &mut boxes,
                box3i_to_debug(
                    Box3i::new(*pos, voxel_core::math::Vector3i::splat(1)),
                    [1.0, 1.0, 0.0, 1.0],
                ),
            );
        }
    }
    // Boxes the terrain keeps for a few frames, or reads from its children.
    for debug_box in node_boxes {
        push(&mut boxes, Some(*debug_box));
    }
    boxes
}

/// Color of a block by which of its two uses is on: yellow for both, green
/// for the mesh alone, red for collision alone, black for neither.
fn block_use_color(visual: bool, collision: bool) -> [f32; 4] {
    match (visual, collision) {
        (true, true) => [1.0, 1.0, 0.0, 1.0],
        (true, false) => [0.0, 1.0, 0.0, 1.0],
        (false, true) => [1.0, 0.0, 0.0, 1.0],
        (false, false) => [0.0, 0.0, 0.0, 1.0],
    }
}

pub(crate) fn build_line_mesh(boxes: &[DebugBox]) -> Option<Gd<ArrayMesh>> {
    if boxes.is_empty() {
        return None;
    }
    let mut positions = Vec::new();
    let mut colors = Vec::new();
    for debug_box in boxes {
        let color = Color::from_rgba(
            debug_box.color[0],
            debug_box.color[1],
            debug_box.color[2],
            debug_box.color[3],
        );
        for vertex in aabb_line_vertices(debug_box.origin, debug_box.size) {
            positions.push(Vector3::new(vertex[0], vertex[1], vertex[2]));
            colors.push(color);
        }
    }
    let mut arrays = Array::new();
    arrays.push(&PackedVector3Array::from(positions.as_slice()).to_variant());
    arrays.push(&Variant::nil()); // NORMAL
    arrays.push(&Variant::nil()); // TANGENT
    arrays.push(&PackedColorArray::from(colors.as_slice()).to_variant());
    for _ in 4..13 {
        arrays.push(&Variant::nil());
    }
    let mut mesh = ArrayMesh::new_gd();
    mesh.add_surface_from_arrays(PrimitiveType::LINES, &arrays);
    if mesh.get_surface_count() == 0 {
        return None;
    }
    let mut material = StandardMaterial3D::new_gd();
    material.set_shading_mode(godot::classes::base_material_3d::ShadingMode::UNSHADED);
    material.set_flag(
        godot::classes::base_material_3d::Flags::ALBEDO_FROM_VERTEX_COLOR,
        true,
    );
    material.set_flag(godot::classes::base_material_3d::Flags::DISABLE_FOG, true);
    // Overlay edges sit exactly on block-boundary planes where terrain
    // triangles are coplanar — classic z-fighting. Debug wireframes draw
    // through geometry instead.
    material.set_flag(
        godot::classes::base_material_3d::Flags::DISABLE_DEPTH_TEST,
        true,
    );
    material.set_render_priority(1);
    mesh.surface_set_material(0, &material);
    Some(mesh)
}

/// Rebuild or hide the internal overlay child of `host`.
pub(crate) fn refresh_debug_overlay(
    host: &mut Gd<Node3D>,
    snapshot: Option<&TerrainDebugSnapshot>,
    enabled: bool,
    flags: DebugDrawFlags,
    node_boxes: &[DebugBox],
) {
    let boxes = match (enabled, snapshot) {
        (true, Some(snapshot)) => collect_debug_boxes(snapshot, flags, node_boxes),
        _ => Vec::new(),
    };
    let existing = host
        .get_node_or_null(DEBUG_NODE_NAME)
        .and_then(|node| node.try_cast::<MeshInstance3D>().ok());
    // Detach before queue_free: a same-frame disable→enable must not find
    // and reuse the dying node through `get_node_or_null`.
    let retire = |host: &mut Gd<Node3D>, node: &mut Gd<MeshInstance3D>| {
        host.remove_child(&node.clone().upcast::<godot::prelude::Node>());
        node.queue_free();
    };
    if boxes.is_empty() {
        if let Some(mut node) = existing {
            retire(host, &mut node);
        }
        return;
    }
    let Some(mesh) = build_line_mesh(&boxes) else {
        if let Some(mut node) = existing {
            retire(host, &mut node);
        }
        return;
    };
    if let Some(mut node) = existing {
        node.set_mesh(&mesh);
        node.set_cast_shadows_setting(
            godot::classes::geometry_instance_3d::ShadowCastingSetting::OFF,
        );
        return;
    }
    let mut node = MeshInstance3D::new_alloc();
    node.set_name(DEBUG_NODE_NAME);
    node.set_mesh(&mesh);
    node.set_cast_shadows_setting(godot::classes::geometry_instance_3d::ShadowCastingSetting::OFF);
    host.add_child(&node);
}

/// Pack the tree under `root` into a scene and save it at `path`, its
/// resources bundled. `root` is freed. Every node below the root joins the
/// scene: a scene saves the nodes the root owns.
pub(crate) fn save_scene_tree(root: Gd<Node>, path: &GString) -> godot::global::Error {
    fn own_descendants(root: &Gd<Node>, node: &Gd<Node>) {
        for child in node.get_children().iter_shared() {
            let mut child = child.clone();
            child.set_owner(root);
            own_descendants(root, &child);
        }
    }
    own_descendants(&root, &root);
    let mut packed = PackedScene::new_gd();
    let error = packed.pack(&root);
    if error.ord() != 0 {
        root.free();
        return error;
    }
    let error = ResourceSaver::singleton()
        .save_ex(&packed.upcast::<Resource>())
        .path(path)
        .flags(SaverFlags::BUNDLE_RESOURCES)
        .done();
    root.free();
    error
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DebugDrawFlags {
    pub octree_nodes: bool,
    pub octree_bounds: bool,
    pub volume_bounds: bool,
    pub active_mesh_blocks: bool,
    pub viewer_clipboxes: bool,
    pub loaded_visual_collision: bool,
    pub active_visual_collision: bool,
    pub edited_blocks: bool,
    pub voxel_metadata: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel_core::math::Vector3i;
    use voxel_core::terrain::{DebugMeshBlock, TerrainDebugSnapshot};

    #[test]
    fn aabb_line_mesh_has_twelve_edges() {
        let verts = aabb_line_vertices([0.0, 0.0, 0.0], [16.0, 16.0, 16.0]);
        assert_eq!(verts.len(), 24);
        assert_eq!(verts[0], [0.0, 0.0, 0.0]);
        assert_eq!(verts[1], [16.0, 0.0, 0.0]);
    }

    #[test]
    fn collect_boxes_honors_flags() {
        let snapshot = TerrainDebugSnapshot {
            volume_bounds: Box3i::new(Vector3i::zero(), Vector3i::splat(64)),
            mesh_block_size: 16,
            lod_count: 2,
            data_block_count: 1,
            mesh_blocks: vec![DebugMeshBlock {
                position: Vector3i::zero(),
                lod: 0,
                visual_active: true,
                collision_active: false,
                is_loaded: true,
            }],
            viewer_mesh_boxes: vec![(0, Box3i::new(Vector3i::zero(), Vector3i::splat(2)))],
            edited_blocks: Vec::new(),
            metadata_voxels: Vec::new(),
        };
        assert!(collect_debug_boxes(&snapshot, DebugDrawFlags::default(), &[]).is_empty());
        assert_eq!(
            collect_debug_boxes(
                &snapshot,
                DebugDrawFlags {
                    volume_bounds: true,
                    ..DebugDrawFlags::default()
                },
                &[]
            )
            .len(),
            1
        );
        assert_eq!(
            collect_debug_boxes(
                &snapshot,
                DebugDrawFlags {
                    octree_nodes: true,
                    ..DebugDrawFlags::default()
                },
                &[]
            )
            .len(),
            1
        );
        assert_eq!(
            collect_debug_boxes(
                &snapshot,
                DebugDrawFlags {
                    viewer_clipboxes: true,
                    ..DebugDrawFlags::default()
                },
                &[]
            )
            .len(),
            1
        );
    }

    /// One mesh block with visuals and collision on, one edited data block and
    /// two voxels with metadata.
    fn snapshot_with_blocks() -> TerrainDebugSnapshot {
        TerrainDebugSnapshot {
            volume_bounds: Box3i::new(Vector3i::zero(), Vector3i::splat(64)),
            mesh_block_size: 16,
            lod_count: 1,
            data_block_count: 1,
            mesh_blocks: vec![
                DebugMeshBlock {
                    position: Vector3i::zero(),
                    lod: 0,
                    visual_active: true,
                    collision_active: true,
                    is_loaded: true,
                },
                DebugMeshBlock {
                    position: Vector3i::new(1, 0, 0),
                    lod: 0,
                    visual_active: false,
                    collision_active: false,
                    is_loaded: true,
                },
            ],
            viewer_mesh_boxes: Vec::new(),
            edited_blocks: vec![voxel_core::terrain::DebugEditedBlock {
                position: Vector3i::new(2, 0, 0),
                lod: 0,
                modified: true,
            }],
            metadata_voxels: vec![Vector3i::new(1, 2, 3), Vector3i::new(9, 8, 7)],
        }
    }

    /// The origin of every box, with its color.
    fn boxes_of(flags: DebugDrawFlags) -> Vec<([f32; 3], [f32; 4])> {
        collect_debug_boxes(&snapshot_with_blocks(), flags, &[])
            .into_iter()
            .map(|debug_box| (debug_box.origin, debug_box.color))
            .collect()
    }

    #[test]
    fn block_uses_take_the_upstream_colors() {
        // Both, the mesh alone, collision alone, neither.
        assert_eq!(block_use_color(true, true), [1.0, 1.0, 0.0, 1.0]);
        assert_eq!(block_use_color(true, false), [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(block_use_color(false, true), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(block_use_color(false, false), [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn loaded_blocks_all_show_and_active_blocks_only_those_in_use() {
        let loaded = boxes_of(DebugDrawFlags {
            loaded_visual_collision: true,
            ..DebugDrawFlags::default()
        });
        assert_eq!(loaded.len(), 2, "every block of the map");
        assert_eq!(loaded[0].1, [1.0, 1.0, 0.0, 1.0]);
        assert_eq!(loaded[1].1, [0.0, 0.0, 0.0, 1.0], "a block with no use on");

        let active = boxes_of(DebugDrawFlags {
            active_visual_collision: true,
            ..DebugDrawFlags::default()
        });
        assert_eq!(active, vec![([0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 1.0])]);
    }

    #[test]
    fn each_flag_draws_its_own_boxes() {
        // Two flags over the same blocks draw two boxes, not one merged.
        let both = boxes_of(DebugDrawFlags {
            octree_nodes: true,
            active_visual_collision: true,
            ..DebugDrawFlags::default()
        });
        assert_eq!(both.len(), 3);

        // Metadata voxels come with their flag alone.
        let edited = boxes_of(DebugDrawFlags {
            edited_blocks: true,
            ..DebugDrawFlags::default()
        });
        assert_eq!(edited.len(), 1, "the edited block, no voxel");
        assert_eq!(edited[0].0, [32.0, 0.0, 0.0]);
        let metadata = boxes_of(DebugDrawFlags {
            voxel_metadata: true,
            ..DebugDrawFlags::default()
        });
        assert_eq!(
            metadata,
            vec![
                ([1.0, 2.0, 3.0], [1.0, 1.0, 0.0, 1.0]),
                ([9.0, 8.0, 7.0], [1.0, 1.0, 0.0, 1.0])
            ]
        );
    }
}
