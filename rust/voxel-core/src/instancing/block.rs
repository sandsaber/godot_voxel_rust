//! Per-block instance residency. One [`InstanceBlock`] holds every scatter
//! instance generated for a single data/mesh block so paging can insert and
//! drop them with the block instead of rebuilding the whole world.

use super::library::InstanceLibrary;
use super::scatter::{BlockInstanceData, InstanceGenerator, RandomScatterGenerator, ScatterConfig};
use crate::math::vector3::math as v3;
use crate::math::{Vector3f, Vector3i};
use crate::storage::{ChannelId, VoxelBuffer};
use std::collections::HashMap;

/// Instances generated for one terrain block.
#[derive(Debug, Clone)]
pub struct InstanceBlock {
    pub position_in_blocks: Vector3i,
    pub lod_index: u8,
    pub instances: Vec<BlockInstanceData>,
}

impl InstanceBlock {
    pub fn new(
        position_in_blocks: Vector3i,
        lod_index: u8,
        instances: Vec<BlockInstanceData>,
    ) -> Self {
        Self {
            position_in_blocks,
            lod_index,
            instances,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }

    pub fn count_for_item(&self, item_index: u32) -> usize {
        self.instances
            .iter()
            .filter(|instance| instance.item_index == item_index)
            .count()
    }
}

/// An instance a block lost, with the block it was in.
#[derive(Debug, Clone, Copy)]
pub struct RemovedInstance {
    pub position_in_blocks: Vector3i,
    pub lod_index: u8,
    pub instance: BlockInstanceData,
}

/// Resident instance blocks, keyed by `(x, y, z, lod)`.
#[derive(Debug, Clone, Default)]
pub struct InstanceBlockMap {
    blocks: HashMap<(i32, i32, i32, u8), InstanceBlock>,
}

impl InstanceBlockMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    pub fn instance_count(&self) -> usize {
        self.blocks
            .values()
            .map(|block| block.instances.len())
            .sum()
    }

    pub fn upsert(&mut self, block: InstanceBlock) {
        let key = block_key(block.position_in_blocks, block.lod_index);
        self.blocks.insert(key, block);
    }

    pub fn remove(&mut self, position: Vector3i, lod_index: u8) -> Option<InstanceBlock> {
        self.blocks.remove(&block_key(position, lod_index))
    }

    pub fn get(&self, position: Vector3i, lod_index: u8) -> Option<&InstanceBlock> {
        self.blocks.get(&block_key(position, lod_index))
    }

    pub fn contains(&self, position: Vector3i, lod_index: u8) -> bool {
        self.blocks.contains_key(&block_key(position, lod_index))
    }

    /// Keep only the instances for which `keep` returns true. Returns the
    /// blocks that lost some, in key order, and the instances they lost, each
    /// with the block it was in. A block that loses all of them stays, empty:
    /// what was removed must not come back.
    pub fn retain_instances(
        &mut self,
        mut keep: impl FnMut(&BlockInstanceData) -> bool,
    ) -> (Vec<(Vector3i, u8)>, Vec<RemovedInstance>) {
        let mut changed = Vec::new();
        let mut removed = Vec::new();
        for (&(x, y, z, lod), block) in self.blocks.iter_mut() {
            let position = Vector3i::new(x, y, z);
            let before = block.instances.len();
            let mut kept = Vec::with_capacity(before);
            for instance in block.instances.drain(..) {
                if keep(&instance) {
                    kept.push(instance);
                } else {
                    removed.push(RemovedInstance {
                        position_in_blocks: position,
                        lod_index: lod,
                        instance,
                    });
                }
            }
            block.instances = kept;
            if block.instances.len() != before {
                changed.push((position, lod));
            }
        }
        changed.sort_unstable_by_key(|(pos, lod)| (pos.x, pos.y, pos.z, *lod));
        (changed, removed)
    }

    pub fn keys(&self) -> impl Iterator<Item = (Vector3i, u8)> + '_ {
        self.blocks
            .keys()
            .map(|&(x, y, z, lod)| (Vector3i::new(x, y, z), lod))
    }
}

fn block_key(position: Vector3i, lod_index: u8) -> (i32, i32, i32, u8) {
    (position.x, position.y, position.z, lod_index)
}

/// Surface points: air cells sitting directly on solid ground, in world
/// space. The point lands exactly on the ground plane (the air cell's base)
/// with a +Y normal. Cliffs (vertical faces) yield no points and slopes
/// lose a cos(theta) factor versus true surface area — a known bias of the
/// voxel-scan approach (upstream samples mesh triangles instead).
pub fn extract_surface_points(
    buffer: &VoxelBuffer,
    origin: Vector3f,
    channel: usize,
) -> (Vec<Vector3f>, Vec<Vector3f>) {
    let size = buffer.size();
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    if size.y <= 1 {
        return (positions, normals);
    }
    let type_channel = if channel < crate::storage::voxel_buffer::MAX_CHANNELS {
        channel
    } else {
        ChannelId::Type.index()
    };
    for z in 0..size.z {
        for y in 1..size.y {
            for x in 0..size.x {
                let ground = buffer.get_voxel(x, y - 1, z, type_channel);
                let here = buffer.get_voxel(x, y, z, type_channel);
                // A surface cell is air resting ON solid ground. The old
                // `solid-with-air-below` predicate matched floating-voxel
                // undersides (cave ceilings) and never matched natural
                // terrain. y starts at 1: a ground plane exactly on the
                // block's bottom boundary belongs to the block below.
                if here != 0 || ground == 0 {
                    continue;
                }
                positions.push(Vector3f::new(
                    origin.x + x as f32 + 0.5,
                    origin.y + y as f32,
                    origin.z + z as f32 + 0.5,
                ));
                normals.push(Vector3f::new(0.0, 1.0, 0.0));
            }
        }
    }
    (positions, normals)
}

/// Surface points of a signed-distance volume, in world space. Along every
/// column of cells, each place where the distance goes from below zero to
/// zero or more between a voxel and the one above it gives a point on the
/// crossing, with the normal from the gradient of the distance: slopes give
/// tilted points. `row_below` may hold the distances of the voxels under the
/// first row of the volume, as `z * size.x + x`: without them that first row
/// is left to whoever has it, as a block leaves it to the block below. A wall
/// facing sideways gives nothing, as the scan only looks up.
pub fn extract_sdf_surface_points(
    buffer: &VoxelBuffer,
    origin: Vector3f,
    channel: usize,
    row_below: Option<&[f32]>,
) -> (Vec<Vector3f>, Vec<Vector3f>) {
    let size = buffer.size();
    let (mut positions, mut normals) = (Vec::new(), Vec::new());
    if size.y <= 1 {
        return (positions, normals);
    }
    let distance = |x: i32, y: i32, z: i32| {
        (x >= 0 && x < size.x && y >= 0 && y < size.y && z >= 0 && z < size.z)
            .then(|| buffer.get_voxel_f(x, y, z, channel))
    };
    let columns = (size.x as usize).checked_mul(size.z as usize);
    let row_below = row_below.filter(|row| columns == Some(row.len()));
    let first = if row_below.is_some() { 0 } else { 1 };
    for z in 0..size.z {
        for x in 0..size.x {
            let under = (z * size.x + x) as usize;
            for y in first..size.y {
                let below = match (y == 0, row_below) {
                    (true, Some(row)) => Some(row[under]),
                    _ => distance(x, y - 1, z),
                };
                let Some(below) = below else {
                    continue;
                };
                let Some(above) = distance(x, y, z) else {
                    continue;
                };
                if !(below < 0.0 && above >= 0.0) {
                    continue;
                }
                // Distances are sampled on whole coordinates: the crossing
                // is the place where they add up to zero between the two.
                let reached = -below / (above - below);
                positions.push(Vector3f::new(
                    origin.x + x as f32,
                    origin.y + (y - 1) as f32 + reached,
                    origin.z + z as f32,
                ));
                // The distance grows away from the solid: its gradient is
                // the outward normal. Neighbors out of the block give way
                // to one-sided differences.
                let difference =
                    |front: Option<f32>, back: Option<f32>, center: f32| match (front, back) {
                        (Some(front), Some(back)) => (front - back) * 0.5,
                        (Some(front), None) => front - center,
                        (None, Some(back)) => center - back,
                        (None, None) => 0.0,
                    };
                let gradient = Vector3f::new(
                    difference(distance(x + 1, y - 1, z), distance(x - 1, y - 1, z), below),
                    difference(Some(above), distance(x, y - 2, z), below),
                    difference(distance(x, y - 1, z + 1), distance(x, y - 1, z - 1), below),
                );
                // A distance without slope, or one that is not a number,
                // leaves the point standing straight up.
                let slope = v3::length(gradient);
                normals.push(if slope > 1e-6 {
                    gradient / slope
                } else {
                    Vector3f::new(0.0, 1.0, 0.0)
                });
            }
        }
    }
    (positions, normals)
}

/// Scatter every library item over the given surface and flatten the result.
pub fn scatter_block_instances(
    library: &InstanceLibrary,
    config: &ScatterConfig,
    density_multiplier: f32,
    positions: &[Vector3f],
    normals: &[Vector3f],
) -> Vec<BlockInstanceData> {
    if positions.is_empty() || library.is_empty() || !density_multiplier.is_finite() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (idx, item) in library.items.iter().enumerate() {
        let Ok(item_index) = u32::try_from(idx) else {
            break;
        };
        let gen = RandomScatterGenerator {
            density: item.density * density_multiplier,
            min_scale: item.min_scale,
            max_scale: item.max_scale,
            snap_to_normal: item.snap_to_normal,
        };
        out.extend(gen.generate(positions, normals, item_index, config));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instancing::InstanceLibraryItem;
    use crate::storage::VoxelBuffer;

    #[test]
    fn extract_surface_points_finds_air_resting_on_ground() {
        // Ground column solid at y=0..2, air at y=3: one surface point on
        // the ground plane (the air cell's base), +Y normal.
        let mut buffer = VoxelBuffer::with_size(Vector3i::new(2, 4, 1));
        for y in 0..3 {
            buffer.set_voxel(1, 0, y, 0, ChannelId::Type.index());
        }
        let (positions, normals) =
            extract_surface_points(&buffer, Vector3f::new(16.0, 10.0, 0.0), 0);
        assert_eq!(positions.len(), 1);
        assert_eq!(positions[0], Vector3f::new(16.5, 13.0, 0.5));
        assert_eq!(normals, vec![Vector3f::new(0.0, 1.0, 0.0)]);

        // Floating voxels scatter on their TOP (air resting on solid),
        // never on their underside: a pair at y=2 yields points at y=3 only.
        // The old, inverted predicate matched the undersides instead.
        let mut floating = VoxelBuffer::with_size(Vector3i::new(2, 4, 1));
        floating.set_voxel(1, 0, 2, 0, ChannelId::Type.index());
        floating.set_voxel(1, 1, 2, 0, ChannelId::Type.index());
        let (positions, _) = extract_surface_points(&floating, Vector3f::zero(), 0);
        assert_eq!(positions.len(), 2);
        assert!(
            positions.iter().all(|p| p.y == 3.0),
            "points must sit on top of the floating pair, got {positions:?}"
        );
    }

    fn distance_buffer(size: Vector3i, distance: impl Fn(i32, i32, i32) -> f32) -> VoxelBuffer {
        let mut buffer = VoxelBuffer::with_size(size);
        let sdf = ChannelId::Sdf.index();
        buffer.set_channel_depth(sdf, crate::storage::ChannelDepth::Bit32);
        for z in 0..size.z {
            for y in 0..size.y {
                for x in 0..size.x {
                    buffer.set_voxel_f(distance(x, y, z), x, y, z, sdf);
                }
            }
        }
        buffer
    }

    #[test]
    fn sdf_surface_points_follow_flat_ground_and_slopes() {
        // Ground whose surface is at y=4: one point per column, on it.
        let flat = distance_buffer(Vector3i::new(3, 8, 2), |_, y, _| (y - 4) as f32);
        let (positions, normals) = extract_sdf_surface_points(
            &flat,
            Vector3f::new(16.0, 32.0, -8.0),
            ChannelId::Sdf.index(),
            None,
        );
        assert_eq!(positions.len(), 6);
        assert!(
            positions.iter().all(|p| {
                p.y == 36.0 && (16.0..=18.0).contains(&p.x) && (-8.0..=-7.0).contains(&p.z)
            }),
            "flat ground gives one point per column at height 4: {positions:?}"
        );
        assert!(
            normals
                .iter()
                .all(|n| (n.y - 1.0).abs() < 1e-6 && n.x == 0.0),
            "{normals:?}"
        );

        // A ramp rising towards +x: its points climb, and its normal leans
        // away from the climb.
        let ramp = distance_buffer(Vector3i::new(4, 8, 1), |x, y, _| (y - x - 2) as f32);
        let (positions, normals) =
            extract_sdf_surface_points(&ramp, Vector3f::zero(), ChannelId::Sdf.index(), None);
        let mut by_x: Vec<(f32, f32)> = positions.iter().map(|p| (p.x, p.y)).collect();
        by_x.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert_eq!(
            by_x,
            vec![(0.0, 2.0), (1.0, 3.0), (2.0, 4.0), (3.0, 5.0)],
            "the surface is where the distance is zero"
        );
        let expected = v3::normalized(Vector3f::new(-1.0, 1.0, 0.0));
        assert!(normals.iter().all(|n| {
            (n.x - expected.x).abs() < 1e-5 && (n.y - expected.y).abs() < 1e-5 && n.z == 0.0
        }));

        // Halfway between two samples: the crossing is interpolated.
        let coarse = distance_buffer(
            Vector3i::new(1, 8, 1),
            |_, y, _| {
                if y <= 2 {
                    -1.0
                } else {
                    1.0
                }
            },
        );
        let (positions, _) =
            extract_sdf_surface_points(&coarse, Vector3f::zero(), ChannelId::Sdf.index(), None);
        assert_eq!(positions.len(), 1);
        assert_eq!(positions[0].y, 2.5, "{positions:?}");
    }

    #[test]
    fn sdf_surface_points_take_the_row_under_the_block_from_its_neighbor() {
        // Air all over the block, solid right below: the crossing is on the
        // block's bottom boundary. It needs the last row of the block below.
        let air = distance_buffer(Vector3i::new(2, 4, 2), |_, y, _| (y + 1) as f32);
        let none = extract_sdf_surface_points(&air, Vector3f::zero(), ChannelId::Sdf.index(), None);
        assert!(none.0.is_empty(), "{none:?}");
        let solid_below = [-1.0_f32; 4];
        let (positions, normals) = extract_sdf_surface_points(
            &air,
            Vector3f::zero(),
            ChannelId::Sdf.index(),
            Some(&solid_below),
        );
        assert_eq!(positions.len(), 4, "one per column: {positions:?}");
        // Halfway between the last sample of the block below (world y=-1)
        // and the first of this one.
        assert!(positions.iter().all(|p| p.y == -0.5), "{positions:?}");
        assert!(normals.iter().all(|n| n.y > 0.99), "{normals:?}");
        // A row of the wrong size is not one for this block.
        let short = [-1.0_f32; 3];
        let (positions, _) = extract_sdf_surface_points(
            &air,
            Vector3f::zero(),
            ChannelId::Sdf.index(),
            Some(&short),
        );
        assert!(positions.is_empty());
    }

    #[test]
    fn sdf_surface_points_take_the_tops_of_overhangs_and_skip_their_undersides() {
        // A slab of solid samples at y=3..5, with air below and above. Only
        // its top is a place where ground turns to air.
        let slab = distance_buffer(Vector3i::new(2, 10, 2), |_, y, _| {
            if (3..6).contains(&y) {
                -1.0
            } else {
                1.0
            }
        });
        let (positions, normals) =
            extract_sdf_surface_points(&slab, Vector3f::zero(), ChannelId::Sdf.index(), None);
        assert_eq!(positions.len(), 4, "one per column: {positions:?}");
        assert!(
            positions.iter().all(|p| p.y == 5.5),
            "halfway between the last solid sample and the air above: {positions:?}"
        );
        assert!(normals.iter().all(|n| n.y > 0.99), "{normals:?}");

        // Nothing solid, or distances that are not numbers: nothing to stand on.
        let empty = distance_buffer(Vector3i::new(2, 4, 2), |_, _, _| 100.0);
        assert!(
            extract_sdf_surface_points(&empty, Vector3f::zero(), ChannelId::Sdf.index(), None)
                .0
                .is_empty()
        );
        let nan = distance_buffer(Vector3i::new(2, 4, 2), |_, _, _| f32::NAN);
        assert!(
            extract_sdf_surface_points(&nan, Vector3f::zero(), ChannelId::Sdf.index(), None)
                .0
                .is_empty()
        );
    }

    #[test]
    fn retain_instances_reports_the_blocks_that_lost_some() {
        let mut map = InstanceBlockMap::new();
        let instance = |x: f32, item: u32| BlockInstanceData {
            position: Vector3f::new(x, 0.0, 0.0),
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: 1.0,
            item_index: item,
        };
        let first = Vector3i::new(3, 0, 0);
        let second = Vector3i::new(1, 0, 0);
        map.upsert(InstanceBlock::new(
            first,
            0,
            vec![instance(0.0, 0), instance(5.0, 1)],
        ));
        map.upsert(InstanceBlock::new(
            second,
            0,
            vec![instance(0.0, 0), instance(9.0, 1)],
        ));
        // Each block loses the instance of the other item, in key order.
        let (changed, removed) = map.retain_instances(|instance| instance.item_index == 0);
        assert_eq!(changed, vec![(second, 0), (first, 0)]);
        assert_eq!(removed.len(), 2);
        assert!(removed.iter().all(|r| r.instance.item_index == 1));
        // Each one knows the block it was in.
        let mut lost: Vec<_> = removed
            .iter()
            .map(|r| (r.position_in_blocks, r.lod_index, r.instance.position.x))
            .collect();
        lost.sort_unstable_by_key(|(position, lod, _)| (position.x, position.y, position.z, *lod));
        assert_eq!(lost, vec![(second, 0, 9.0), (first, 0, 5.0)]);
        assert_eq!(
            map.get(first, 0).map(|block| block.instances.len()),
            Some(1)
        );
        assert_eq!(
            map.get(second, 0).map(|block| block.instances.len()),
            Some(1)
        );
        // Nothing left to lose: no block changes.
        assert!(map
            .retain_instances(|instance| instance.item_index == 0)
            .0
            .is_empty());
        // A block that loses all of them stays, empty.
        let (changed, removed) = map.retain_instances(|_| false);
        assert_eq!(changed, vec![(second, 0), (first, 0)]);
        assert_eq!(removed.len(), 2);
        assert_eq!(map.len(), 2);
        assert!(map.get(second, 0).is_some_and(|block| block.is_empty()));
    }

    #[test]
    fn instance_block_map_upsert_and_remove() {
        let mut map = InstanceBlockMap::new();
        map.upsert(InstanceBlock::new(
            Vector3i::new(1, 0, 2),
            0,
            vec![BlockInstanceData {
                position: Vector3f::new(1.0, 2.0, 3.0),
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: 1.0,
                item_index: 0,
            }],
        ));
        assert_eq!(map.len(), 1);
        assert_eq!(map.instance_count(), 1);
        assert!(map.contains(Vector3i::new(1, 0, 2), 0));
        assert!(map.remove(Vector3i::new(1, 0, 2), 0).is_some());
        assert!(map.is_empty());
    }

    #[test]
    fn scatter_block_instances_tags_item_index() {
        let mut library = InstanceLibrary::new();
        library.add_item(InstanceLibraryItem {
            density: 1.0,
            min_scale: 1.0,
            max_scale: 1.0,
            ..Default::default()
        });
        let positions = [Vector3f::new(0.0, 1.0, 0.0)];
        let normals = [Vector3f::new(0.0, 1.0, 0.0)];
        let instances = scatter_block_instances(
            &library,
            &ScatterConfig::default(),
            1.0,
            &positions,
            &normals,
        );
        assert_eq!(instances.len(), 1);
        assert_eq!(instances[0].item_index, 0);
    }

    #[test]
    fn scene_typed_items_scatter_like_multimesh_items() {
        // mesh_type is intentionally ignored by the scatter itself: scene
        // items carry the same BlockInstanceData payload, and scene-vs-
        // MultiMesh routing happens in the gdext instancer.
        let mut library = InstanceLibrary::new();
        library.add_item(InstanceLibraryItem {
            mesh_type: crate::instancing::InstanceMeshType::Scene,
            density: 1.0,
            min_scale: 1.0,
            max_scale: 1.0,
            ..Default::default()
        });
        library.add_item(InstanceLibraryItem {
            density: 1.0,
            min_scale: 1.0,
            max_scale: 1.0,
            ..Default::default()
        });
        let positions = [Vector3f::new(0.0, 1.0, 0.0), Vector3f::new(2.0, 1.0, 0.0)];
        let normals = [Vector3f::new(0.0, 1.0, 0.0); 2];
        let instances = scatter_block_instances(
            &library,
            &ScatterConfig::default(),
            1.0,
            &positions,
            &normals,
        );
        // Each item scatters over every surface point.
        assert_eq!(instances.len(), 4);
        assert_eq!(
            instances
                .iter()
                .filter(|instance| instance.item_index == 0)
                .count(),
            2
        );
        assert_eq!(
            instances
                .iter()
                .filter(|instance| instance.item_index == 1)
                .count(),
            2
        );
        for instance in &instances {
            assert!(instance.rotation[3] != 0.0, "rotation must be a valid quat");
            assert!(instance.scale.is_finite());
        }
    }
}
