//! Floating chunks: islands of solid voxels taken out of a volume, each kept
//! with its surroundings so it can become an object of its own. Port of
//! `edition/floating_chunks.cpp`, without the Godot nodes, which the binding
//! creates from what [`separate_floating_chunks`] returns.

use super::voxel_tool::{ToolInputError, VoxelToolAccess};
use crate::math::{Box3i, Vector3i};
use crate::storage::voxel_buffer::SDF_FAR_OUTSIDE;
use crate::storage::{ChannelId, VoxelBuffer};

/// Voxels kept around each chunk on every side: what a mesher needs to build
/// it.
pub const CHUNK_PADDING: i32 = 2;

/// Voxels searched at most in one call. The scan keeps a few values per
/// voxel, and is meant for small boxes.
pub const MAX_SEARCHED_VOXELS: u64 = 1 << 18;

/// An island of solid voxels taken out of a volume, with its surroundings.
#[derive(Debug)]
pub struct FloatingChunk {
    /// Signed distances of the chunk and `CHUNK_PADDING` voxels around it.
    /// The other islands are emptied from it.
    pub voxels: VoxelBuffer,
    /// Position of the first voxel of `voxels` in the volume.
    pub position: Vector3i,
}

/// Index of `position` in a grid of `size`, with Y fastest, then X, then Z.
fn grid_index(position: Vector3i, size: Vector3i) -> usize {
    (position.y + size.y * (position.x + size.x * position.z)) as usize
}

/// Inverse of [`grid_index`].
fn grid_position(index: usize, size: Vector3i) -> Vector3i {
    let (sx, sy) = (size.x as usize, size.y as usize);
    Vector3i::new(
        (index / sy % sx) as i32,
        (index % sy) as i32,
        (index / sy / sx) as i32,
    )
}

/// Grows every island label by one voxel into its empty neighbours, along
/// each axis in turn. The signed distances around a chunk then survive being
/// cut out, instead of ending abruptly at its voxels. Two islands closer
/// than two voxels share that space: the first label along the scan wins.
/// Border cells are left alone, so that no island looks attached to land
/// outside the box. Port of `box_propagate_ccl`.
fn propagate_labels(labels: &mut [u32], size: Vector3i) {
    let (sx, sy, sz) = (size.x as usize, size.y as usize, size.z as usize);
    let index = |x: usize, y: usize, z: usize| y + sy * (x + sx * z);
    // Each line runs from the third cell to the third before the end.
    // Z
    for x in 0..sx {
        for y in 0..sy {
            let mut z = 2;
            while z + 2 < sz {
                let i = index(x, y, z);
                let label = labels[i];
                if label != 0 {
                    let stride = sx * sy;
                    if labels[i - stride] == 0 {
                        labels[i - stride] = label;
                    }
                    if labels[i + stride] == 0 {
                        labels[i + stride] = label;
                        // The filled cell is not visited again: that would
                        // propagate without end.
                        z += 1;
                    }
                }
                z += 1;
            }
        }
    }
    // X
    for z in 0..sz {
        for y in 0..sy {
            let mut x = 2;
            while x + 2 < sx {
                let i = index(x, y, z);
                let label = labels[i];
                if label != 0 {
                    if labels[i - sy] == 0 {
                        labels[i - sy] = label;
                    }
                    if labels[i + sy] == 0 {
                        labels[i + sy] = label;
                        x += 1;
                    }
                }
                x += 1;
            }
        }
    }
    // Y
    for z in 0..sz {
        for x in 0..sx {
            let mut y = 2;
            while y + 2 < sy {
                let i = index(x, y, z);
                let label = labels[i];
                if label != 0 {
                    if labels[i - 1] == 0 {
                        labels[i - 1] = label;
                    }
                    if labels[i + 1] == 0 {
                        labels[i + 1] = label;
                        y += 1;
                    }
                }
                y += 1;
            }
        }
    }
}

/// Lowest and highest voxel of an island, inclusive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Bounds {
    min: Vector3i,
    max: Vector3i,
}

impl Bounds {
    fn around(position: Vector3i) -> Self {
        Self {
            min: position,
            max: position,
        }
    }

    fn include(&mut self, position: Vector3i) {
        self.min = self.min.min(position);
        self.max = self.max.max(position);
    }

    fn size(self) -> Vector3i {
        self.max - self.min + Vector3i::splat(1)
    }

    /// Whether the island stays clear of every border of a box of `size`.
    fn is_inside(self, size: Vector3i) -> bool {
        let last = size - Vector3i::splat(1);
        self.min.x > 0
            && self.min.y > 0
            && self.min.z > 0
            && self.max.x < last.x
            && self.max.y < last.y
            && self.max.z < last.z
    }
}

/// Take the islands of solid voxels (signed distance below zero) out of the
/// SDF channel of `area`, which must be wholly editable, and return each with
/// `CHUNK_PADDING` voxels around it. An island is a group of solid voxels touching face to face.
///
/// Only islands wholly inside `area` are taken: one touching its border may
/// hang on to land outside it, and stays. Taken islands are removed from the
/// volume in one edit, after their voxels were copied. Reads and edits the
/// SDF channel whatever the tool's channel is.
pub fn separate_floating_chunks(
    access: &mut dyn VoxelToolAccess,
    area: &Box3i,
) -> Result<Vec<FloatingChunk>, ToolInputError> {
    let size = area.size;
    if size.x <= 0 || size.y <= 0 || size.z <= 0 {
        return Err(ToolInputError::InvalidAreaSize);
    }
    if size.volume_u64() > MAX_SEARCHED_VOXELS {
        return Err(ToolInputError::BrushTooLarge);
    }
    let channel = ChannelId::Sdf.index();
    let depth = access
        .channel_depth(channel)
        .ok_or(ToolInputError::RequiresSdfChannel)?;
    if !access.is_area_editable(area) {
        return Err(ToolInputError::AreaNotEditable);
    }
    let volume = size.volume_u64() as usize;
    let (sx, sy, sz) = (size.x as usize, size.y as usize, size.z as usize);
    let mut distances: Vec<f32> = Vec::new();
    distances
        .try_reserve_exact(volume)
        .map_err(|_| ToolInputError::AllocationFailed)?;
    let mut labels: Vec<u32> = Vec::new();
    labels
        .try_reserve_exact(volume)
        .map_err(|_| ToolInputError::AllocationFailed)?;
    labels.resize(volume, 0);
    let mut frontier: Vec<usize> = Vec::new();

    // Distances over the box.
    for z in 0..size.z {
        for x in 0..size.x {
            for y in 0..size.y {
                distances.push(access.get_voxel_f(area.position + Vector3i::new(x, y, z), channel));
            }
        }
    }
    // One flood fill per island.
    let mut island_count: u32 = 0;
    for index in 0..volume {
        if distances[index] >= 0.0 || labels[index] != 0 {
            continue;
        }
        island_count += 1;
        let label = island_count;
        labels[index] = label;
        frontier
            .try_reserve(1)
            .map_err(|_| ToolInputError::AllocationFailed)?;
        frontier.push(index);
        while let Some(index) = frontier.pop() {
            let position = grid_position(index, size);
            let (x, y, z) = (
                position.x as usize,
                position.y as usize,
                position.z as usize,
            );
            // Face neighbours, each only when it is inside the box.
            for neighbour in [
                (y > 0).then(|| index - 1),
                (y + 1 < sy).then(|| index + 1),
                (x > 0).then(|| index - sy),
                (x + 1 < sx).then(|| index + sy),
                (z > 0).then(|| index - sx * sy),
                (z + 1 < sz).then(|| index + sx * sy),
            ]
            .into_iter()
            .flatten()
            {
                if distances[neighbour] < 0.0 && labels[neighbour] == 0 {
                    labels[neighbour] = label;
                    frontier
                        .try_reserve(1)
                        .map_err(|_| ToolInputError::AllocationFailed)?;
                    frontier.push(neighbour);
                }
            }
        }
    }
    if island_count == 0 {
        return Ok(Vec::new());
    }
    propagate_labels(&mut labels, size);

    // An island touching the border of the box may hang on to land outside
    // it: it stays.
    let mut bounds: Vec<Option<Bounds>> = Vec::new();
    bounds
        .try_reserve_exact(island_count as usize + 1)
        .map_err(|_| ToolInputError::AllocationFailed)?;
    bounds.resize(island_count as usize + 1, None);
    for z in 0..size.z {
        for x in 0..size.x {
            for y in 0..size.y {
                let position = Vector3i::new(x, y, z);
                let label = labels[grid_index(position, size)];
                if label == 0 {
                    continue;
                }
                let entry = &mut bounds[label as usize];
                if let Some(bounds) = entry.as_mut() {
                    bounds.include(position);
                } else {
                    *entry = Some(Bounds::around(position));
                }
            }
        }
    }
    let mut chunks: Vec<FloatingChunk> = Vec::new();
    for (label, bounds) in bounds.iter().enumerate().skip(1) {
        let Some(bounds) = bounds.filter(|bounds| bounds.is_inside(size)) else {
            continue;
        };
        let chunk_size = bounds.size() + Vector3i::splat(2 * CHUNK_PADDING);
        let position = area.position + bounds.min - Vector3i::splat(CHUNK_PADDING);
        let mut voxels = VoxelBuffer::with_size(chunk_size);
        voxels.set_channel_depth(channel, depth);
        let (cx, cy, cz) = (
            chunk_size.x as usize,
            chunk_size.y as usize,
            chunk_size.z as usize,
        );
        for z in 0..cz {
            for x in 0..cx {
                for y in 0..cy {
                    // The margin is empty space, whatever the volume holds:
                    // it may belong to another island.
                    let on_margin = x < CHUNK_PADDING as usize
                        || y < CHUNK_PADDING as usize
                        || z < CHUNK_PADDING as usize
                        || x + CHUNK_PADDING as usize >= cx
                        || y + CHUNK_PADDING as usize >= cy
                        || z + CHUNK_PADDING as usize >= cz;
                    let value = if on_margin {
                        SDF_FAR_OUTSIDE
                    } else {
                        // Where the volume has no voxel, the chunk is in
                        // empty space.
                        let distance = access.get_voxel_f(
                            position + Vector3i::new(x as i32, y as i32, z as i32),
                            channel,
                        );
                        if distance.is_finite() {
                            distance
                        } else {
                            SDF_FAR_OUTSIDE
                        }
                    };
                    voxels.set_voxel_f(value, x as i32, y as i32, z as i32, channel);
                }
            }
        }
        // Voxels of the other islands, inside the surroundings: emptied.
        for z in bounds.min.z..=bounds.max.z {
            for x in bounds.min.x..=bounds.max.x {
                for y in bounds.min.y..=bounds.max.y {
                    let other = labels[grid_index(Vector3i::new(x, y, z), size)];
                    if other != 0 && other != label as u32 {
                        voxels.set_voxel_f(
                            SDF_FAR_OUTSIDE,
                            CHUNK_PADDING + x - bounds.min.x,
                            CHUNK_PADDING + y - bounds.min.y,
                            CHUNK_PADDING + z - bounds.min.z,
                            channel,
                        );
                    }
                }
            }
        }
        chunks
            .try_reserve(1)
            .map_err(|_| ToolInputError::AllocationFailed)?;
        chunks.push(FloatingChunk { voxels, position });
    }
    if chunks.is_empty() {
        return Ok(chunks);
    }

    // Remove the taken islands: their solid voxels become empty space.
    for index in 0..volume {
        let label = labels[index];
        if label == 0
            || distances[index] > 0.0
            || !bounds[label as usize].is_some_and(|bounds| bounds.is_inside(size))
        {
            continue;
        }
        access.set_voxel_f(
            area.position + grid_position(index, size),
            channel,
            SDF_FAR_OUTSIDE,
        );
    }
    access.post_edit(area);
    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edition::voxel_tool::{BufferToolAccess, VoxelToolOps, VoxelToolState};
    use crate::storage::voxel_buffer::SDF_FAR_INSIDE;
    use crate::storage::ChannelDepth;

    const SDF: usize = ChannelId::Sdf.index();

    fn sdf_buffer(size: i32) -> VoxelBuffer {
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(size));
        buffer.set_channel_depth(SDF, ChannelDepth::Bit32);
        buffer.clear_channel_f(SDF, SDF_FAR_OUTSIDE);
        buffer
    }

    /// Solid inside a sphere, leaving its outside alone.
    fn add_sphere(buffer: &mut VoxelBuffer, center: Vector3i, radius: i32) {
        for z in -radius..=radius {
            for y in -radius..=radius {
                for x in -radius..=radius {
                    if x * x + y * y + z * z <= radius * radius {
                        buffer.set_voxel_f(
                            SDF_FAR_INSIDE,
                            center.x + x,
                            center.y + y,
                            center.z + z,
                            SDF,
                        );
                    }
                }
            }
        }
    }

    fn is_solid(buffer: &VoxelBuffer, position: Vector3i) -> bool {
        buffer.get_voxel_f(position.x, position.y, position.z, SDF) < 0.0
    }

    /// Which voxels of a cube of `size` are solid, indexed like the scan.
    fn solid_voxels(buffer: &VoxelBuffer, size: i32) -> Vec<bool> {
        (0..size)
            .flat_map(|z| {
                (0..size).flat_map(move |x| {
                    (0..size).map(move |y| is_solid(buffer, Vector3i::new(x, y, z)))
                })
            })
            .collect()
    }

    fn within(position: Vector3i, center: Vector3i, radius: i32) -> bool {
        let offset = position - center;
        offset.x * offset.x + offset.y * offset.y + offset.z * offset.z <= radius * radius
    }

    /// The tool keeps its default channel, which is not the SDF one: the
    /// search must work on the SDF channel anyway.
    fn separate(
        buffer: &mut VoxelBuffer,
        area: &Box3i,
    ) -> Result<Vec<FloatingChunk>, ToolInputError> {
        let state = VoxelToolState::default();
        let mut access = BufferToolAccess::new(buffer);
        VoxelToolOps::new(&state, &mut access).separate_floating_chunks(area)
    }

    #[test]
    fn islands_wholly_inside_the_box_are_taken_and_the_others_stay() {
        let mut buffer = sdf_buffer(32);
        // Ground across the bottom of the box: it reaches the border, and
        // may continue outside, so it stays.
        for z in 0..32 {
            for x in 0..32 {
                for y in 0..4 {
                    buffer.set_voxel_f(SDF_FAR_INSIDE, x, y, z, SDF);
                }
            }
        }
        let floating = [Vector3i::new(8, 20, 8), Vector3i::new(22, 20, 22)];
        for center in floating {
            add_sphere(&mut buffer, center, 3);
        }
        // Reaching the top border of the box: it may hang on to land above.
        add_sphere(&mut buffer, Vector3i::new(22, 28, 8), 3);
        let before = solid_voxels(&buffer, 32);

        let area = Box3i::new(Vector3i::zero(), Vector3i::splat(32));
        let chunks = separate(&mut buffer, &area).unwrap();
        // Radius 3, one voxel of grown label, two of margin.
        let positions: Vec<Vector3i> = chunks.iter().map(|chunk| chunk.position).collect();
        assert_eq!(
            positions,
            vec![
                floating[0] - Vector3i::splat(6),
                floating[1] - Vector3i::splat(6)
            ]
        );
        for chunk in &chunks {
            assert_eq!(chunk.voxels.size(), Vector3i::splat(13));
            assert!(
                is_solid(&chunk.voxels, Vector3i::splat(6)),
                "the island is in its chunk"
            );
            assert!(
                !is_solid(&chunk.voxels, Vector3i::new(10, 6, 6)),
                "and only the island"
            );
        }
        // The taken islands left the volume, and nothing else changed.
        for z in 0..32 {
            for x in 0..32 {
                for y in 0..32 {
                    let position = Vector3i::new(x, y, z);
                    let taken = floating.iter().any(|center| within(position, *center, 3));
                    assert_eq!(
                        is_solid(&buffer, position),
                        before[grid_index(position, Vector3i::splat(32))] && !taken,
                        "{position:?}"
                    );
                }
            }
        }
        assert!(!is_solid(&buffer, floating[0]));
        assert!(
            is_solid(&buffer, Vector3i::new(22, 28, 8)),
            "the island at the border stays"
        );
        assert!(
            is_solid(&buffer, Vector3i::new(16, 2, 16)),
            "the ground stays"
        );
    }

    #[test]
    fn close_islands_are_taken_apart_without_sharing_voxels() {
        let mut buffer = sdf_buffer(32);
        // Two voxels apart: the first chunk's margin reaches into the second.
        let first = Vector3i::new(10, 16, 10);
        let second = Vector3i::new(16, 16, 10);
        add_sphere(&mut buffer, first, 2);
        add_sphere(&mut buffer, second, 2);

        let area = Box3i::new(Vector3i::zero(), Vector3i::splat(32));
        let chunks = separate(&mut buffer, &area).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].position, first - Vector3i::splat(5));
        assert_eq!(chunks[0].voxels.size(), Vector3i::splat(11));
        // The first island's grown label took the voxel between them, so
        // the second starts one further.
        assert_eq!(chunks[1].position, second - Vector3i::new(4, 5, 5));
        assert_eq!(chunks[1].voxels.size(), Vector3i::new(10, 11, 11));
        for position in [Vector3i::new(9, 5, 5), Vector3i::new(10, 5, 5)] {
            assert!(
                !is_solid(&chunks[0].voxels, position),
                "the other island is not in the first chunk: {position:?}"
            );
        }
        assert!(is_solid(&chunks[0].voxels, Vector3i::splat(5)));
        assert!(is_solid(&chunks[1].voxels, Vector3i::splat(5)));
        assert!(!is_solid(&buffer, first) && !is_solid(&buffer, second));
    }

    #[test]
    fn what_cannot_be_searched_is_reported() {
        let mut buffer = sdf_buffer(72);
        let island = Vector3i::new(40, 40, 40);
        add_sphere(&mut buffer, island, 3);

        // A box reaching outside the volume is refused as a whole: the island
        // inside its reachable part stays too.
        let straddling = Box3i::new(Vector3i::splat(36), Vector3i::splat(40));
        assert!(matches!(
            separate(&mut buffer, &straddling),
            Err(ToolInputError::AreaNotEditable)
        ));
        // A box without volume cannot be searched.
        assert!(matches!(
            separate(
                &mut buffer,
                &Box3i::new(Vector3i::zero(), Vector3i::new(4, 0, 4))
            ),
            Err(ToolInputError::InvalidAreaSize)
        ));
        // Larger than the scan is meant for.
        assert!(matches!(
            separate(
                &mut buffer,
                &Box3i::new(Vector3i::zero(), Vector3i::new(64, 64, 65))
            ),
            Err(ToolInputError::BrushTooLarge)
        ));
        assert!(
            is_solid(&buffer, island),
            "a refused search leaves the volume alone"
        );

        // 64³ voxels are the most the scan covers, and enough for the island.
        let largest = Box3i::new(Vector3i::zero(), Vector3i::splat(64));
        assert_eq!(separate(&mut buffer, &largest).unwrap().len(), 1);
        assert!(!is_solid(&buffer, island));
        // Nothing solid left in the box: nothing to take.
        assert!(separate(&mut buffer, &largest).unwrap().is_empty());
    }
}
