//! Grid A* for agents walking on top of solid voxel surfaces.
//!
//! Port of upstream `util/a_star_grid_3d.cpp` and of its voxel specialization
//! `terrain/voxel_a_star_grid_3d.cpp`, which upstream keeps in the Godot
//! module. Both halves are engine-agnostic here.
//!
//! The search can run step by step, and reads the terrain only through
//! [`SolidSource`]. The voxel source caches solid bits in 4³ chunks, so each
//! chunk of the storage is read once per search.
//!
//! Two details differ from upstream on purpose. The open list is ordered by
//! lowest estimated cost first: upstream's comparator is inverted and expands
//! the worst candidate first, which its author flagged as unintended. And a
//! path lists the first step after the start up to and including the target,
//! where upstream's lists the start up to the step before the target.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

use crate::math::vector3::math as v3;
use crate::math::{conv, funcs, Box3i, Vector3f, Vector3i};

use super::VoxelTerrainDataView;

/// Tells whether the voxel at `pos` blocks an agent.
pub trait SolidSource {
    fn is_solid(&mut self, pos: Vector3i) -> bool;
}

/// Why a search could not run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchError {
    /// The search region has a negative extent.
    InvalidRegion,
    /// An endpoint lies outside the search region.
    EndpointOutsideRegion,
}

const NO_CAME_FROM: u32 = u32::MAX;

/// Cost never reached by a path inside the region; stands in for "infinite".
const UNREACHED: f32 = 999_999_999.0;

#[derive(Debug, Clone, Copy)]
struct Point {
    position: Vector3i,
    /// Cost travelled along the best path so far.
    gscore: f32,
    /// `gscore` plus the estimated cost left to the target.
    fscore: f32,
    came_from: u32,
    in_open_set: bool,
}

/// An entry of the open list. Costs are compared by their bit pattern, which
/// orders floats totally; they are finite, so this matches numeric order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OpenEntry {
    fscore_bits: u32,
    index: u32,
}

impl Ord for OpenEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.fscore_bits.cmp(&other.fscore_bits)
    }
}

impl PartialOrd for OpenEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Step-by-step A* over a voxel grid.
///
/// Agents are boxes of [`Self::set_agent_size`] voxels that stand on solid
/// voxels, move along the eight horizontal directions, climb one voxel and
/// fall up to [`Self::set_max_fall_height`] voxels.
pub struct AStarGrid3D<S> {
    source: S,
    agent_size: Vector3f,
    max_fall_height: i32,
    max_path_cost: f32,
    region: Box3i,
    target: Vector3i,
    start_index: u32,
    running: bool,
    points: Vec<Point>,
    points_map: HashMap<Vector3i, u32>,
    open: BinaryHeap<Reverse<OpenEntry>>,
    path: Vec<Vector3i>,
}

impl<S: SolidSource> AStarGrid3D<S> {
    /// A grid reading solidity from `source`, with upstream's defaults: a
    /// player 2 voxels tall and 1 wide, falling at most 3 voxels, and paths
    /// costing at most 1000.
    pub fn new(source: S) -> Self {
        Self {
            source,
            agent_size: Vector3f::new(0.8, 1.8, 0.8),
            max_fall_height: 3,
            max_path_cost: 1000.0,
            region: Box3i::default(),
            target: Vector3i::zero(),
            start_index: NO_CAME_FROM,
            running: false,
            points: Vec::new(),
            points_map: HashMap::new(),
            open: BinaryHeap::new(),
            path: Vec::new(),
        }
    }

    /// Size of the agent in voxels. It is moved so its odd extents center on
    /// voxel corners. Returns `false` for a non-positive or non-finite size.
    pub fn set_agent_size(&mut self, size: Vector3f) -> bool {
        if !size.x.is_finite()
            || !size.y.is_finite()
            || !size.z.is_finite()
            || size.x <= 0.0
            || size.y <= 0.0
            || size.z <= 0.0
        {
            return false;
        }
        self.agent_size = size;
        true
    }

    /// Size of the agent in voxels.
    pub fn agent_size(&self) -> Vector3f {
        self.agent_size
    }

    /// How far the agent may fall, in voxels (at least 0).
    pub fn set_max_fall_height(&mut self, height: i32) {
        self.max_fall_height = height.max(0);
    }

    /// How far the agent may fall, in voxels.
    pub fn max_fall_height(&self) -> i32 {
        self.max_fall_height
    }

    /// Greatest cost a path may have; cost is distance, so this bounds path
    /// length (at least 0, and finite).
    pub fn set_max_path_cost(&mut self, cost: f32) {
        if cost.is_finite() {
            self.max_path_cost = cost.max(0.0);
        }
    }

    /// Greatest cost a path may have.
    pub fn max_path_cost(&self) -> f32 {
        self.max_path_cost
    }

    /// Volume the search stays inside. Returns `false` for a negative extent.
    pub fn set_region(&mut self, region: Box3i) -> bool {
        if region.size.x < 0 || region.size.y < 0 || region.size.z < 0 {
            return false;
        }
        self.region = region;
        true
    }

    /// Volume the search stays inside.
    pub fn region(&self) -> Box3i {
        self.region
    }

    /// Underlying solidity source.
    pub fn source(&mut self) -> &mut S {
        &mut self.source
    }

    /// Begin a search from `from_position` to `target_position`. Both are
    /// air voxels an agent can stand in.
    pub fn start(
        &mut self,
        from_position: Vector3i,
        target_position: Vector3i,
    ) -> Result<(), SearchError> {
        self.clear();
        self.target = target_position;
        if self.region.size.x < 0 || self.region.size.y < 0 || self.region.size.z < 0 {
            return Err(SearchError::InvalidRegion);
        }
        if !self.region.contains_point(from_position)
            || !self.region.contains_point(target_position)
        {
            return Err(SearchError::EndpointOutsideRegion);
        }
        let Ok(index) = u32::try_from(self.points.len()) else {
            return Ok(());
        };
        self.points.push(Point {
            position: from_position,
            gscore: 0.0,
            fscore: self.heuristic(from_position, target_position),
            came_from: NO_CAME_FROM,
            in_open_set: true,
        });
        self.start_index = index;
        self.points_map.insert(from_position, index);
        self.open.push(Reverse(OpenEntry {
            fscore_bits: self.points[index as usize].fscore.to_bits(),
            index,
        }));
        self.running = true;
        Ok(())
    }

    /// Expand one point. Returns `false` once the search is over.
    pub fn step(&mut self) -> bool {
        if !self.running {
            return false;
        }
        let Some(current_index) = self.pop_open() else {
            // Nothing left to expand: no path.
            self.running = false;
            self.path.clear();
            return false;
        };
        let current = self.points[current_index as usize];
        if current.position == self.target {
            self.reconstruct_path(current_index);
            self.running = false;
            return false;
        }
        self.points[current_index as usize].in_open_set = false;

        let mut neighbors = Vec::with_capacity(10);
        self.neighbor_positions(current.position, &mut neighbors);
        for npos in neighbors {
            let neighbor_index = match self.points_map.get(&npos) {
                Some(&index) => index,
                None => {
                    let Ok(index) = u32::try_from(self.points.len()) else {
                        continue;
                    };
                    self.points.push(Point {
                        position: npos,
                        gscore: UNREACHED,
                        fscore: 0.0,
                        came_from: NO_CAME_FROM,
                        in_open_set: false,
                    });
                    self.points_map.insert(npos, index);
                    index
                }
            };
            let offset = npos - current.position;
            let edge_cost = v3::length(conv::vec3i_to_vec3f(offset));
            let tentative_gscore = current.gscore + edge_cost;
            let remaining = self.heuristic(npos, self.target);
            let neighbor = &mut self.points[neighbor_index as usize];
            // The epsilon absorbs float error, which could otherwise revisit
            // every node and double the search time.
            if tentative_gscore + 0.001 < neighbor.gscore && tentative_gscore < self.max_path_cost {
                neighbor.came_from = current_index;
                neighbor.gscore = tentative_gscore;
                neighbor.fscore = tentative_gscore + remaining;
                self.open.push(Reverse(OpenEntry {
                    fscore_bits: neighbor.fscore.to_bits(),
                    index: neighbor_index,
                }));
                neighbor.in_open_set = true;
            }
        }
        self.running
    }

    /// Whether a search started with [`Self::start`] is not finished.
    pub fn is_running(&self) -> bool {
        self.running
    }

    /// Path found by the last finished search: every step from the one after
    /// the start up to the target. Empty when there is no path.
    pub fn path(&self) -> &[Vector3i] {
        &self.path
    }

    /// Forgets the last search.
    pub fn clear(&mut self) {
        self.open.clear();
        self.points_map.clear();
        self.points.clear();
        self.path.clear();
        self.running = false;
    }

    /// Positions expanded or considered so far, in no particular order.
    pub fn debug_visited_positions(&self) -> impl Iterator<Item = Vector3i> + '_ {
        self.points_map.keys().copied()
    }

    /// The point the next [`Self::step`] expands, if there is one.
    pub fn debug_next_step_point(&self) -> Option<Vector3i> {
        self.open
            .iter()
            .map(|Reverse(entry)| entry)
            .find(|entry| {
                let point = &self.points[entry.index as usize];
                point.in_open_set && point.fscore.to_bits() == entry.fscore_bits
            })
            .map(|entry| self.points[entry.index as usize].position)
    }

    /// Take the cheapest open point, skipping entries made stale by a better
    /// route to the same point.
    fn pop_open(&mut self) -> Option<u32> {
        loop {
            let Reverse(entry) = self.open.pop()?;
            let point = &self.points[usize::try_from(entry.index).ok()?];
            if point.in_open_set && point.fscore.to_bits() == entry.fscore_bits {
                return Some(entry.index);
            }
        }
    }

    fn heuristic(&self, pos: Vector3i, target: Vector3i) -> f32 {
        // Manhattan distance.
        let diff = target - pos;
        (diff.x.abs() + diff.y.abs() + diff.z.abs()) as f32
    }

    /// Whether solid ground is within the fall height below `pos`.
    fn is_ground_close_enough(&mut self, pos: Vector3i) -> bool {
        for i in 0..self.max_fall_height {
            let below = pos - Vector3i::new(0, i + 1, 0);
            if !self.region.contains_point(below) {
                return false;
            }
            if self.source.is_solid(below) {
                return true;
            }
        }
        false
    }

    /// Whether an agent centered at `pos`, of half-size `extents`, fits
    /// inside the region without touching solid voxels.
    fn fits(&mut self, pos: Vector3f, extents: Vector3f) -> bool {
        let minimum = conv::floor_to_int(pos - extents);
        let maximum = conv::ceil_to_int(pos + extents);
        let cells = Box3i::from_min_max(minimum, maximum).clipped(self.region);
        let source = &mut self.source;
        cells.all_cells_match(|cell| !source.is_solid(cell))
    }

    /// Horizontal neighbors, in upstream's order.
    const DIRECTIONS_2D: [Vector3i; 8] = [
        Vector3i::new(-1, 0, -1),
        Vector3i::new(0, 0, -1),
        Vector3i::new(1, 0, -1),
        Vector3i::new(-1, 0, 0),
        Vector3i::new(1, 0, 0),
        Vector3i::new(-1, 0, 1),
        Vector3i::new(0, 0, 1),
        Vector3i::new(1, 0, 1),
    ];

    /// Positions an agent at `pos` may move to.
    fn neighbor_positions(&mut self, pos: Vector3i, out: &mut Vec<Vector3i>) {
        out.clear();
        let below = pos - Vector3i::new(0, 1, 0);
        let standing = self.source.is_solid(below);
        let mut may_jump = false;

        for direction in Self::DIRECTIONS_2D {
            let npos = pos + direction;
            if !self.region.contains_point(npos) {
                continue;
            }
            if self.source.is_solid(npos) {
                may_jump = true;
                continue;
            }
            if !standing {
                // Airborne: only land on ground.
                let npos_below = npos - Vector3i::new(0, 1, 0);
                if !self.region.contains_point(npos_below) || !self.source.is_solid(npos_below) {
                    continue;
                }
            }
            if !self.is_ground_close_enough(npos) {
                continue;
            }
            out.push(npos);
        }

        if may_jump && standing {
            let above = pos + Vector3i::new(0, 1, 0);
            if self.region.contains_point(above) {
                out.push(above);
            }
        }
        if !standing {
            // Falling.
            if self.region.contains_point(below) {
                out.push(below);
            }
        }

        // The agent must fit in the target cell, and between it and this one.
        // Odd extents are centered on voxel corners rather than centers.
        let fitting_offset = Vector3f::new(
            (self.agent_size.x.trunc() as i32 & 1) as f32 * 0.5,
            (self.agent_size.y.trunc() as i32 & 1) as f32 * 0.5,
            (self.agent_size.z.trunc() as i32 & 1) as f32 * 0.5,
        );
        let half = self.agent_size * 0.5;
        out.retain(|&npos| {
            let center = conv::vec3i_to_vec3f(npos) + Vector3f::splat(0.5) + fitting_offset;
            if !self.fits(center, half) {
                return false;
            }
            let midpoint = conv::vec3i_to_vec3f(pos + npos + Vector3i::splat(1)) * 0.5;
            self.fits(midpoint + fitting_offset, half)
        });
    }

    /// Walk the `came_from` chain back to the start and reverse it.
    fn reconstruct_path(&mut self, end_index: u32) {
        self.path.clear();
        self.path.push(self.points[end_index as usize].position);
        let mut index = end_index;
        while index != self.start_index {
            let Some(point) = usize::try_from(index)
                .ok()
                .and_then(|index| self.points.get(index))
            else {
                break;
            };
            index = point.came_from;
            if index == NO_CAME_FROM {
                break;
            }
            // Upstream gives up past this many steps.
            if self.path.len() >= 10_000 {
                break;
            }
            if index != self.start_index {
                self.path.push(self.points[index as usize].position);
            }
        }
        self.path.reverse();
    }
}

/// Solid voxels of a paged terrain: any non-zero value of one channel.
///
/// Solidity is cached in [`CHUNK_SIZE`]³ chunks of bits, loaded the first time
/// a search reads them.
pub struct VoxelSolidSource {
    data: VoxelTerrainDataView,
    channel: usize,
    region: Box3i,
    cache_size: Vector3i,
    /// One bit per voxel of a chunk, in ZXY order.
    chunks: Vec<u64>,
    chunks_loaded: Vec<bool>,
}

/// Edge of a solidity cache chunk, in voxels.
pub const CHUNK_SIZE: i32 = 4;
const CHUNK_SIZE_PO2: u32 = 2;

impl VoxelSolidSource {
    /// Read solidity from `channel` of the terrain's level-0 blocks.
    pub fn new(data: VoxelTerrainDataView, channel: usize) -> Self {
        Self {
            data,
            channel,
            region: Box3i::default(),
            cache_size: Vector3i::zero(),
            chunks: Vec::new(),
            chunks_loaded: Vec::new(),
        }
    }

    /// Forget cached chunks and cover `region`.
    pub fn init_cache(&mut self, region: Box3i) {
        self.region = region;
        self.cache_size = Vector3i::new(
            funcs::ceildiv(region.size.x, CHUNK_SIZE),
            funcs::ceildiv(region.size.y, CHUNK_SIZE),
            funcs::ceildiv(region.size.z, CHUNK_SIZE),
        );
        let count = usize::try_from(self.cache_size.volume_u64()).unwrap_or(usize::MAX);
        self.chunks.clear();
        self.chunks.resize(count, 0);
        self.chunks_loaded.clear();
        self.chunks_loaded.resize(count, false);
    }

    fn load_chunk(&mut self, chunk_index: usize) -> u64 {
        let mut bits = 0u64;
        let chunk_pos = Vector3i::new(
            (chunk_index % self.cache_size.x as usize) as i32,
            ((chunk_index / self.cache_size.x as usize) % self.cache_size.y as usize) as i32,
            (chunk_index / (self.cache_size.x * self.cache_size.y) as usize) as i32,
        );
        let origin = (chunk_pos << CHUNK_SIZE_PO2) + self.region.position;
        let block_shift = u32::from(self.data.block_size_po2());
        let channel = self.channel;
        for z in 0..CHUNK_SIZE {
            for y in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    let position = origin + Vector3i::new(x, y, z);
                    let block_position = position >> block_shift;
                    let local = position & ((1 << block_shift) - 1);
                    let solid = self
                        .data
                        .with_resident_voxels(block_position, 0, |voxels| {
                            voxels.get_voxel(local.x, local.y, local.z, channel) != 0
                        })
                        .unwrap_or(false);
                    if solid {
                        bits |= 1 << (x + y * CHUNK_SIZE + z * CHUNK_SIZE * CHUNK_SIZE);
                    }
                }
            }
        }
        self.chunks[chunk_index] = bits;
        self.chunks_loaded[chunk_index] = true;
        bits
    }
}

impl SolidSource for VoxelSolidSource {
    fn is_solid(&mut self, pos: Vector3i) -> bool {
        let relative = pos - self.region.position;
        let chunk_pos = relative >> CHUNK_SIZE_PO2;
        let in_cache = (0..self.cache_size.x).contains(&chunk_pos.x)
            && (0..self.cache_size.y).contains(&chunk_pos.y)
            && (0..self.cache_size.z).contains(&chunk_pos.z);
        if !in_cache {
            return false;
        }
        let chunk_index = zxy_index(chunk_pos, self.cache_size);
        let bits = if self.chunks_loaded[chunk_index] {
            self.chunks[chunk_index]
        } else {
            self.load_chunk(chunk_index)
        };
        let local = relative & ((1 << CHUNK_SIZE_PO2) - 1);
        (bits >> (local.x + local.y * CHUNK_SIZE + local.z * CHUNK_SIZE * CHUNK_SIZE)) & 1 != 0
    }
}

/// [`AStarGrid3D`] over a terrain's Type channel.
pub struct VoxelAStarGrid3D {
    grid: AStarGrid3D<VoxelSolidSource>,
}

impl VoxelAStarGrid3D {
    /// Search `data`, where any non-zero value of `channel` is solid.
    pub fn new(data: VoxelTerrainDataView, channel: usize) -> Self {
        Self {
            grid: AStarGrid3D::new(VoxelSolidSource::new(data, channel)),
        }
    }

    /// See [`AStarGrid3D::set_region`]. Also resets the solidity cache.
    pub fn set_region(&mut self, region: Box3i) -> bool {
        if !self.grid.set_region(region) {
            return false;
        }
        self.grid.source().init_cache(region);
        true
    }

    /// See [`AStarGrid3D::start`].
    pub fn start(
        &mut self,
        from_position: Vector3i,
        target_position: Vector3i,
    ) -> Result<(), SearchError> {
        self.grid.start(from_position, target_position)
    }

    /// See [`AStarGrid3D::step`].
    pub fn step(&mut self) -> bool {
        self.grid.step()
    }

    /// See [`AStarGrid3D::is_running`].
    pub fn is_running(&self) -> bool {
        self.grid.is_running()
    }

    /// See [`AStarGrid3D::path`].
    pub fn path(&self) -> &[Vector3i] {
        self.grid.path()
    }

    /// See [`AStarGrid3D::debug_visited_positions`].
    pub fn debug_visited_positions(&self) -> impl Iterator<Item = Vector3i> + '_ {
        self.grid.debug_visited_positions()
    }

    /// See [`AStarGrid3D::set_agent_size`].
    pub fn set_agent_size(&mut self, size: Vector3f) -> bool {
        self.grid.set_agent_size(size)
    }

    /// See [`AStarGrid3D::set_max_fall_height`].
    pub fn set_max_fall_height(&mut self, height: i32) {
        self.grid.set_max_fall_height(height);
    }

    /// See [`AStarGrid3D::set_max_path_cost`].
    pub fn set_max_path_cost(&mut self, cost: f32) {
        self.grid.set_max_path_cost(cost);
    }

    /// Run a search to completion and return its path, empty when there is
    /// none. See [`AStarGrid3D::start`] for the error cases.
    pub fn find_path(
        &mut self,
        from_position: Vector3i,
        target_position: Vector3i,
    ) -> Result<Vec<Vector3i>, SearchError> {
        self.start(from_position, target_position)?;
        while self.step() {}
        Ok(self.grid.path.to_vec())
    }
}

/// Index of `pos` in a ZXY-ordered grid of `size` cells. `pos` is assumed to
/// be inside the grid.
fn zxy_index(pos: Vector3i, size: Vector3i) -> usize {
    (pos.x + pos.y * size.x + pos.z * size.x * size.y) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::MeshingDependency;
    use crate::generators::simple::Flat;
    use crate::meshers::TransvoxelMesher;
    use crate::storage::{ChannelId, VoxelData};
    use crate::streams::MemoryStream;
    use crate::terrain::{MeshDemand, ViewerUpdate, VoxelTerrainCore};
    use std::sync::Arc;

    /// Solid voxels decided by a predicate.
    struct Predicate<F: FnMut(Vector3i) -> bool>(F);

    impl<F: FnMut(Vector3i) -> bool> SolidSource for Predicate<F> {
        fn is_solid(&mut self, pos: Vector3i) -> bool {
            (self.0)(pos)
        }
    }

    /// Flat ground at `y < 0`, plus `extra` solid voxels.
    fn ground(extra: impl Fn(Vector3i) -> bool + Copy) -> impl FnMut(Vector3i) -> bool + Copy {
        move |pos| pos.y < 0 || extra(pos)
    }

    fn find(
        source: impl FnMut(Vector3i) -> bool,
        from: Vector3i,
        to: Vector3i,
        region: Box3i,
    ) -> Result<Vec<Vector3i>, SearchError> {
        let mut grid = AStarGrid3D::new(Predicate(source));
        assert!(grid.set_region(region));
        grid.start(from, to)?;
        while grid.step() {}
        Ok(grid.path().to_vec())
    }

    fn wide() -> Box3i {
        Box3i::from_min_max(Vector3i::new(-10, -10, -10), Vector3i::new(11, 10, 11))
    }

    #[test]
    fn walks_in_a_straight_line_over_flat_ground() {
        let path = find(
            ground(|_| false),
            Vector3i::new(0, 0, 0),
            Vector3i::new(5, 0, 0),
            wide(),
        )
        .unwrap();
        assert_eq!(
            path,
            (1..=5).map(|x| Vector3i::new(x, 0, 0)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn steps_onto_one_voxel_walls_and_not_two_voxel_walls() {
        // A wall one voxel high across the region.
        let low_wall = ground(|pos| pos.y == 0 && pos.x == 2);
        let path = find(
            low_wall,
            Vector3i::new(0, 0, 0),
            Vector3i::new(5, 0, 0),
            wide(),
        )
        .unwrap();
        assert_eq!(path.len(), 7, "{path:?}");
        assert_eq!(path[1], Vector3i::new(1, 1, 0), "{path:?}");
        assert_eq!(path[2], Vector3i::new(2, 1, 0), "{path:?}");
        assert_eq!(path[3], Vector3i::new(3, 1, 0), "{path:?}");
        assert_eq!(path[4], Vector3i::new(3, 0, 0), "{path:?}");

        // Two voxels high cannot be climbed.
        let high_wall = ground(|pos| (0..2).contains(&pos.y) && pos.x == 2);
        assert!(find(
            high_wall,
            Vector3i::new(0, 0, 0),
            Vector3i::new(5, 0, 0),
            wide()
        )
        .unwrap()
        .is_empty());
    }

    #[test]
    fn falls_off_ledges() {
        // A platform up to x = 0, two voxels above the ground.
        let terrain = |pos: Vector3i| pos.y < -2 || (pos.y == -1 && pos.x <= 0);
        let path = find(
            terrain,
            Vector3i::new(0, 0, 0),
            Vector3i::new(3, -2, 0),
            wide(),
        )
        .unwrap();
        assert_eq!(
            path,
            vec![
                Vector3i::new(1, 0, 0),
                Vector3i::new(1, -1, 0),
                Vector3i::new(1, -2, 0),
                Vector3i::new(2, -2, 0),
                Vector3i::new(3, -2, 0),
            ]
        );

        // Four voxels down is too far to step off: the agent stays put.
        let too_far = |pos: Vector3i| pos.y < -5 || (pos.y == -1 && pos.x <= 0);
        assert!(find(
            too_far,
            Vector3i::new(0, 0, 0),
            Vector3i::new(3, -4, 0),
            wide()
        )
        .unwrap()
        .is_empty());
    }

    #[test]
    fn the_agent_must_fit_under_ceilings() {
        // Ground with a ceiling leaving one voxel of room: too low for the
        // default agent, wherever it goes.
        let tunnel = |pos: Vector3i| pos.y < 0 || pos.y >= 1;
        assert!(find(
            tunnel,
            Vector3i::new(0, 0, 0),
            Vector3i::new(5, 0, 0),
            wide()
        )
        .unwrap()
        .is_empty());

        // An agent one voxel tall fits.
        let mut grid = AStarGrid3D::new(Predicate(tunnel));
        assert!(grid.set_agent_size(Vector3f::splat(0.9)));
        assert!(grid.set_region(wide()));
        grid.start(Vector3i::new(0, 0, 0), Vector3i::new(5, 0, 0))
            .unwrap();
        while grid.step() {}
        assert_eq!(grid.path().len(), 5);
    }

    #[test]
    fn endpoints_outside_the_region_are_reported() {
        let mut grid = AStarGrid3D::new(Predicate(ground(|_| false)));
        assert!(!grid.set_region(Box3i::new(Vector3i::zero(), Vector3i::new(-1, 1, 1))));
        // The ground below the agent is part of the region.
        assert!(grid.set_region(Box3i::new(Vector3i::new(0, -2, 0), Vector3i::splat(4))));
        assert_eq!(
            grid.start(Vector3i::new(-1, 0, 0), Vector3i::new(2, 0, 0)),
            Err(SearchError::EndpointOutsideRegion)
        );
        assert_eq!(
            grid.start(Vector3i::new(1, 0, 0), Vector3i::new(9, 0, 0)),
            Err(SearchError::EndpointOutsideRegion)
        );
        assert!(!grid.is_running());
        assert!(grid.path().is_empty());

        // Inside the region, the search runs and remembers what it visited.
        grid.start(Vector3i::new(1, 0, 0), Vector3i::new(3, 0, 0))
            .unwrap();
        assert!(grid.is_running());
        while grid.step() {}
        assert_eq!(grid.path().len(), 2);
        // Both endpoints and the neighbors the search looked at.
        let visited: Vec<_> = grid.debug_visited_positions().collect();
        assert!(visited.contains(&Vector3i::new(1, 0, 0)));
        assert!(visited.contains(&Vector3i::new(3, 0, 0)));
        assert!(visited.len() > 3);
        grid.clear();
        assert_eq!(grid.debug_visited_positions().count(), 0);
    }

    #[test]
    fn paths_are_contiguous_and_cost_bounded() {
        // A checkerboard of pillars leaves a maze with only diagonal moves
        // and jumps available.
        let pillars =
            ground(|pos| pos.y == 0 && pos.x.rem_euclid(2) == 0 && pos.z.rem_euclid(2) == 0);
        let path = find(
            pillars,
            Vector3i::new(1, 0, 1),
            Vector3i::new(7, 0, 7),
            wide(),
        )
        .unwrap();
        assert!(!path.is_empty());
        let mut previous = Vector3i::new(1, 0, 1);
        for position in path {
            let step = position - previous;
            assert!(step.x.abs() <= 1 && step.y.abs() <= 1 && step.z.abs() <= 1);
            assert!(
                step.y >= 0 || step.x == 0 && step.z == 0,
                "falls are vertical"
            );
            previous = position;
        }
        assert_eq!(previous, Vector3i::new(7, 0, 7));

        // With a cost below the shortest path's, nothing is found.
        let mut grid = AStarGrid3D::new(Predicate(ground(|_| false)));
        grid.set_region(wide());
        grid.set_max_path_cost(3.0);
        grid.start(Vector3i::new(0, 0, 0), Vector3i::new(5, 0, 0))
            .unwrap();
        while grid.step() {}
        assert!(grid.path().is_empty());
    }

    #[test]
    fn voxel_source_caches_the_terrain_type_channel() {
        let mut data = VoxelData::new();
        data.set_bounds(Box3i::new(Vector3i::splat(-1024), Vector3i::splat(2048)));
        let generator: Arc<dyn crate::generators::base::VoxelGenerator> = Arc::new(Flat::default());
        data.set_generator(Some(generator.clone()));
        let meshing = MeshingDependency::new(Arc::new(TransvoxelMesher::new()), Some(generator));
        let mut core = VoxelTerrainCore::new(data, Arc::new(MemoryStream::new()), meshing);
        let viewer = ViewerUpdate {
            id: 1,
            world_position_voxels: Vector3i::zero(),
            horizontal_view_distance_voxels: 48,
            vertical_view_distance_voxels: 48,
            demand: MeshDemand {
                visuals: true,
                collisions: false,
            },
        };
        for _ in 0..400 {
            let _ = core.try_process(&[viewer]).expect("tick");
            core.wait_for_pending_tasks();
            std::thread::sleep(std::time::Duration::from_millis(1));
            if core.data().resident_block_count(0) >= 27 {
                break;
            }
        }
        let type_channel = ChannelId::Type.index();
        // Build a floor and a wall with single-voxel edits.
        for x in -4..=4 {
            for z in -4..=4 {
                core.try_edit_voxel(1, Vector3i::new(x, 1, z), type_channel)
                    .unwrap()
                    .unwrap();
            }
        }
        for z in -4..=4 {
            core.try_edit_voxel(1, Vector3i::new(3, 2, z), type_channel)
                .unwrap()
                .unwrap();
        }

        let region = Box3i::from_min_max(Vector3i::new(-4, 0, -4), Vector3i::new(5, 5, 5));
        let mut source = VoxelSolidSource::new(core.data(), type_channel);
        source.init_cache(region);
        for position in region.iter_cells() {
            let block_position = position >> 4;
            let local = position & 15;
            let expected = core
                .data()
                .with_resident_voxels(block_position, 0, |voxels| {
                    voxels.get_voxel(local.x, local.y, local.z, type_channel) != 0
                })
                .unwrap_or(false);
            assert_eq!(source.is_solid(position), expected, "{position:?}");
        }
        assert!(source.chunks_loaded.iter().all(|loaded| *loaded));
        // Outside the cached region nothing is solid.
        assert!(!source.is_solid(Vector3i::new(3, 2, 5)));

        let mut pathfinder = VoxelAStarGrid3D::new(core.data(), type_channel);
        assert!(pathfinder.set_region(region));
        let path = pathfinder
            .find_path(Vector3i::new(0, 2, 0), Vector3i::new(4, 2, 0))
            .unwrap();
        // Five moves along the floor, plus climbing onto and off the wall.
        assert_eq!(path.len(), 6, "{path:?}");
        assert_eq!(path.last(), Some(&Vector3i::new(4, 2, 0)), "{path:?}");
        assert!(path.iter().any(|position| position.y == 3), "{path:?}");
    }
}
