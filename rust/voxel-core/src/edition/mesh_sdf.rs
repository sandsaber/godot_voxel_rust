//! Signed distance field of a triangle mesh, baked on a regular grid.
//!
//! Port of `VoxelMeshSDF`: a mesh is baked into a grid of signed distances,
//! which the voxel tools then apply as a brush
//! ([`do_mesh`](crate::edition::voxel_tool::VoxelToolOps::do_mesh)).
//!
//! The bake area is the mesh's bounding box grown by `margin_ratio` times
//! its extent on each axis. It is split into square cells, `cell_count` of
//! them along the longest axis, and distances are stored at the cell corners
//! and read back with trilinear interpolation. Best meshes are closed and
//! manifold: the sign of a distance is the hardest part to get right.
//!
//! Triangles follow Godot's winding: seen from outside the mesh, their
//! vertices go clockwise (the front face is the outside).

use crate::math::vector3::math as v3;
use crate::math::{conv, Vector2i, Vector3f, Vector3i};
use crate::storage::voxel_buffer::SDF_FAR_OUTSIDE;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// Smallest supported value of [`MeshSdfBakeSettings::cell_count`].
pub const MIN_CELL_COUNT: i32 = 2;
/// Largest supported value of [`MeshSdfBakeSettings::cell_count`].
pub const MAX_CELL_COUNT: i32 = 256;
/// Smallest supported value of [`MeshSdfBakeSettings::margin_ratio`].
pub const MIN_MARGIN_RATIO: f32 = 0.0;
/// Largest supported value of [`MeshSdfBakeSettings::margin_ratio`].
pub const MAX_MARGIN_RATIO: f32 = 1.0;
/// Smallest supported value of [`MeshSdfBakeSettings::partition_subdiv`].
pub const MIN_PARTITION_SUBDIV: i32 = 2;
/// Largest supported value of [`MeshSdfBakeSettings::partition_subdiv`].
pub const MAX_PARTITION_SUBDIV: i32 = 255;
/// Side of an interpolation node of [`BakeMode::ApproxInterp`], in points.
const INTERP_NODE: i32 = 4;
/// Slack of [`check_mesh_sdf`] over the distance between neighbor points.
const CHECK_TOLERANCE: f32 = 1.1;

/// A triangle mesh: positions and indices into them, three per triangle.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshGeometry {
    pub vertices: Vec<Vector3f>,
    pub indices: Vec<u32>,
}

/// Algorithm computing distances and their sign from the mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BakeMode {
    /// Checks every triangle from every point. The sign comes from the
    /// closest triangle: the point is inside when it lies behind it, so the
    /// mesh must be closed and consistently wound.
    AccurateNaive,
    /// Same result as [`BakeMode::AccurateNaive`], with triangles skipped
    /// through spatial partitions.
    AccuratePartitioned,
    /// Exact within 4×4×4-point blocks coming near the surface, and
    /// interpolated between the corners of the other blocks. Faster than
    /// the accurate modes; the field far from the surface is approximate.
    ApproxInterp,
    /// Exact values within one cell of the triangles, propagated to the rest
    /// with a 26-way flood fill. Those signs come from a ray cast along +X:
    /// an odd number of crossings means inside. Faster; the far field is
    /// approximate.
    ApproxFloodFill,
}

impl BakeMode {
    /// The mode matching an upstream `VoxelMeshSDF.BakeMode` value, `None`
    /// for any other.
    pub fn from_upstream_value(value: i64) -> Option<Self> {
        match value {
            0 => Some(Self::AccurateNaive),
            1 => Some(Self::AccuratePartitioned),
            2 => Some(Self::ApproxInterp),
            3 => Some(Self::ApproxFloodFill),
            _ => None,
        }
    }
}

/// Settings of a bake.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshSdfBakeSettings {
    /// Cells along the longest axis of the bake area, in
    /// `MIN_CELL_COUNT..=MAX_CELL_COUNT`. Higher is more accurate, slower to
    /// bake and larger in memory.
    pub cell_count: i32,
    /// Extra space around the mesh on each axis, as a ratio of the mesh's
    /// extent on that axis, in `MIN_MARGIN_RATIO..=MAX_MARGIN_RATIO`.
    pub margin_ratio: f32,
    pub mode: BakeMode,
    /// Partitions along the axes of the bake area, in
    /// `MIN_PARTITION_SUBDIV..=MAX_PARTITION_SUBDIV`, through which the
    /// accurate modes answer positions near the mesh.
    pub partition_subdiv: i32,
    /// The border of the bake area is assumed to be outside: negative values
    /// connected to it through negative values are made positive.
    pub boundary_sign_fix_enabled: bool,
}

impl Default for MeshSdfBakeSettings {
    fn default() -> Self {
        // Upstream defaults.
        Self {
            cell_count: 64,
            margin_ratio: 0.25,
            mode: BakeMode::AccuratePartitioned,
            partition_subdiv: 32,
            boundary_sign_fix_enabled: true,
        }
    }
}

/// Why a mesh could not be baked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshSdfError {
    /// No triangle: `indices` is empty.
    EmptyMesh,
    /// `indices` holds an index outside `vertices`, or is not a multiple of 3.
    InvalidIndices,
    /// A vertex coordinate is NaN or infinite.
    NonFiniteVertex,
    /// Every vertex is at the same position: nothing to bake around.
    DegenerateMesh,
    /// The mesh spans more than the number range does.
    MeshTooLarge,
    /// `cell_count` is outside `MIN_CELL_COUNT..=MAX_CELL_COUNT`.
    InvalidCellCount,
    /// `margin_ratio` is outside `MIN_MARGIN_RATIO..=MAX_MARGIN_RATIO`.
    InvalidMarginRatio,
    /// `partition_subdiv` is outside
    /// `MIN_PARTITION_SUBDIV..=MAX_PARTITION_SUBDIV`.
    InvalidPartitionSubdiv,
    /// Stored grid data is inconsistent or holds a non-finite value.
    InvalidGridData,
}

/// A baked signed distance field on a regular grid.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshSdf {
    size: Vector3i,
    /// Position of the grid point `(0, 0, 0)`.
    origin: Vector3f,
    /// Distance between neighboring grid points, along each axis.
    cell_size: Vector3f,
    /// Opposite corners of the bake area the grid covers.
    area_min: Vector3f,
    area_max: Vector3f,
    /// Signed distances at the grid points, X fastest. Negative is inside.
    distances: Vec<f32>,
}

fn is_finite(v: Vector3f) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

impl MeshSdf {
    /// Rebuild a field from stored grid data (the `_data` property of the
    /// resource), which covers the box `area`. Every point needs a finite
    /// distance.
    pub fn from_grid(
        size: Vector3i,
        origin: Vector3f,
        cell_size: Vector3f,
        area: (Vector3f, Vector3f),
        distances: Vec<f32>,
    ) -> Result<Self, MeshSdfError> {
        let (area_min, area_max) = area;
        let points = u64::try_from(size.x.max(0))
            .ok()
            .and_then(|x| x.checked_mul(size.y.max(0) as u64))
            .and_then(|xy| xy.checked_mul(size.z.max(0) as u64));
        let valid = size.x >= 1
            && size.y >= 1
            && size.z >= 1
            && points == Some(distances.len() as u64)
            && is_finite(origin)
            && is_finite(cell_size)
            && is_finite(area_min)
            && is_finite(area_max)
            && cell_size.x > 0.0
            && cell_size.y > 0.0
            && cell_size.z > 0.0
            && area_min.x <= area_max.x
            && area_min.y <= area_max.y
            && area_min.z <= area_max.z
            && distances.iter().all(|distance| distance.is_finite());
        if !valid {
            return Err(MeshSdfError::InvalidGridData);
        }
        Ok(Self {
            size,
            origin,
            cell_size,
            area_min,
            area_max,
            distances,
        })
    }

    /// Grid points along each axis.
    pub fn size(&self) -> Vector3i {
        self.size
    }

    /// Position of the grid point `(0, 0, 0)`.
    pub fn origin(&self) -> Vector3f {
        self.origin
    }

    /// Distance between neighboring grid points, along each axis.
    pub fn cell_size(&self) -> Vector3f {
        self.cell_size
    }

    /// Signed distances at the grid points, X fastest.
    pub fn distances(&self) -> &[f32] {
        &self.distances
    }

    /// Opposite corners of the bake area.
    pub fn aabb(&self) -> (Vector3f, Vector3f) {
        (self.area_min, self.area_max)
    }

    /// Signed distance at the grid point `x, y, z`, or `None` outside.
    pub fn distance(&self, x: i32, y: i32, z: i32) -> Option<f32> {
        if x < 0 || y < 0 || z < 0 || x >= self.size.x || y >= self.size.y || z >= self.size.z {
            return None;
        }
        self.distances
            .get(point_index(Vector3i::new(x, y, z), self.size))
            .copied()
    }

    /// Position of the grid point of `index` in [`Self::distances`].
    fn grid_point(&self, index: usize) -> Vector3f {
        self.point_at(index_to_coords(index, self.size))
    }

    fn point_at(&self, coords: Vector3i) -> Vector3f {
        self.origin + conv::vec3i_to_vec3f(coords) * self.cell_size
    }

    /// Grid coordinates of `position`: `0.0` at the first point, one unit
    /// per cell.
    fn local(&self, position: Vector3f) -> Vector3f {
        (position - self.origin) / self.cell_size
    }

    /// Signed distance at `position` (mesh space), trilinear between grid
    /// points. `None` outside the bake area.
    pub fn sample_inside(&self, position: Vector3f) -> Option<f32> {
        let local = self.local(position);
        let last = conv::vec3i_to_vec3f(self.size - Vector3i::splat(1));
        if v3::has_nan(local)
            || local.x < 0.0
            || local.y < 0.0
            || local.z < 0.0
            || local.x > last.x
            || local.y > last.y
            || local.z > last.z
        {
            return None;
        }
        Some(self.interpolate(local))
    }

    /// [`sample_inside`](Self::sample_inside), or [`SDF_FAR_OUTSIDE`] outside
    /// the bake area: the shape is far away there.
    pub fn sample(&self, position: Vector3f) -> f32 {
        self.sample_inside(position).unwrap_or(SDF_FAR_OUTSIDE)
    }

    /// Trilinear interpolation at grid coordinates `local`, inside the grid.
    fn interpolate(&self, local: Vector3f) -> f32 {
        // Base point of the cell, and position inside it. An axis with a
        // single point has no cell: the coordinate is 0 there, and both
        // corners of the cell read that point.
        let split = |coordinate: f32, points: i32| -> (i32, f32) {
            if points <= 1 {
                (0, 0.0)
            } else {
                let base = (coordinate.floor() as i32).clamp(0, points - 2);
                (base, coordinate - base as f32)
            }
        };
        let step = |points: i32| i32::from(points > 1);
        let steps = Vector3i::new(step(self.size.x), step(self.size.y), step(self.size.z));
        let (x, frac_x) = split(local.x, self.size.x);
        let (y, frac_y) = split(local.y, self.size.y);
        let (z, frac_z) = split(local.z, self.size.z);
        let base = Vector3i::new(x, y, z);
        trilinear(
            |dx, dy, dz| {
                self.distances[point_index(base + Vector3i::new(dx, dy, dz) * steps, self.size)]
            },
            Vector3f::new(frac_x, frac_y, frac_z),
        )
    }
}

/// Trilinear interpolation between the values at the corners of a unit
/// cube, addressed by `0` or `1` along each axis.
fn trilinear(mut corner: impl FnMut(i32, i32, i32) -> f32, frac: Vector3f) -> f32 {
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let c00 = lerp(corner(0, 0, 0), corner(1, 0, 0), frac.x);
    let c10 = lerp(corner(0, 1, 0), corner(1, 1, 0), frac.x);
    let c01 = lerp(corner(0, 0, 1), corner(1, 0, 1), frac.x);
    let c11 = lerp(corner(0, 1, 1), corner(1, 1, 1), frac.x);
    lerp(lerp(c00, c10, frac.y), lerp(c01, c11, frac.y), frac.z)
}

/// A grid point whose distance to the mesh is inconsistent with a
/// neighbor's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdfCheckPoint {
    /// Position of the grid point, in mesh space.
    pub position: Vector3f,
    /// Corners of the closest triangle of the checked mesh.
    pub triangle: [Vector3f; 3],
}

/// Two neighboring grid points whose distances differ by more than the
/// distance between them allows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdfCheckError {
    pub first: SdfCheckPoint,
    pub second: SdfCheckPoint,
}

/// One triangle with the quantities the bake needs.
#[derive(Debug, Clone, Copy)]
struct Tri {
    p: [Vector3f; 3],
    /// Normal from the winding of `p`, pointing at the front face. Zero for
    /// a degenerate triangle.
    normal: Vector3f,
    min: Vector3f,
    max: Vector3f,
}

/// The point grid of a bake.
struct Grid {
    /// Cells along each axis; the grid holds one more point per axis.
    cells: Vector3i,
    origin: Vector3f,
    cell_size: f32,
}

impl Grid {
    fn point_count(&self) -> usize {
        let size = self.size();
        (size.x * size.y * size.z) as usize
    }

    fn size(&self) -> Vector3i {
        self.cells + Vector3i::splat(1)
    }

    fn point(&self, index: usize) -> Vector3f {
        self.point_at(index_to_coords(index, self.size()))
    }

    /// Position of grid point `coords`, which may lie outside the grid.
    fn point_at(&self, coords: Vector3i) -> Vector3f {
        self.origin + conv::vec3i_to_vec3f(coords) * self.cell_size
    }

    /// Cell holding `position`; coordinates may lie outside the grid.
    fn cell_of(&self, position: Vector3f) -> Vector3i {
        let local = position - self.origin;
        Vector3i::new(
            (local.x / self.cell_size).floor() as i32,
            (local.y / self.cell_size).floor() as i32,
            (local.z / self.cell_size).floor() as i32,
        )
    }
}

fn point_index(coords: Vector3i, size: Vector3i) -> usize {
    (coords.x + size.x * (coords.y + size.y * coords.z)) as usize
}

fn index_to_coords(index: usize, size: Vector3i) -> Vector3i {
    let (sx, sy) = (size.x as usize, size.y as usize);
    Vector3i::new(
        (index % sx) as i32,
        ((index / sx) % sy) as i32,
        (index / (sx * sy)) as i32,
    )
}

fn div_ceil(a: i32, b: i32) -> i32 {
    ((i64::from(a) + i64::from(b) - 1) / i64::from(b)) as i32
}

/// Triangles grouped by the cells they overlap, addressed
/// `bucket -> range of a flat list`.
struct Partitions {
    count: Vector3i,
    /// Cells per partition along each axis.
    cells: Vector3i,
    /// Minimum width of a partition, in mesh units.
    min_width: f32,
    offsets: Vec<u32>,
    entries: Vec<u32>,
}

impl Partitions {
    /// Group `triangles` into `count` partitions per axis of `grid`.
    fn build(triangles: &[Tri], grid: &Grid, count: Vector3i) -> Self {
        let count = Vector3i::new(
            count.x.min(grid.cells.x).max(1),
            count.y.min(grid.cells.y).max(1),
            count.z.min(grid.cells.z).max(1),
        );
        let cells = Vector3i::new(
            div_ceil(grid.cells.x, count.x),
            div_ceil(grid.cells.y, count.y),
            div_ceil(grid.cells.z, count.z),
        );
        let bucket_count = (count.x * count.y * count.z) as usize;
        let mut counts = vec![0u32; bucket_count + 1];
        let bucket_of_cell = |cell: Vector3i| -> Vector3i {
            Vector3i::new(
                (cell.x / cells.x).clamp(0, count.x - 1),
                (cell.y / cells.y).clamp(0, count.y - 1),
                (cell.z / cells.z).clamp(0, count.z - 1),
            )
        };
        let mut ranges = Vec::with_capacity(triangles.len());
        for triangle in triangles {
            let lo = bucket_of_cell(grid.cell_of(triangle.min));
            let hi = bucket_of_cell(grid.cell_of(triangle.max));
            ranges.push((lo, hi));
            for z in lo.z..=hi.z {
                for y in lo.y..=hi.y {
                    for x in lo.x..=hi.x {
                        counts[bucket_index(Vector3i::new(x, y, z), count)] += 1;
                    }
                }
            }
        }
        let mut offsets = vec![0u32; bucket_count + 1];
        for index in 0..bucket_count {
            offsets[index + 1] = offsets[index] + counts[index];
        }
        let mut cursor = offsets[..bucket_count].to_vec();
        let mut entries = vec![0u32; offsets[bucket_count] as usize];
        for (triangle_index, (lo, hi)) in ranges.iter().enumerate() {
            for z in lo.z..=hi.z {
                for y in lo.y..=hi.y {
                    for x in lo.x..=hi.x {
                        let bucket = bucket_index(Vector3i::new(x, y, z), count);
                        entries[cursor[bucket] as usize] = triangle_index as u32;
                        cursor[bucket] += 1;
                    }
                }
            }
        }
        Self {
            count,
            cells,
            min_width: grid.cell_size * (cells.x.min(cells.y).min(cells.z) as f32),
            offsets,
            entries,
        }
    }

    /// Partition holding the grid point of cell coordinates `cell` (the last
    /// point of an axis belongs to the last partition).
    fn bucket_of_point(&self, cell: Vector3i) -> Vector3i {
        Vector3i::new(
            (cell.x / self.cells.x).clamp(0, self.count.x - 1),
            (cell.y / self.cells.y).clamp(0, self.count.y - 1),
            (cell.z / self.cells.z).clamp(0, self.count.z - 1),
        )
    }

    fn get(&self, bucket: Vector3i) -> &[u32] {
        let bucket = bucket_index(bucket, self.count);
        &self.entries[self.offsets[bucket] as usize..self.offsets[bucket + 1] as usize]
    }
}

fn bucket_index(bucket: Vector3i, count: Vector3i) -> usize {
    (bucket.x + count.x * (bucket.y + count.y * bucket.z)) as usize
}

/// Whether `settings` can bake with: each value within the limits its
/// [`MeshSdfBakeSettings`] field documents.
pub fn check_bake_settings(settings: &MeshSdfBakeSettings) -> Result<(), MeshSdfError> {
    if !(MIN_CELL_COUNT..=MAX_CELL_COUNT).contains(&settings.cell_count) {
        return Err(MeshSdfError::InvalidCellCount);
    }
    if !(MIN_MARGIN_RATIO..=MAX_MARGIN_RATIO).contains(&settings.margin_ratio) {
        return Err(MeshSdfError::InvalidMarginRatio);
    }
    if !(MIN_PARTITION_SUBDIV..=MAX_PARTITION_SUBDIV).contains(&settings.partition_subdiv) {
        return Err(MeshSdfError::InvalidPartitionSubdiv);
    }
    Ok(())
}

/// Bake `mesh` into a signed distance field.
pub fn bake_mesh_sdf(
    mesh: &MeshGeometry,
    settings: MeshSdfBakeSettings,
) -> Result<MeshSdf, MeshSdfError> {
    let triangles = collect_triangles(mesh)?;
    check_bake_settings(&settings)?;

    let grid = bake_grid(&triangles, settings.cell_count, settings.margin_ratio)?;
    let mut scratch = Scratch::new(triangles.len());
    let distances = match settings.mode {
        BakeMode::AccurateNaive => bake_naive(&triangles, &grid),
        BakeMode::AccuratePartitioned | BakeMode::ApproxInterp => {
            let locator = Locator::build(&triangles, &grid, settings.partition_subdiv);
            if settings.mode == BakeMode::ApproxInterp {
                bake_approx_interp(&triangles, &grid, &locator, &mut scratch)
            } else {
                bake_partitioned(&triangles, &grid, &locator, &mut scratch)
            }
        }
        BakeMode::ApproxFloodFill => bake_flood_fill(&triangles, &grid, &mut scratch),
    };
    let mut distances = distances;
    if settings.boundary_sign_fix_enabled {
        fix_leaked_signs(&mut distances, grid.size());
    }
    Ok(MeshSdf {
        size: grid.size(),
        origin: grid.origin,
        cell_size: Vector3f::splat(grid.cell_size),
        area_min: grid.origin,
        area_max: grid.point_at(grid.cells),
        distances,
    })
}

/// Check that the baked distances do not vary faster than a distance field
/// can: between two neighboring grid points they differ by at most the
/// distance between those points, with [`CHECK_TOLERANCE`] as slack for a
/// sign change. This holds for the accurate modes on closed meshes, not for
/// the approximate ones or a rescaled field. Port of `check_sdf`. `Err`
/// when `mesh` cannot be read.
pub fn check_mesh_sdf(
    sdf: &MeshSdf,
    mesh: &MeshGeometry,
) -> Result<Option<SdfCheckError>, MeshSdfError> {
    let triangles = collect_triangles(mesh)?;
    let size = sdf.size;
    let cell = sdf.cell_size;
    let max_variation = CHECK_TOLERANCE * cell.x.max(cell.y).max(cell.z);
    let describe = |index: usize| -> SdfCheckPoint {
        let position = sdf.grid_point(index);
        let (_, triangle) = naive_closest(position, &triangles);
        SdfCheckPoint {
            position,
            triangle: triangles[triangle as usize].p,
        }
    };
    for index in 0..sdf.distances.len() {
        let coords = index_to_coords(index, size);
        // The three neighbors in front, so every pair is seen once.
        for (dx, dy, dz) in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
            let neighbor_coords = coords + Vector3i::new(dx, dy, dz);
            if neighbor_coords.x >= size.x
                || neighbor_coords.y >= size.y
                || neighbor_coords.z >= size.z
            {
                continue;
            }
            let neighbor = point_index(neighbor_coords, size);
            if (sdf.distances[index] - sdf.distances[neighbor]).abs() > max_variation {
                return Ok(Some(SdfCheckError {
                    first: describe(index),
                    second: describe(neighbor),
                }));
            }
        }
    }
    Ok(None)
}

/// The point grid covering the mesh's box grown by the margin: square
/// cells, `cell_count` of them along the longest axis.
fn bake_grid(triangles: &[Tri], cell_count: i32, margin_ratio: f32) -> Result<Grid, MeshSdfError> {
    let mut mesh_min = triangles[0].min;
    let mut mesh_max = triangles[0].max;
    for triangle in triangles {
        mesh_min = v3::min(mesh_min, triangle.min);
        mesh_max = v3::max(mesh_max, triangle.max);
    }
    let margin = (mesh_max - mesh_min) * margin_ratio;
    let extent = mesh_max - mesh_min + margin * 2.0;
    let cell_size = extent.x.max(extent.y).max(extent.z) / cell_count as f32;
    if cell_size == 0.0 {
        return Err(MeshSdfError::DegenerateMesh);
    }
    if !cell_size.is_finite() {
        return Err(MeshSdfError::MeshTooLarge);
    }
    let mut origin = mesh_min - margin;
    let mut cells = Vector3i::zero();
    // An axis thinner than a cell gets one centered cell, so a flat mesh is
    // covered on both of its sides.
    let plan = |axis: f32, origin: &mut f32| -> i32 {
        if axis < cell_size {
            *origin -= (cell_size - axis) * 0.5;
            1
        } else {
            // Rounding can push the longest axis one cell past `cell_count`.
            ((axis / cell_size).ceil() as i32).min(cell_count + 1)
        }
    };
    cells.x = plan(extent.x, &mut origin.x);
    cells.y = plan(extent.y, &mut origin.y);
    cells.z = plan(extent.z, &mut origin.z);
    Ok(Grid {
        cells,
        origin,
        cell_size,
    })
}

fn collect_triangles(mesh: &MeshGeometry) -> Result<Vec<Tri>, MeshSdfError> {
    if mesh.indices.is_empty() {
        return Err(MeshSdfError::EmptyMesh);
    }
    if !mesh.indices.len().is_multiple_of(3) {
        return Err(MeshSdfError::InvalidIndices);
    }
    let mut triangles = Vec::with_capacity(mesh.indices.len() / 3);
    for face in mesh.indices.chunks_exact(3) {
        let mut p = [Vector3f::zero(); 3];
        for (corner, index) in p.iter_mut().zip(face) {
            let Some(position) = mesh.vertices.get(*index as usize).copied() else {
                return Err(MeshSdfError::InvalidIndices);
            };
            if !position.x.is_finite() || !position.y.is_finite() || !position.z.is_finite() {
                return Err(MeshSdfError::NonFiniteVertex);
            }
            *corner = position;
        }
        // Godot's front-face normal: `Plane(v1, v2, v3).normal` upstream.
        triangles.push(Tri {
            normal: v3::cross(p[0] - p[2], p[0] - p[1]),
            min: v3::min(v3::min(p[0], p[1]), p[2]),
            max: v3::max(v3::max(p[0], p[1]), p[2]),
            p,
        });
    }
    Ok(triangles)
}

/// Signed distance at `p` and the closest point of `triangle`'s mesh.
fn signed_distance(p: Vector3f, closest: Vector3f, normal: Vector3f) -> (f32, Vector3f) {
    let distance = v3::distance(p, closest);
    let sign = if v3::dot(normal, p - closest) < 0.0 {
        -1.0
    } else {
        1.0
    };
    (sign * distance, closest)
}

/// Closest point of `triangles` to `p`, the normal of the triangle holding
/// it and that triangle's index, checking every triangle.
fn naive_closest(p: Vector3f, triangles: &[Tri]) -> (Vector3f, u32) {
    let mut best = f32::INFINITY;
    let mut closest = (p, 0);
    for (index, triangle) in triangles.iter().enumerate() {
        let candidate = closest_point_on_triangle(p, triangle.p);
        let distance = v3::distance_squared(p, candidate);
        if distance < best {
            best = distance;
            closest = (candidate, index as u32);
        }
    }
    closest
}

/// Signed distances of [`BakeMode::AccurateNaive`].
fn bake_naive(triangles: &[Tri], grid: &Grid) -> Vec<f32> {
    (0..grid.point_count())
        .map(|index| {
            let p = grid.point(index);
            let (closest, triangle) = naive_closest(p, triangles);
            signed_distance(p, closest, triangles[triangle as usize].normal).0
        })
        .collect()
}

/// Exact signed distance at `p`, through `locator`.
fn signed_at(
    p: Vector3f,
    triangles: &[Tri],
    grid: &Grid,
    locator: &Locator,
    scratch: &mut Scratch,
) -> f32 {
    let (closest, normal) = locator.closest(p, triangles, grid, scratch);
    signed_distance(p, closest, normal).0
}

/// Signed distances of [`BakeMode::AccuratePartitioned`].
fn bake_partitioned(
    triangles: &[Tri],
    grid: &Grid,
    locator: &Locator,
    scratch: &mut Scratch,
) -> Vec<f32> {
    (0..grid.point_count())
        .map(|index| signed_at(grid.point(index), triangles, grid, locator, scratch))
        .collect()
}

/// What a ring search found.
#[derive(Debug, Clone, Copy)]
struct Proximity {
    closest: Vector3f,
    normal: Vector3f,
    /// Whether every triangle not checked is further than `closest`.
    exact: bool,
}

/// Closest point of the mesh to the grid point `p`, and the normal of the
/// triangle holding it, checking the partitions within `max_ring` of the
/// one holding `p`.
///
/// `exact` is set when the search stopped early: partitions are scanned
/// ring by ring, and the ones left are then at least `ring * partition
/// width` away.
fn ring_search(
    p: Vector3f,
    cell: Vector3i,
    triangles: &[Tri],
    partitions: &Partitions,
    max_ring: i32,
    scratch: &mut Scratch,
) -> Option<Proximity> {
    scratch.reset();
    let center = partitions.bucket_of_point(cell);
    let mut best = f32::INFINITY;
    // Lowest index among equidistant triangles, like the naive search picks.
    let mut best_index = u32::MAX;
    let mut closest = p;
    let mut normal = Vector3f::zero();
    let mut found = false;
    let mut exact = false;
    let count = partitions.count;
    for ring in 0..=max_ring {
        for z in (center.z - ring).max(0)..=(center.z + ring).min(count.z - 1) {
            for y in (center.y - ring).max(0)..=(center.y + ring).min(count.y - 1) {
                for x in (center.x - ring).max(0)..=(center.x + ring).min(count.x - 1) {
                    // Only the shell: inner partitions were scanned before.
                    if ring > 0
                        && x != center.x - ring
                        && x != center.x + ring
                        && y != center.y - ring
                        && y != center.y + ring
                        && z != center.z - ring
                        && z != center.z + ring
                    {
                        continue;
                    }
                    for &triangle_index in partitions.get(Vector3i::new(x, y, z)) {
                        // A triangle overlaps several partitions.
                        if !scratch.visit(triangle_index) {
                            continue;
                        }
                        let triangle = &triangles[triangle_index as usize];
                        let candidate = closest_point_on_triangle(p, triangle.p);
                        let distance = v3::distance_squared(p, candidate);
                        found = true;
                        if distance < best || (distance == best && triangle_index < best_index) {
                            best = distance;
                            best_index = triangle_index;
                            closest = candidate;
                            normal = triangle.normal;
                        }
                    }
                }
            }
        }
        if best.sqrt() <= ring as f32 * partitions.min_width {
            exact = true;
            break;
        }
    }
    found.then_some(Proximity {
        closest,
        normal,
        exact,
    })
}

/// Reusable memory of closest-point queries.
struct Scratch {
    /// Query that last visited each triangle of a ring search, `0` is none.
    marks: Vec<u32>,
    generation: u32,
    /// Nodes waiting in a hierarchy query.
    stack: Vec<u32>,
}

impl Scratch {
    fn new(triangle_count: usize) -> Self {
        Self {
            marks: vec![0; triangle_count],
            generation: 0,
            stack: Vec::with_capacity(64),
        }
    }

    /// Forget every visit, to start a ring search.
    fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.marks.fill(0);
            self.generation = 1;
        }
    }

    /// Whether `triangle` was not visited yet by the current search, and
    /// mark it.
    fn visit(&mut self, triangle: u32) -> bool {
        let mark = &mut self.marks[triangle as usize];
        if *mark == self.generation {
            return false;
        }
        *mark = self.generation;
        true
    }
}

/// Squared distance from `p` to the box `min..max`: `0.0` inside.
fn box_distance_squared(p: Vector3f, min: Vector3f, max: Vector3f) -> f32 {
    v3::length_squared(v3::max(v3::max(min - p, p - max), Vector3f::zero()))
}

/// Triangles a [`Bvh`] leaf holds at most.
const BVH_LEAF_TRIANGLES: usize = 4;

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    min: Vector3f,
    max: Vector3f,
    /// Children, in internal nodes.
    left: u32,
    right: u32,
    /// Range of [`Bvh::order`] a leaf holds. `0` in internal nodes.
    start: u32,
    count: u32,
}

/// Bounding volume hierarchy over the triangles: a binary tree bounding
/// them tighter and tighter. Answers the closest-triangle query in
/// logarithmic time, however far the position is from the mesh.
#[derive(Debug, Clone)]
struct Bvh {
    /// Parents before children.
    nodes: Vec<BvhNode>,
    /// Triangle indices, grouped per leaf.
    order: Vec<u32>,
}

impl Bvh {
    fn build(triangles: &[Tri]) -> Self {
        let mut tree = Self {
            nodes: Vec::with_capacity(triangles.len() / BVH_LEAF_TRIANGLES * 2 + 1),
            order: (0..triangles.len() as u32).collect(),
        };
        tree.build_range(triangles, 0, tree.order.len());
        tree
    }

    /// Build the subtree over `order[start..end]` and return its root.
    fn build_range(&mut self, triangles: &[Tri], start: usize, end: usize) -> u32 {
        let index = self.nodes.len() as u32;
        let mut min = triangles[self.order[start] as usize].min;
        let mut max = triangles[self.order[start] as usize].max;
        let mut center_min = (min + max) * 0.5;
        let mut center_max = center_min;
        for &triangle in &self.order[start + 1..end] {
            let bounds = triangles[triangle as usize];
            min = v3::min(min, bounds.min);
            max = v3::max(max, bounds.max);
            let center = (bounds.min + bounds.max) * 0.5;
            center_min = v3::min(center_min, center);
            center_max = v3::max(center_max, center);
        }
        self.nodes.push(BvhNode {
            min,
            max,
            left: 0,
            right: 0,
            start: start as u32,
            count: (end - start) as u32,
        });
        if end - start <= BVH_LEAF_TRIANGLES {
            return index;
        }
        // Split at the median of the triangle centers along their widest axis.
        let span = center_max - center_min;
        let axis = if span.x >= span.y && span.x >= span.z {
            0
        } else if span.y >= span.z {
            1
        } else {
            2
        };
        let middle = start + (end - start) / 2;
        let center = |t: u32| {
            let bounds = triangles[t as usize];
            ((bounds.min + bounds.max) * 0.5).get(axis)
        };
        self.order[start..end]
            .select_nth_unstable_by(middle - start, |&a, &b| center(a).total_cmp(&center(b)));
        let left = self.build_range(triangles, start, middle);
        let right = self.build_range(triangles, middle, end);
        let node = &mut self.nodes[index as usize];
        node.left = left;
        node.right = right;
        node.count = 0;
        index
    }

    /// Closest point of the mesh to `p`, and the triangle holding it. Among
    /// equidistant triangles the lowest index wins, like the naive search.
    fn closest(&self, p: Vector3f, triangles: &[Tri], stack: &mut Vec<u32>) -> (Vector3f, u32) {
        stack.clear();
        stack.push(0);
        let mut best = f32::INFINITY;
        let mut result = (p, 0);
        while let Some(index) = stack.pop() {
            let node = self.nodes[index as usize];
            if box_distance_squared(p, node.min, node.max) >= best {
                continue;
            }
            if node.count == 0 {
                // Visit the nearer child first: it prunes the other.
                let (left, right) = (
                    self.nodes[node.left as usize],
                    self.nodes[node.right as usize],
                );
                let (near, far) = if box_distance_squared(p, left.min, left.max)
                    <= box_distance_squared(p, right.min, right.max)
                {
                    (node.left, node.right)
                } else {
                    (node.right, node.left)
                };
                stack.push(far);
                stack.push(near);
                continue;
            }
            for &triangle in &self.order[node.start as usize..(node.start + node.count) as usize] {
                let candidate = closest_point_on_triangle(p, triangles[triangle as usize].p);
                let distance = v3::distance_squared(p, candidate);
                if distance < best || (distance == best && triangle < result.1) {
                    best = distance;
                    result = (candidate, triangle);
                }
            }
        }
        result
    }
}

/// Partitions searched around a position before the hierarchy takes over.
const NEAR_RINGS: i32 = 2;

/// Exact closest-point queries over the mesh. Positions near it are
/// answered through `partitions` (see
/// [`MeshSdfBakeSettings::partition_subdiv`]); the others through a
/// [`Bvh`], since expanding rings through empty partitions costs all the
/// more as the mesh is far.
struct Locator {
    partitions: Partitions,
    tree: Bvh,
}

impl Locator {
    fn build(triangles: &[Tri], grid: &Grid, partition_subdiv: i32) -> Self {
        Self {
            partitions: Partitions::build(triangles, grid, Vector3i::splat(partition_subdiv)),
            tree: Bvh::build(triangles),
        }
    }

    /// Closest point of the mesh to `p` and the normal of the triangle
    /// holding it. Exact.
    fn closest(
        &self,
        p: Vector3f,
        triangles: &[Tri],
        grid: &Grid,
        scratch: &mut Scratch,
    ) -> (Vector3f, Vector3f) {
        let near = ring_search(
            p,
            grid.cell_of(p),
            triangles,
            &self.partitions,
            NEAR_RINGS,
            scratch,
        );
        if let Some(near) = near.filter(|near| near.exact) {
            return (near.closest, near.normal);
        }
        let (closest, triangle) = self.tree.closest(p, triangles, &mut scratch.stack);
        (closest, triangles[triangle as usize].normal)
    }
}

/// Signed distances of [`BakeMode::ApproxInterp`]. Port of
/// `generate_mesh_sdf_approx_interp`: the grid is cut into
/// [`INTERP_NODE`]³-point nodes. When every corner of a node is further
/// from the mesh than `0.6` times the node's diagonal, its points
/// interpolate the corners; otherwise they are evaluated exactly.
fn bake_approx_interp(
    triangles: &[Tri],
    grid: &Grid,
    locator: &Locator,
    scratch: &mut Scratch,
) -> Vec<f32> {
    let node = INTERP_NODE;
    let size = grid.size();
    // Corners of the nodes: every `node`-th point, and one past the last.
    let corners = Vector3i::new(
        div_ceil(grid.size().x, node),
        div_ceil(grid.size().y, node),
        div_ceil(grid.size().z, node),
    ) + Vector3i::splat(1);
    let mut distances = vec![f32::INFINITY; grid.point_count()];
    let mut values = Vec::with_capacity((corners.x * corners.y * corners.z) as usize);
    for z in 0..corners.z {
        for y in 0..corners.y {
            for x in 0..corners.x {
                let coords = Vector3i::new(x, y, z) * node;
                let value = signed_at(grid.point_at(coords), triangles, grid, locator, scratch);
                if coords.x < size.x && coords.y < size.y && coords.z < size.z {
                    distances[point_index(coords, size)] = value;
                }
                values.push(value);
            }
        }
    }
    let corner = |x: i32, y: i32, z: i32| values[bucket_index(Vector3i::new(x, y, z), corners)];
    let threshold = 0.6 * node as f32 * grid.cell_size * 3.0_f32.sqrt();
    for z in 0..corners.z - 1 {
        for y in 0..corners.y - 1 {
            for x in 0..corners.x - 1 {
                let nearest = [
                    (0, 0, 0),
                    (1, 0, 0),
                    (0, 1, 0),
                    (1, 1, 0),
                    (0, 0, 1),
                    (1, 0, 1),
                    (0, 1, 1),
                    (1, 1, 1),
                ]
                .iter()
                .map(|&(dx, dy, dz)| corner(x + dx, y + dy, z + dz).abs())
                .fold(f32::INFINITY, f32::min);
                // Points of the node, excluding the ones on its far corners.
                let lo = Vector3i::new(x, y, z) * node;
                let hi = (lo + Vector3i::splat(node)).min(size);
                for pz in lo.z..hi.z {
                    for py in lo.y..hi.y {
                        for px in lo.x..hi.x {
                            let index = point_index(Vector3i::new(px, py, pz), size);
                            if distances[index].is_finite() {
                                // A corner: exact already.
                                continue;
                            }
                            distances[index] = if nearest < threshold {
                                signed_at(grid.point(index), triangles, grid, locator, scratch)
                            } else {
                                let frac = conv::vec3i_to_vec3f(Vector3i::new(px, py, pz) - lo)
                                    / node as f32;
                                trilinear(|dx, dy, dz| corner(x + dx, y + dy, z + dz), frac)
                            };
                        }
                    }
                }
            }
        }
    }
    distances
}

/// Pending flood fill front, closest first.
struct Front(f32, usize);

impl PartialEq for Front {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 && self.1 == other.1
    }
}
impl Eq for Front {}
impl PartialOrd for Front {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Front {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
    }
}

/// Signed distances of the flood fill mode.
fn bake_flood_fill(triangles: &[Tri], grid: &Grid, scratch: &mut Scratch) -> Vec<f32> {
    // One partition per cell: the hull is exact within one ring of them.
    let partitions = Partitions::build(triangles, grid, grid.cells);
    let lines = build_lines(triangles, grid);
    let point_count = grid.point_count();
    let size = grid.size();
    let mut distance = vec![f32::INFINITY; point_count];
    // Closest known point of the mesh for each grid point.
    let mut surface = vec![Vector3f::zero(); point_count];
    // `-1.0` inside, `1.0` outside, `0.0` not reached yet.
    let mut sign = vec![0.0f32; point_count];
    let mut front = BinaryHeap::new();
    for index in 0..point_count {
        let p = grid.point(index);
        let cell = grid.cell_of(p);
        let Some(near) = ring_search(p, cell, triangles, &partitions, 1, scratch) else {
            // No triangle within reach: the flood fill reaches this point.
            continue;
        };
        let distance_here = v3::distance(p, near.closest);
        distance[index] = distance_here;
        surface[index] = near.closest;
        sign[index] = if line_crossings(p, cell, triangles, &lines, grid.cell_size) % 2 == 1 {
            -1.0
        } else {
            1.0
        };
        front.push(Reverse(Front(distance_here, index)));
    }
    while let Some(Reverse(Front(distance_here, index))) = front.pop() {
        if distance_here > distance[index] {
            continue;
        }
        let closest = surface[index];
        let sign_here = sign[index];
        let x = index % size.x as usize;
        let y = (index / size.x as usize) % size.y as usize;
        let z = index / (size.x * size.y) as usize;
        for dz in -1i32..=1 {
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let (nx, ny, nz) = (x as i32 + dx, y as i32 + dy, z as i32 + dz);
                    if (dx == 0 && dy == 0 && dz == 0)
                        || nx < 0
                        || ny < 0
                        || nz < 0
                        || nx >= size.x
                        || ny >= size.y
                        || nz >= size.z
                    {
                        continue;
                    }
                    let neighbor = point_index(Vector3i::new(nx, ny, nz), size);
                    let candidate = v3::distance(grid.point(neighbor), closest);
                    if candidate < distance[neighbor] {
                        distance[neighbor] = candidate;
                        surface[neighbor] = closest;
                        sign[neighbor] = sign_here;
                        front.push(Reverse(Front(candidate, neighbor)));
                    }
                }
            }
        }
    }
    distance
        .iter()
        .zip(&sign)
        .map(|(&d, &s)| if s < 0.0 { -d } else { d })
        .collect()
}

/// Triangles grouped by the grid lines along +X crossing their YZ
/// projection, addressed `(cell y, cell z) -> range of a flat list`.
struct Lines {
    cells: Vector2i,
    offsets: Vec<u32>,
    entries: Vec<u32>,
}

impl Lines {
    fn get(&self, cell_y: i32, cell_z: i32) -> &[u32] {
        let bucket = (cell_y + self.cells.x * cell_z) as usize;
        &self.entries[self.offsets[bucket] as usize..self.offsets[bucket + 1] as usize]
    }
}

fn build_lines(triangles: &[Tri], grid: &Grid) -> Lines {
    let cells = Vector2i::new(grid.cells.y, grid.cells.z);
    let bucket_count = (cells.x * cells.y) as usize;
    let mut counts = vec![0u32; bucket_count + 1];
    let cell_y = |value: f32| ((value - grid.origin.y) / grid.cell_size).floor() as i32;
    let cell_z = |value: f32| ((value - grid.origin.z) / grid.cell_size).floor() as i32;
    let mut ranges = Vec::with_capacity(triangles.len());
    for triangle in triangles {
        let lo = Vector2i::new(
            cell_y(triangle.min.y).clamp(0, cells.x - 1),
            cell_z(triangle.min.z).clamp(0, cells.y - 1),
        );
        let hi = Vector2i::new(
            cell_y(triangle.max.y).clamp(0, cells.x - 1),
            cell_z(triangle.max.z).clamp(0, cells.y - 1),
        );
        ranges.push((lo, hi));
        for z in lo.y..=hi.y {
            for y in lo.x..=hi.x {
                counts[(y + cells.x * z) as usize] += 1;
            }
        }
    }
    let mut offsets = vec![0u32; bucket_count + 1];
    for index in 0..bucket_count {
        offsets[index + 1] = offsets[index] + counts[index];
    }
    let mut cursor = offsets[..bucket_count].to_vec();
    let mut entries = vec![0u32; offsets[bucket_count] as usize];
    for (triangle_index, (lo, hi)) in ranges.iter().enumerate() {
        for z in lo.y..=hi.y {
            for y in lo.x..=hi.x {
                let bucket = (y + cells.x * z) as usize;
                entries[cursor[bucket] as usize] = triangle_index as u32;
                cursor[bucket] += 1;
            }
        }
    }
    Lines {
        cells,
        offsets,
        entries,
    }
}

/// How many times a ray from the grid point `p` along +X crosses the mesh.
fn line_crossings(
    p: Vector3f,
    cell: Vector3i,
    triangles: &[Tri],
    lines: &Lines,
    cell_size: f32,
) -> usize {
    // Grid points sit on exact planes, where a ray can hit a shared edge or
    // vertex and count it twice or not at all. A nudge a fraction of a cell
    // wide moves it off them without crossing the mesh.
    const NUDGE: Vector3f = Vector3f::new(0.0, 0.000_137, 0.000_291);
    let origin = p + NUDGE * cell_size;
    let cell_y = cell.y.min(lines.cells.x - 1).max(0);
    let cell_z = cell.z.min(lines.cells.y - 1).max(0);
    lines
        .get(cell_y, cell_z)
        .iter()
        .filter(|&&triangle| ray_x_crosses(origin, triangles[triangle as usize].p))
        .count()
}

/// Whether a ray from `origin` along +X crosses triangle `abc` in front of
/// the origin. Two-sided.
fn ray_x_crosses(origin: Vector3f, [a, b, c]: [Vector3f; 3]) -> bool {
    let e1 = b - a;
    let e2 = c - a;
    // Moller-Trumbore with direction (1, 0, 0).
    let pvec = Vector3f::new(0.0, -e2.z, e2.y);
    let det = v3::dot(e1, pvec);
    if det.abs() < 1e-12 {
        return false;
    }
    let inv_det = 1.0 / det;
    let t_vec = origin - a;
    let u = v3::dot(t_vec, pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let q = v3::cross(t_vec, e1);
    let v = q.x * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    v3::dot(e2, q) * inv_det > 0.0
}

/// Make negative values positive when they are connected to the border of
/// the bake area through negative values: the border is assumed outside.
fn fix_leaked_signs(distances: &mut [f32], size: Vector3i) {
    let mut visited = vec![false; distances.len()];
    let mut stack = Vec::new();
    for z in 0..size.z {
        for y in 0..size.y {
            for x in 0..size.x {
                let on_border = x == 0
                    || y == 0
                    || z == 0
                    || x == size.x - 1
                    || y == size.y - 1
                    || z == size.z - 1;
                if !on_border {
                    continue;
                }
                let index = point_index(Vector3i::new(x, y, z), size);
                if distances[index] < 0.0 {
                    visited[index] = true;
                    stack.push(index);
                }
            }
        }
    }
    while let Some(index) = stack.pop() {
        distances[index] = distances[index].abs();
        let x = (index % size.x as usize) as i32;
        let rest = index / size.x as usize;
        let y = (rest % size.y as usize) as i32;
        let z = (rest / size.y as usize) as i32;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (nx, ny, nz) = (x + dx, y + dy, z + dz);
                    if nx < 0 || ny < 0 || nz < 0 || nx >= size.x || ny >= size.y || nz >= size.z {
                        continue;
                    }
                    let neighbor = point_index(Vector3i::new(nx, ny, nz), size);
                    if !visited[neighbor] && distances[neighbor] < 0.0 {
                        visited[neighbor] = true;
                        stack.push(neighbor);
                    }
                }
            }
        }
    }
}

/// Closest point of triangle `abc` to `p`.
fn closest_point_on_triangle(p: Vector3f, [a, b, c]: [Vector3f; 3]) -> Vector3f {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = v3::dot(ab, ap);
    let d2 = v3::dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = v3::dot(ab, bp);
    let d4 = v3::dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let d5 = v3::dot(ab, cp);
    let d6 = v3::dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Add a triangle wound like a Godot front face seen from `center`.
    fn push_facing_out(
        vertices: &mut Vec<Vector3f>,
        indices: &mut Vec<u32>,
        center: Vector3f,
        [a, b, c]: [Vector3f; 3],
    ) {
        let normal = v3::cross(a - c, a - b);
        let facing = v3::dot(normal, (a + b + c) / 3.0 - center);
        let base = vertices.len() as u32;
        vertices.extend_from_slice(&[a, b, c]);
        if facing >= 0.0 {
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        } else {
            indices.extend_from_slice(&[base, base + 2, base + 1]);
        }
    }

    fn point_on_sphere(center: Vector3f, radius: f32, theta: f32, phi: f32) -> Vector3f {
        center
            + Vector3f::new(
                radius * theta.sin() * phi.cos(),
                radius * theta.cos(),
                radius * theta.sin() * phi.sin(),
            )
    }

    /// UV sphere with outward triangles.
    fn sphere_mesh(center: Vector3f, radius: f32) -> MeshGeometry {
        const RINGS: usize = 12;
        const SEGMENTS: usize = 16;
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for ring in 0..RINGS {
            for segment in 0..SEGMENTS {
                let point = |ring: usize, segment: usize| {
                    point_on_sphere(
                        center,
                        radius,
                        std::f32::consts::PI * ring as f32 / RINGS as f32,
                        std::f32::consts::TAU * segment as f32 / SEGMENTS as f32,
                    )
                };
                let a = point(ring, segment);
                let b = point(ring + 1, segment);
                let c = point(ring + 1, segment + 1);
                let d = point(ring, segment + 1);
                push_facing_out(&mut vertices, &mut indices, center, [a, b, c]);
                push_facing_out(&mut vertices, &mut indices, center, [a, c, d]);
            }
        }
        MeshGeometry { vertices, indices }
    }

    /// Closed axis-aligned box, 12 triangles.
    fn box_mesh(center: Vector3f, half_size: Vector3f) -> MeshGeometry {
        let h = half_size;
        // Corners at (+-x, +-y, +-z), indexed by bits.
        let corners: [Vector3f; 8] = std::array::from_fn(|index| {
            center
                + Vector3f::new(
                    if index & 1 != 0 { h.x } else { -h.x },
                    if index & 2 != 0 { h.y } else { -h.y },
                    if index & 4 != 0 { h.z } else { -h.z },
                )
        });
        let faces: [[usize; 4]; 6] = [
            [0, 1, 3, 2],
            [4, 6, 7, 5],
            [0, 4, 5, 1],
            [2, 3, 7, 6],
            [0, 2, 6, 4],
            [1, 5, 7, 3],
        ];
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for [a, b, c, d] in faces {
            push_facing_out(
                &mut vertices,
                &mut indices,
                center,
                [corners[a], corners[b], corners[c]],
            );
            push_facing_out(
                &mut vertices,
                &mut indices,
                center,
                [corners[a], corners[c], corners[d]],
            );
        }
        MeshGeometry { vertices, indices }
    }

    fn bake(mesh: &MeshGeometry, mode: BakeMode, cell_count: i32) -> MeshSdf {
        bake_mesh_sdf(
            mesh,
            MeshSdfBakeSettings {
                mode,
                cell_count,
                partition_subdiv: 8,
                ..MeshSdfBakeSettings::default()
            },
        )
        .expect("mesh bakes")
    }

    fn assert_matches_sphere(sdf: &MeshSdf, center: Vector3f, radius: f32, tolerance: f32) {
        for z in (0..sdf.size().z).step_by(2) {
            for y in (0..sdf.size().y).step_by(2) {
                for x in (0..sdf.size().x).step_by(2) {
                    let actual = sdf.distance(x, y, z).expect("grid point");
                    let position = sdf.origin()
                        + conv::vec3i_to_vec3f(Vector3i::new(x, y, z)) * sdf.cell_size();
                    let expected = v3::distance(position, center) - radius;
                    assert!(
                        (actual - expected).abs() <= tolerance,
                        "grid point ({x}, {y}, {z}): {actual} vs analytic {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn closest_point_on_triangle_covers_face_edges_and_corners() {
        let triangle = [
            Vector3f::new(0.0, 0.0, 0.0),
            Vector3f::new(2.0, 0.0, 0.0),
            Vector3f::new(0.0, 2.0, 0.0),
        ];
        let close = |p: Vector3f, expected: Vector3f| {
            let got = closest_point_on_triangle(p, triangle);
            assert!(
                v3::distance(got, expected) < 1e-5,
                "{got:?} vs {expected:?}"
            );
        };
        // Projected inside the face.
        close(Vector3f::new(0.5, 0.5, 3.0), Vector3f::new(0.5, 0.5, 0.0));
        // Beyond a vertex.
        close(Vector3f::new(-1.0, -1.0, 0.0), Vector3f::zero());
        // Next to an edge.
        close(Vector3f::new(1.0, -2.0, 0.0), Vector3f::new(1.0, 0.0, 0.0));
        close(Vector3f::new(2.0, 2.0, 0.0), Vector3f::new(1.0, 1.0, 0.0));
    }

    #[test]
    fn naive_sphere_bake_matches_the_analytic_distance() {
        let center = Vector3f::new(3.0, -2.0, 5.0);
        let radius = 6.0;
        let sdf = bake(&sphere_mesh(center, radius), BakeMode::AccurateNaive, 32);
        let cell = sdf.cell_size().x;
        // The faceted sphere differs from the smooth one by less than a cell.
        assert_matches_sphere(&sdf, center, radius, cell * 1.5);
        assert!(
            (sdf.sample(center) + radius).abs() < cell * 1.5,
            "center is {radius} inside"
        );
        // Two units past the surface, within the bake area's margin.
        let outside = center + Vector3f::new(radius + 2.0, 0.0, 0.0);
        assert!(
            (sdf.sample(outside) - 2.0).abs() < cell * 1.5,
            "two units past the surface"
        );
    }

    #[test]
    fn partitioned_bake_equals_the_naive_bake() {
        let center = Vector3f::zero();
        let mesh = sphere_mesh(center, 5.0);
        let naive = bake(&mesh, BakeMode::AccurateNaive, 24);
        let partitioned = bake(&mesh, BakeMode::AccuratePartitioned, 24);
        assert_eq!(naive, partitioned);
    }

    #[test]
    fn partitioned_bake_stays_exact_far_from_the_mesh() {
        // Partitions of one cell and a wide margin: the hierarchy answers
        // every point further than two cells from the sphere.
        let mesh = sphere_mesh(Vector3f::zero(), 5.0);
        let settings = |mode| MeshSdfBakeSettings {
            mode,
            cell_count: 16,
            margin_ratio: MAX_MARGIN_RATIO,
            partition_subdiv: MAX_PARTITION_SUBDIV,
            ..MeshSdfBakeSettings::default()
        };
        let naive = bake_mesh_sdf(&mesh, settings(BakeMode::AccurateNaive)).expect("bakes");
        let partitioned =
            bake_mesh_sdf(&mesh, settings(BakeMode::AccuratePartitioned)).expect("bakes");
        assert_eq!(naive, partitioned);
    }

    #[test]
    fn flood_fill_stays_close_to_the_exact_field() {
        let mesh = sphere_mesh(Vector3f::zero(), 5.0);
        let exact = bake(&mesh, BakeMode::AccuratePartitioned, 24);
        let flooded = bake(&mesh, BakeMode::ApproxFloodFill, 24);
        let cell = exact.cell_size().x;
        assert_eq!(exact.size(), flooded.size());
        for index in 0..exact.distances().len() {
            let a = exact.distances()[index];
            let b = flooded.distances()[index];
            // A grid point on the surface has no meaningful sign.
            if a.abs() > 1e-4 {
                assert_eq!(
                    a < 0.0,
                    b < 0.0,
                    "signs differ at {index}: exact {a}, flooded {b}"
                );
            }
            // Near the surface the fill is exact; far away it may deviate.
            let tolerance = if a.abs() < cell * 4.0 {
                cell * 1.5
            } else {
                a.abs() * 0.25 + cell
            };
            assert!(
                (a - b).abs() <= tolerance,
                "value differs at {index}: exact {a}, flooded {b}"
            );
        }
    }

    #[test]
    fn box_bake_signs_inside_and_outside() {
        let center = Vector3f::new(1.0, 2.0, 3.0);
        let half = Vector3f::new(4.0, 2.0, 3.0);
        for mode in [BakeMode::AccuratePartitioned, BakeMode::ApproxFloodFill] {
            let sdf = bake(&box_mesh(center, half), mode, 32);
            let cell = sdf.cell_size().x;
            assert!(sdf.sample(center) < -1.0, "{mode:?}: center is inside");
            assert!(sdf.sample(center + Vector3f::new(half.x + cell * 2.0, 0.0, 0.0)) > 0.0);
            assert!(sdf.sample(center + Vector3f::new(0.0, half.y + cell * 2.0, 0.0)) > 0.0);
            assert!(sdf.sample(center + Vector3f::new(0.0, 0.0, -half.z - cell * 2.0)) > 0.0);
            // The bake area is the box grown by the margin.
            let (min, max) = sdf.aabb();
            assert!(min.x < center.x - half.x && max.x > center.x + half.x);
        }
    }

    #[test]
    fn sample_is_defined_within_the_bake_area_only() {
        let sdf = bake(
            &box_mesh(Vector3f::zero(), Vector3f::splat(2.0)),
            BakeMode::AccurateNaive,
            16,
        );
        let (min, max) = sdf.aabb();
        assert!(sdf.sample_inside(max).is_some());
        assert!(sdf.sample_inside(min).is_some());
        assert!(sdf
            .sample_inside(max + Vector3f::new(0.001, 0.0, 0.0))
            .is_none());
        assert!(sdf.sample_inside(min - Vector3f::splat(3.0)).is_none());
        assert!(sdf.sample_inside(Vector3f::splat(f32::NAN)).is_none());
        // Outside, the shape is far away.
        assert_eq!(
            sdf.sample(max + Vector3f::new(3.0, 0.0, 0.0)),
            SDF_FAR_OUTSIDE
        );
    }

    #[test]
    fn boundary_sign_fix_removes_inside_connected_to_the_border() {
        // A box open on top: its inside is one region with the space above
        // the rim, which reaches the border of the bake area.
        let mut open = box_mesh(Vector3f::zero(), Vector3f::splat(3.0));
        open.indices.truncate(open.indices.len() - 6);
        let sdf = bake(&open, BakeMode::AccuratePartitioned, 24);
        for x in 0..sdf.size().x {
            for z in [0, sdf.size().z - 1] {
                assert!(
                    sdf.distance(x, 0, z).unwrap() > 0.0,
                    "border must stay outside"
                );
                assert!(
                    sdf.distance(x, sdf.size().y - 1, z).unwrap() > 0.0,
                    "border must stay outside"
                );
            }
        }
        // A closed box keeps its inside under the same setting.
        let closed = bake(
            &box_mesh(Vector3f::zero(), Vector3f::splat(3.0)),
            BakeMode::AccuratePartitioned,
            24,
        );
        assert!(closed.sample(Vector3f::zero()) < -2.0);
    }

    #[test]
    fn stored_grid_data_round_trips() {
        let baked = bake(
            &box_mesh(Vector3f::zero(), Vector3f::splat(2.0)),
            BakeMode::AccurateNaive,
            16,
        );
        let area = baked.aabb();
        let restore =
            |origin, cell_size: Vector3f, distances: Vec<f32>, area: (Vector3f, Vector3f)| {
                MeshSdf::from_grid(baked.size(), origin, cell_size, area, distances)
            };
        let restored = restore(
            baked.origin(),
            baked.cell_size(),
            baked.distances().to_vec(),
            area,
        )
        .expect("stored data is valid");
        assert_eq!(baked, restored);

        let mut wrong_count = baked.distances().to_vec();
        wrong_count.pop();
        assert_eq!(
            restore(baked.origin(), baked.cell_size(), wrong_count, area).err(),
            Some(MeshSdfError::InvalidGridData)
        );
        let mut non_finite = baked.distances().to_vec();
        non_finite[7] = f32::NAN;
        assert_eq!(
            restore(baked.origin(), baked.cell_size(), non_finite, area).err(),
            Some(MeshSdfError::InvalidGridData)
        );
        let zero_cell = Vector3f::new(baked.cell_size().x, 0.0, baked.cell_size().z);
        assert_eq!(
            restore(baked.origin(), zero_cell, baked.distances().to_vec(), area).err(),
            Some(MeshSdfError::InvalidGridData)
        );
        assert_eq!(
            restore(
                baked.origin(),
                baked.cell_size(),
                baked.distances().to_vec(),
                (area.1, area.0)
            )
            .err(),
            Some(MeshSdfError::InvalidGridData)
        );
    }

    #[test]
    fn stored_data_of_the_upstream_grid_convention_is_read_exactly() {
        // Upstream stores `res` points at the centers of the cells of
        // `min_pos..max_pos`. The same field as a port bake, sampled at
        // those centers, must come back identical from stored data.
        let baked = bake(
            &box_mesh(Vector3f::zero(), Vector3f::splat(2.0)),
            BakeMode::AccurateNaive,
            16,
        );
        let (min, max) = baked.aabb();
        let cells = baked.size() - Vector3i::splat(1);
        let cell = (max - min) / conv::vec3i_to_vec3f(cells);
        let mut origin = min;
        let mut expected = Vec::new();
        for z in 0..cells.z {
            for y in 0..cells.y {
                for x in 0..cells.x {
                    let center = min
                        + (conv::vec3i_to_vec3f(Vector3i::new(x, y, z)) + Vector3f::splat(0.5))
                            * cell;
                    if expected.is_empty() {
                        origin = center;
                    }
                    expected.push(baked.sample_inside(center).expect("center is inside"));
                }
            }
        }
        let restored = MeshSdf::from_grid(cells, origin, cell, (min, max), expected.clone())
            .expect("upstream layout is valid");
        assert_eq!(restored.distances(), expected.as_slice());
        assert_eq!(restored.aabb(), (min, max));
        assert!(restored.sample_inside(min + (max - min) * 0.5).is_some());
        assert!(restored.sample_inside(max).is_none());
    }

    #[test]
    fn a_single_layer_along_an_axis_is_sampled() {
        // `size.y == 1`: every sample reads that one layer.
        let distances = vec![1.0, 2.0, 3.0, 4.0];
        let sdf = MeshSdf::from_grid(
            Vector3i::new(2, 1, 2),
            Vector3f::zero(),
            Vector3f::splat(1.0),
            (Vector3f::zero(), Vector3f::new(1.0, 0.0, 1.0)),
            distances,
        )
        .expect("valid");
        assert_eq!(sdf.sample(Vector3f::new(0.25, 0.0, 0.0)), 1.25);
        assert_eq!(sdf.sample(Vector3f::new(0.0, 0.0, 0.5)), 2.0);
    }

    #[test]
    fn godot_winding_keeps_the_front_face_outside() {
        // The triangle of the `SurfaceTool` documentation: its front face
        // looks at +Z. An open mesh, so the border of the bake area must not
        // be trusted to be outside.
        let mesh = MeshGeometry {
            vertices: vec![
                Vector3f::new(-1.0, -1.0, 0.0),
                Vector3f::new(0.0, 1.0, 0.0),
                Vector3f::new(1.0, -1.0, 0.0),
            ],
            indices: vec![0, 1, 2],
        };
        let sdf = bake_mesh_sdf(
            &mesh,
            MeshSdfBakeSettings {
                mode: BakeMode::AccurateNaive,
                cell_count: 2,
                boundary_sign_fix_enabled: false,
                ..MeshSdfBakeSettings::default()
            },
        )
        .expect("bakes");
        assert!(
            sdf.sample(Vector3f::new(0.0, 0.0, 0.25)) > 0.1,
            "front face is outside"
        );
        assert!(
            sdf.sample(Vector3f::new(0.0, 0.0, -0.25)) < -0.1,
            "back face is inside"
        );
    }

    #[test]
    fn flat_mesh_is_covered_on_both_sides() {
        let mut quad = box_mesh(Vector3f::zero(), Vector3f::new(2.0, 2.0, 0.0));
        // Two triangles are enough to be closed in X and Y.
        quad.indices.truncate(12);
        let sdf = bake(&quad, BakeMode::AccuratePartitioned, 8);
        let (min, max) = sdf.aabb();
        assert!(
            min.z < -0.1 && max.z > 0.1,
            "flat axis spans both sides: {min:?}..{max:?}"
        );
    }

    #[test]
    fn approx_interp_stays_close_to_the_exact_field() {
        let mesh = sphere_mesh(Vector3f::zero(), 5.0);
        let exact = bake(&mesh, BakeMode::AccuratePartitioned, 24);
        let approx = bake(&mesh, BakeMode::ApproxInterp, 24);
        let cell = exact.cell_size().x;
        assert_eq!(exact.size(), approx.size());
        // Node corners are exact.
        let (x, y, z) = (INTERP_NODE, INTERP_NODE, INTERP_NODE);
        assert_eq!(exact.distance(x, y, z), approx.distance(x, y, z));
        for index in 0..exact.distances().len() {
            let a = exact.distances()[index];
            let b = approx.distances()[index];
            // A grid point on the surface has no meaningful sign.
            if a.abs() > 1e-4 {
                assert_eq!(
                    a < 0.0,
                    b < 0.0,
                    "signs differ at {index}: exact {a}, approx {b}"
                );
            }
            // Interpolation within a node errs by less than its diagonal.
            assert!(
                (a - b).abs() <= INTERP_NODE as f32 * cell * 2.0,
                "value differs at {index}: exact {a}, approx {b}"
            );
        }
    }

    #[test]
    fn check_reports_inconsistent_neighbors_only() {
        let mesh = box_mesh(Vector3f::zero(), Vector3f::splat(2.0));
        let sdf = bake(&mesh, BakeMode::AccuratePartitioned, 16);
        assert_eq!(check_mesh_sdf(&sdf, &mesh), Ok(None));

        // One point made too different from its neighbors.
        let mut distances = sdf.distances().to_vec();
        let bad = usize::try_from(
            sdf.size().x / 2
                + sdf.size().x * (sdf.size().y / 2 + sdf.size().y * (sdf.size().z / 2)),
        )
        .expect("index is positive");
        distances[bad] += 5.0;
        let broken = MeshSdf::from_grid(
            sdf.size(),
            sdf.origin(),
            sdf.cell_size(),
            sdf.aabb(),
            distances,
        )
        .expect("valid");
        let error = check_mesh_sdf(&broken, &mesh)
            .expect("mesh is readable")
            .expect("the modified point is reported");
        let (a, b) = (error.first.position, error.second.position);
        let cell = sdf.cell_size().x;
        assert!(
            (v3::distance(a, b) - cell).abs() < 1e-5,
            "neighbors are one cell apart: {a:?} and {b:?}"
        );
        assert!(a == sdf.grid_point(bad) || b == sdf.grid_point(bad));
        for point in [error.first, error.second] {
            let center = (point.triangle[0] + point.triangle[1] + point.triangle[2]) / 3.0;
            assert!(
                center.x.abs() > 1.9 || center.y.abs() > 1.9 || center.z.abs() > 1.9,
                "the reported triangle is on the box: {center:?}"
            );
        }

        let mut empty = mesh.clone();
        empty.indices.clear();
        assert_eq!(check_mesh_sdf(&sdf, &empty), Err(MeshSdfError::EmptyMesh));
    }

    #[test]
    fn invalid_bake_requests_are_refused() {
        let mesh = sphere_mesh(Vector3f::zero(), 2.0);
        let settings = MeshSdfBakeSettings::default();
        let mut empty = mesh.clone();
        empty.indices.clear();
        assert_eq!(
            bake_mesh_sdf(&empty, settings),
            Err(MeshSdfError::EmptyMesh)
        );
        let mut short = mesh.clone();
        short.indices.truncate(short.indices.len() - 1);
        assert_eq!(
            bake_mesh_sdf(&short, settings),
            Err(MeshSdfError::InvalidIndices)
        );
        let mut out_of_range = mesh.clone();
        out_of_range.indices[0] = u32::MAX;
        assert_eq!(
            bake_mesh_sdf(&out_of_range, settings),
            Err(MeshSdfError::InvalidIndices)
        );
        let mut non_finite = mesh.clone();
        non_finite.vertices[0].x = f32::NAN;
        assert_eq!(
            bake_mesh_sdf(&non_finite, settings),
            Err(MeshSdfError::NonFiniteVertex)
        );
        for (cell_count, error) in [
            (0, MeshSdfError::InvalidCellCount),
            (1, MeshSdfError::InvalidCellCount),
            (257, MeshSdfError::InvalidCellCount),
        ] {
            assert_eq!(
                bake_mesh_sdf(
                    &mesh,
                    MeshSdfBakeSettings {
                        cell_count,
                        ..settings
                    }
                ),
                Err(error)
            );
        }
        for margin_ratio in [-1.0, 1.5, f32::NAN] {
            assert_eq!(
                bake_mesh_sdf(
                    &mesh,
                    MeshSdfBakeSettings {
                        margin_ratio,
                        ..settings
                    }
                ),
                Err(MeshSdfError::InvalidMarginRatio)
            );
        }
        for partition_subdiv in [0, 1, 256] {
            assert_eq!(
                bake_mesh_sdf(
                    &mesh,
                    MeshSdfBakeSettings {
                        partition_subdiv,
                        ..settings
                    }
                ),
                Err(MeshSdfError::InvalidPartitionSubdiv)
            );
        }
        // The limits themselves are accepted.
        for (cell_count, margin_ratio, partition_subdiv) in [
            (MIN_CELL_COUNT, MAX_MARGIN_RATIO, MIN_PARTITION_SUBDIV),
            (MAX_CELL_COUNT, MIN_MARGIN_RATIO, MAX_PARTITION_SUBDIV),
        ] {
            check_bake_settings(&MeshSdfBakeSettings {
                cell_count,
                margin_ratio,
                partition_subdiv,
                ..settings
            })
            .expect("limits are valid settings");
        }

        let point = MeshGeometry {
            vertices: vec![Vector3f::zero(); 4],
            indices: vec![0, 1, 2, 0, 2, 3],
        };
        assert_eq!(
            bake_mesh_sdf(&point, settings),
            Err(MeshSdfError::DegenerateMesh)
        );

        let huge = f32::MAX / 2.0;
        let overflowing = MeshGeometry {
            vertices: vec![
                Vector3f::new(-huge, -huge, -huge),
                Vector3f::new(huge, 0.0, 0.0),
                Vector3f::new(0.0, huge, 0.0),
                Vector3f::new(0.0, 0.0, huge),
            ],
            indices: vec![0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2],
        };
        assert_eq!(
            bake_mesh_sdf(&overflowing, settings),
            Err(MeshSdfError::MeshTooLarge)
        );
    }

    #[test]
    fn bake_area_follows_the_margin_on_each_axis() {
        let center = Vector3f::new(1.0, 2.0, 3.0);
        let half = Vector3f::new(4.0, 1.0, 2.0);
        let sdf = bake_mesh_sdf(
            &box_mesh(center, half),
            MeshSdfBakeSettings {
                margin_ratio: 0.5,
                ..MeshSdfBakeSettings::default()
            },
        )
        .expect("bakes");
        let (min, max) = sdf.aabb();
        // Each axis grows by half its own extent.
        // Each axis grows by twice the margin: `ratio` times its extent.
        let grown = half + half * 2.0 * 0.5;
        let near = |a: f32, b: f32| (a - b).abs() < 1e-4;
        assert!(
            near(min.x, center.x - grown.x) && near(max.x, center.x + grown.x),
            "{min:?} {max:?}"
        );
        assert!(
            near(min.y, center.y - grown.y) && near(max.y, center.y + grown.y),
            "{min:?} {max:?}"
        );
        assert!(
            near(min.z, center.z - grown.z) && near(max.z, center.z + grown.z),
            "{min:?} {max:?}"
        );
        // `cell_count` cells along the longest axis, square cells.
        let cells = sdf.size() - Vector3i::splat(1);
        assert_eq!(cells.x, MeshSdfBakeSettings::default().cell_count);
        assert!(v3::is_equal_approx(
            sdf.cell_size(),
            Vector3f::splat(sdf.cell_size().x)
        ));
    }
}
