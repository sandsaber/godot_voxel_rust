//! Spot noise: a grid where every cell holds one "spot" at a hashed place,
//! and a point is 1 inside the spot of its own cell and 0 outside. A port of
//! upstream's `util/noise/spot_noise.h` with its integer hash as it is, so the
//! spots are where upstream's are. Only the containing cell is looked at:
//! that keeps it fast, and lets a spot be cut at the border of its cell.

use crate::math::interval::{Interval, Interval2, Interval3};

/// Upstream `PRIME_X` constant.
pub const SPOT_PRIME_X: i32 = 501_125_321;
/// Upstream `PRIME_Y` constant.
pub const SPOT_PRIME_Y: i32 = 1_136_930_381;
/// Upstream `PRIME_Z` constant.
pub const SPOT_PRIME_Z: i32 = 1_720_413_743;
/// Upstream hash multiplier (`hash *= 0x27d4eb2d`).
pub const SPOT_HASH_MULTIPLIER: i32 = 0x27d4eb2d;

/// The most cells an enumeration visits for a script.
pub const MAX_SPOT_GRID_CELLS: u64 = 65_536;

/// The smallest cell size a spots node takes: upstream refuses a smaller one
/// to avoid a division by zero.
pub const SPOT_MIN_CELL_SIZE: f32 = 0.01;

/// Upstream `hash2`, derived from FastNoiseLite's cellular noise:
/// `hash = seed ^ (p.x * PRIME_X) ^ (p.y * PRIME_Y); hash *= 0x27d4eb2d`.
/// Upstream relies on wrapping 32-bit arithmetic, so the products wrap here.
pub fn spot_hash_2d(cell_x: i32, cell_y: i32, seed: i32) -> i32 {
    let hash = seed ^ cell_x.wrapping_mul(SPOT_PRIME_X) ^ cell_y.wrapping_mul(SPOT_PRIME_Y);
    hash.wrapping_mul(SPOT_HASH_MULTIPLIER)
}

/// Upstream `hash3`: the 3-component construction with `PRIME_Z`.
pub fn spot_hash_3d(cell_x: i32, cell_y: i32, cell_z: i32, seed: i32) -> i32 {
    let hash = seed
        ^ cell_x.wrapping_mul(SPOT_PRIME_X)
        ^ cell_y.wrapping_mul(SPOT_PRIME_Y)
        ^ cell_z.wrapping_mul(SPOT_PRIME_Z);
    hash.wrapping_mul(SPOT_HASH_MULTIPLIER)
}

/// Upstream `hash_to_vec2`: the two 16-bit lanes of the hash mapped into
/// `[0, 1]` (65536 possible locations along each axis).
pub fn spot_hash_to_vec2(h: i32) -> (f32, f32) {
    (
        (h & 0xffff) as f32 / 65535.0,
        ((h >> 16) & 0xffff) as f32 / 65535.0,
    )
}

/// Upstream `hash_to_vec3`: three 10-bit lanes mapped into `[0, 1]`
/// (1024 possible locations along each axis).
pub fn spot_hash_to_vec3(h: i32) -> (f32, f32, f32) {
    (
        (h & 0x3ff) as f32 / 1024.0,
        ((h >> 10) & 0x3ff) as f32 / 1024.0,
        ((h >> 20) & 0x3ff) as f32 / 1024.0,
    )
}

/// Upstream `get_spot_position_2d_norm`: the spot's place in its cell, in
/// `[0, 1]` cell coordinates: `lerp(0.5, hash_to_vec2(h), jitter)`. A jitter
/// of 0 puts the spot at the center of the cell; any jitter keeps it inside.
pub fn spot_position_norm_2d(cell_x: i32, cell_y: i32, jitter: f32, seed: i32) -> (f32, f32) {
    let (hx, hy) = spot_hash_to_vec2(spot_hash_2d(cell_x, cell_y, seed));
    (0.5 + (hx - 0.5) * jitter, 0.5 + (hy - 0.5) * jitter)
}

/// Upstream `get_spot_position_3d_norm`.
pub fn spot_position_norm_3d(
    cell_x: i32,
    cell_y: i32,
    cell_z: i32,
    jitter: f32,
    seed: i32,
) -> (f32, f32, f32) {
    let (hx, hy, hz) = spot_hash_to_vec3(spot_hash_3d(cell_x, cell_y, cell_z, seed));
    (
        0.5 + (hx - 0.5) * jitter,
        0.5 + (hy - 0.5) * jitter,
        0.5 + (hz - 0.5) * jitter,
    )
}

/// The index of the cell holding `position` along one axis. A position out of
/// the range of an `i32` gives the nearest end of it.
fn cell_index(position: f32, cell_size: f32) -> i32 {
    (position / cell_size).floor() as i32
}

/// Upstream `spot_noise_2d`: 1 when `(x, y)` is closer than `spot_size` to
/// the spot of its cell, 0 otherwise.
pub fn spot_noise_2d(
    x: f32,
    y: f32,
    cell_size: f32,
    spot_size: f32,
    jitter: f32,
    seed: i32,
) -> f32 {
    let cell_x = cell_index(x, cell_size);
    let cell_y = cell_index(y, cell_size);
    let (nx, ny) = spot_position_norm_2d(cell_x, cell_y, jitter, seed);
    let dx = (cell_x as f32 + nx) * cell_size - x;
    let dy = (cell_y as f32 + ny) * cell_size - y;
    f32::from(dx * dx + dy * dy < spot_size * spot_size)
}

/// Upstream `spot_noise_3d`.
pub fn spot_noise_3d(
    x: f32,
    y: f32,
    z: f32,
    cell_size: f32,
    spot_size: f32,
    jitter: f32,
    seed: i32,
) -> f32 {
    let cell_x = cell_index(x, cell_size);
    let cell_y = cell_index(y, cell_size);
    let cell_z = cell_index(z, cell_size);
    let (nx, ny, nz) = spot_position_norm_3d(cell_x, cell_y, cell_z, jitter, seed);
    let dx = (cell_x as f32 + nx) * cell_size - x;
    let dy = (cell_y as f32 + ny) * cell_size - y;
    let dz = (cell_z as f32 + nz) * cell_size - z;
    f32::from(dx * dx + dy * dy + dz * dz < spot_size * spot_size)
}

/// The parameters of a `Spots2D` or `Spots3D` node: upstream's `Params`.
/// Only [`SpotNoise::new`] makes one, so a node never holds what it refuses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpotNoise {
    seed: i32,
    cell_size: f32,
    jitter: f32,
}

impl SpotNoise {
    /// Upstream's checks, in its order and with its messages. A parameter
    /// that is not a number is refused too: upstream goes on with it into a
    /// division whose result it never defines.
    pub fn new(seed: i32, cell_size: f32, jitter: f32) -> Result<Self, &'static str> {
        if jitter < 0.0 || jitter.is_nan() {
            return Err("Jitter cannot be negative");
        }
        if jitter > 1.0 {
            return Err("Jitter must be between 0 and 1");
        }
        if cell_size < 0.0 {
            return Err("Cell size cannot be negative");
        }
        if cell_size < SPOT_MIN_CELL_SIZE || cell_size.is_nan() {
            // To avoid division by zero
            return Err("Cell size is too small");
        }
        Ok(Self {
            seed,
            cell_size,
            jitter,
        })
    }

    /// Deterministic seed.
    pub fn seed(&self) -> i32 {
        self.seed
    }

    /// Size of a cell of the grid.
    pub fn cell_size(&self) -> f32 {
        self.cell_size
    }

    /// How far from the center of its cell a spot is placed: 0 at the
    /// center, 1 anywhere in the cell.
    pub fn jitter(&self) -> f32 {
        self.jitter
    }

    /// [`spot_noise_2d`] with these parameters.
    pub fn noise_2d(&self, x: f32, y: f32, spot_size: f32) -> f32 {
        spot_noise_2d(x, y, self.cell_size, spot_size, self.jitter, self.seed)
    }

    /// [`spot_noise_3d`] with these parameters.
    pub fn noise_3d(&self, x: f32, y: f32, z: f32, spot_size: f32) -> f32 {
        spot_noise_3d(x, y, z, self.cell_size, spot_size, self.jitter, self.seed)
    }

    /// [`spot_noise_2d_range`] with these parameters.
    pub fn range_2d(&self, pos: Interval2, spot_size: Interval) -> Interval {
        spot_noise_2d_range(pos, self.cell_size, spot_size, self.jitter, self.seed)
    }

    /// [`spot_noise_3d_range`] with these parameters.
    pub fn range_3d(&self, pos: Interval3, spot_size: Interval) -> Interval {
        spot_noise_3d_range(pos, self.cell_size, spot_size, self.jitter, self.seed)
    }
}

/// A snapshot of the grid `ZN_SpotNoise` describes: the same noise with a
/// radius fixed on the resource instead of an input of a node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpotGridConfig {
    /// Grid cell size (strictly positive finite).
    pub cell_size: f32,
    /// Per-cell center jitter (unit float in `[0, 1]`).
    pub jitter: f32,
    /// Spot radius (strictly positive finite).
    pub spot_radius: f32,
    /// Deterministic seed.
    pub seed: i32,
}

impl SpotGridConfig {
    /// The pinned property constraints: `cell_size` and `spot_radius` finite
    /// and positive, `jitter` a unit float.
    pub fn new(
        cell_size: f32,
        jitter: f32,
        spot_radius: f32,
        seed: i32,
    ) -> Result<Self, &'static str> {
        check_positive_finite(cell_size)?;
        check_unit(jitter)?;
        check_positive_finite(spot_radius)?;
        Ok(Self {
            cell_size,
            jitter,
            spot_radius,
            seed,
        })
    }
}

fn check_positive_finite(value: f32) -> Result<f32, &'static str> {
    if !value.is_finite() || value <= 0.0 {
        return Err("value must be finite and strictly positive");
    }
    Ok(value)
}

fn check_unit(value: f32) -> Result<f32, &'static str> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err("value must be finite and between zero and one");
    }
    Ok(value)
}

/// World-space center of the spot of 2D cell `(cell_x, cell_y)`: upstream's
/// `(cell_origin_norm + spot_pos_norm) * cell_size`. The noise and the area
/// enumeration both take it from here, so they agree on where spots are.
pub fn spot_center_2d(cfg: SpotGridConfig, cell_x: i32, cell_y: i32) -> (f32, f32) {
    let (nx, ny) = spot_position_norm_2d(cell_x, cell_y, cfg.jitter, cfg.seed);
    (
        (cell_x as f32 + nx) * cfg.cell_size,
        (cell_y as f32 + ny) * cfg.cell_size,
    )
}

/// World-space center of the spot of 3D cell `(cell_x, cell_y, cell_z)`.
pub fn spot_center_3d(
    cfg: SpotGridConfig,
    cell_x: i32,
    cell_y: i32,
    cell_z: i32,
) -> (f32, f32, f32) {
    let (nx, ny, nz) = spot_position_norm_3d(cell_x, cell_y, cell_z, cfg.jitter, cfg.seed);
    (
        (cell_x as f32 + nx) * cfg.cell_size,
        (cell_y as f32 + ny) * cfg.cell_size,
        (cell_z as f32 + nz) * cfg.cell_size,
    )
}

/// 2D spot-noise field value at `(x, y)`.
pub fn spot_grid_noise_2d(cfg: SpotGridConfig, x: f32, y: f32) -> f32 {
    let cell_x = cell_index(x, cfg.cell_size);
    let cell_y = cell_index(y, cfg.cell_size);
    let (center_x, center_y) = spot_center_2d(cfg, cell_x, cell_y);
    let dx = center_x - x;
    let dy = center_y - y;
    f32::from(dx * dx + dy * dy < cfg.spot_radius * cfg.spot_radius)
}

/// 3D spot-noise field value at `(x, y, z)`.
pub fn spot_grid_noise_3d(cfg: SpotGridConfig, x: f32, y: f32, z: f32) -> f32 {
    let cell_x = cell_index(x, cfg.cell_size);
    let cell_y = cell_index(y, cfg.cell_size);
    let cell_z = cell_index(z, cfg.cell_size);
    let (center_x, center_y, center_z) = spot_center_3d(cfg, cell_x, cell_y, cell_z);
    let dx = center_x - x;
    let dy = center_y - y;
    let dz = center_z - z;
    f32::from(dx * dx + dy * dy + dz * dz < cfg.spot_radius * cfg.spot_radius)
}

/// Inclusive cell-index range covering `[axis_min, axis_max]`: the cells
/// whose own spot can lie inside it, since a jittered center never leaves its
/// cell. The `f32` to `i32` conversion saturates at the ends of the range.
fn spot_cell_index_range(axis_min: f32, axis_max: f32, cell_size: f32) -> (i32, i32) {
    (
        cell_index(axis_min, cell_size),
        cell_index(axis_max, cell_size),
    )
}

/// Number of cells covered by an index range (always at least 1), with an
/// overflow surfaced as an error.
fn spot_cell_axis_work(first: i32, last: i32) -> Result<u64, &'static str> {
    let span =
        u64::try_from(last.saturating_sub(first)).map_err(|_| "grid cell count overflowed")?;
    span.checked_add(1).ok_or("grid cell count overflowed")
}

/// The spot centers (exactly one per grid cell) whose jittered center lies
/// inside `rect = (min_x, min_y, max_x, max_y)`. An inverted rect gives none
/// and a non-finite one an error; the visited-cell count is bounded by
/// [`MAX_SPOT_GRID_CELLS`].
pub fn spot_centers_in_rect(
    cfg: SpotGridConfig,
    rect: (f32, f32, f32, f32),
) -> Result<Vec<(f32, f32)>, &'static str> {
    let (min_x, min_y, max_x, max_y) = rect;
    if ![min_x, min_y, max_x, max_y].iter().all(|v| v.is_finite()) {
        return Err("rect bounds must be finite");
    }
    if min_x > max_x || min_y > max_y {
        return Ok(Vec::new());
    }
    let (x_first, x_last) = spot_cell_index_range(min_x, max_x, cfg.cell_size);
    let (y_first, y_last) = spot_cell_index_range(min_y, max_y, cfg.cell_size);
    let work = spot_cell_axis_work(x_first, x_last)?
        .checked_mul(spot_cell_axis_work(y_first, y_last)?)
        .ok_or("grid cell count overflowed")?;
    if work > MAX_SPOT_GRID_CELLS {
        return Err("grid cell count exceeds the script workload limit");
    }
    let mut centers = Vec::new();
    for cell_y in y_first..=y_last {
        for cell_x in x_first..=x_last {
            let (center_x, center_y) = spot_center_2d(cfg, cell_x, cell_y);
            // End-exclusive containment, matching upstream's Rect2::has_point
            // filter in get_spot_positions_in_area_2d: adjacent rects
            // partitioning an area report each boundary spot exactly once.
            if center_x.is_finite()
                && center_y.is_finite()
                && center_x >= min_x
                && center_x < max_x
                && center_y >= min_y
                && center_y < max_y
            {
                centers.push((center_x, center_y));
            }
        }
    }
    Ok(centers)
}

/// The spot centers (exactly one per 3D grid cell) whose jittered center lies
/// inside `aabb = (min_x, min_y, min_z, max_x, max_y, max_z)`, bounded like
/// [`spot_centers_in_rect`].
pub fn spot_centers_in_aabb(
    cfg: SpotGridConfig,
    aabb: (f32, f32, f32, f32, f32, f32),
) -> Result<Vec<(f32, f32, f32)>, &'static str> {
    let (min_x, min_y, min_z, max_x, max_y, max_z) = aabb;
    if ![min_x, min_y, min_z, max_x, max_y, max_z]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err("aabb bounds must be finite");
    }
    if min_x > max_x || min_y > max_y || min_z > max_z {
        return Ok(Vec::new());
    }
    let (x_first, x_last) = spot_cell_index_range(min_x, max_x, cfg.cell_size);
    let (y_first, y_last) = spot_cell_index_range(min_y, max_y, cfg.cell_size);
    let (z_first, z_last) = spot_cell_index_range(min_z, max_z, cfg.cell_size);
    let z_work = spot_cell_axis_work(z_first, z_last)?;
    let work = spot_cell_axis_work(x_first, x_last)?
        .checked_mul(spot_cell_axis_work(y_first, y_last)?)
        .and_then(|xy| xy.checked_mul(z_work))
        .ok_or("grid cell count overflowed")?;
    if work > MAX_SPOT_GRID_CELLS {
        return Err("grid cell count exceeds the script workload limit");
    }
    let mut positions = Vec::new();
    for cell_z in z_first..=z_last {
        for cell_y in y_first..=y_last {
            for cell_x in x_first..=x_last {
                let (center_x, center_y, center_z) = spot_center_3d(cfg, cell_x, cell_y, cell_z);
                // End-exclusive containment, matching upstream's
                // AABB::has_point filter (see the 2D variant).
                if center_x.is_finite()
                    && center_y.is_finite()
                    && center_z.is_finite()
                    && center_x >= min_x
                    && center_x < max_x
                    && center_y >= min_y
                    && center_y < max_y
                    && center_z >= min_z
                    && center_z < max_z
                {
                    positions.push((center_x, center_y, center_z));
                }
            }
        }
    }
    Ok(positions)
}

/// How many cells a range spans on an axis, at least one. An axis without an
/// end is more cells than any limit.
fn cell_count(first: f32, last: f32, cell_size: f32) -> Option<u64> {
    let first = i64::from(cell_index(first, cell_size));
    let last = i64::from(cell_index(last, cell_size));
    u64::try_from(last - first)
        .ok()
        .and_then(|span| span.checked_add(1))
}

/// Whether two boxes meet, as upstream's `box_intersects`.
fn boxes_meet(a_min: [f32; 3], a_max: [f32; 3], b_min: [f32; 3], b_max: [f32; 3]) -> bool {
    (0..3).all(|axis| a_min[axis] < b_max[axis] && b_min[axis] < a_max[axis])
}

/// Upstream `spot_noise_2d_range`: what [`spot_noise_2d`] gives over a box.
/// A box too large to look through cell by cell is taken to hold a spot.
pub fn spot_noise_2d_range(
    pos: Interval2,
    cell_size: f32,
    spot_size: Interval,
    jitter: f32,
    seed: i32,
) -> Interval {
    let [min_x, min_y, max_x, max_y] = [pos.x.min, pos.y.min, pos.x.max, pos.y.max];
    // More than ten cells to look at: assume the box meets a spot.
    let too_many_cells = match (
        cell_count(min_x, max_x, cell_size),
        cell_count(min_y, max_y, cell_size),
    ) {
        (Some(cells_x), Some(cells_y)) => cells_x.saturating_mul(cells_y) > 10,
        _ => true,
    };
    if too_many_cells {
        return Interval::new(0.0, 1.0);
    }
    // A box two cells thick on its thinnest axis meets a spot.
    if pos.x.length().min(pos.y.length()) >= 2.0 * cell_size {
        return Interval::new(0.0, 1.0);
    }
    let box_min = [min_x, min_y, 0.0];
    let box_max = [max_x, max_y, 0.0];
    for cell_y in cell_index(min_y, cell_size)..=cell_index(max_y, cell_size) {
        for cell_x in cell_index(min_x, cell_size)..=cell_index(max_x, cell_size) {
            let (center_x, center_y) = spot_center_2d(
                SpotGridConfig {
                    cell_size,
                    jitter,
                    spot_radius: 0.0,
                    seed,
                },
                cell_x,
                cell_y,
            );
            let reach = spot_size.max;
            if boxes_meet(
                [center_x - reach, center_y - reach, -1.0],
                [center_x + reach, center_y + reach, 1.0],
                box_min,
                box_max,
            ) {
                return Interval::new(0.0, 1.0);
            }
        }
    }
    Interval::single(0.0)
}

/// Upstream `spot_noise_3d_range`.
pub fn spot_noise_3d_range(
    pos: Interval3,
    cell_size: f32,
    spot_size: Interval,
    jitter: f32,
    seed: i32,
) -> Interval {
    let [min_x, min_y, min_z, max_x, max_y, max_z] = [
        pos.x.min, pos.y.min, pos.z.min, pos.x.max, pos.y.max, pos.z.max,
    ];
    // More than thirty cells to look at.
    let too_many_cells = match (
        cell_count(min_x, max_x, cell_size),
        cell_count(min_y, max_y, cell_size),
        cell_count(min_z, max_z, cell_size),
    ) {
        (Some(cells_x), Some(cells_y), Some(cells_z)) => {
            cells_x.saturating_mul(cells_y).saturating_mul(cells_z) > 30
        }
        _ => true,
    };
    if too_many_cells {
        return Interval::new(0.0, 1.0);
    }
    let thinnest = pos.x.length().min(pos.y.length()).min(pos.z.length());
    if thinnest >= 2.0 * cell_size {
        return Interval::new(0.0, 1.0);
    }
    let box_min = [min_x, min_y, min_z];
    let box_max = [max_x, max_y, max_z];
    let config = SpotGridConfig {
        cell_size,
        jitter,
        spot_radius: 0.0,
        seed,
    };
    for cell_z in cell_index(min_z, cell_size)..=cell_index(max_z, cell_size) {
        for cell_y in cell_index(min_y, cell_size)..=cell_index(max_y, cell_size) {
            for cell_x in cell_index(min_x, cell_size)..=cell_index(max_x, cell_size) {
                let (center_x, center_y, center_z) = spot_center_3d(config, cell_x, cell_y, cell_z);
                let reach = spot_size.max;
                if boxes_meet(
                    [center_x - reach, center_y - reach, center_z - reach],
                    [center_x + reach, center_y + reach, center_z + reach],
                    box_min,
                    box_max,
                ) {
                    return Interval::new(0.0, 1.0);
                }
            }
        }
    }
    Interval::single(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(x: f32, y: f32) -> Interval2 {
        Interval2 {
            x: Interval::single(x),
            y: Interval::single(y),
        }
    }

    #[test]
    fn the_hash_is_upstreams() {
        assert_eq!(SPOT_PRIME_X, 501_125_321);
        assert_eq!(SPOT_PRIME_Y, 1_136_930_381);
        assert_eq!(SPOT_PRIME_Z, 1_720_413_743);
        assert_eq!(SPOT_HASH_MULTIPLIER, 0x27d4eb2d);
        // A seed-only hash (cell 0,0) is the multiplier itself.
        assert_eq!(spot_hash_2d(0, 0, 1), 0x27d4eb2d);
        for cell in -3..=3i32 {
            let (a, b) = spot_hash_to_vec2(spot_hash_2d(cell, cell * 2, 42));
            assert!((0.0..=1.0).contains(&a) && (0.0..=1.0).contains(&b));
            let (a, b, c) = spot_hash_to_vec3(spot_hash_3d(cell, -cell, cell + 7, 42));
            assert!(
                (0.0..=1.0).contains(&a) && (0.0..=1.0).contains(&b) && (0.0..=1.0).contains(&c)
            );
        }
        // A jitter of 0 puts the spot at the center of its cell.
        assert_eq!(spot_position_norm_2d(5, -9, 0.0, 7), (0.5, 0.5));
        assert_eq!(spot_position_norm_3d(5, -9, 2, 0.0, 7), (0.5, 0.5, 0.5));
        for cell in -2..=2i32 {
            let (nx, ny) = spot_position_norm_2d(cell, cell, 1.0, 1337);
            assert!((0.0..=1.0).contains(&nx) && (0.0..=1.0).contains(&ny));
        }
    }

    #[test]
    fn a_point_is_inside_the_spot_of_its_cell() {
        // The center of a spot is inside it, a point a radius away is not.
        let (cx, cy) = spot_position_norm_2d(3, -4, 0.9, 1337);
        let x = (3.0 + cx) * 8.0;
        let y = (-4.0 + cy) * 8.0;
        assert_eq!(spot_noise_2d(x, y, 8.0, 2.0, 0.9, 1337), 1.0);
        assert_eq!(spot_noise_2d(x + 1.9, y, 8.0, 2.0, 0.9, 1337), 1.0);
        assert_eq!(spot_noise_2d(x + 2.0, y, 8.0, 2.0, 0.9, 1337), 0.0);
        let (cx, cy, cz) = spot_position_norm_3d(3, -4, 5, 0.9, 1337);
        let (x, y, z) = ((3.0 + cx) * 8.0, (-4.0 + cy) * 8.0, (5.0 + cz) * 8.0);
        assert_eq!(spot_noise_3d(x, y, z, 8.0, 2.0, 0.9, 1337), 1.0);
        assert_eq!(spot_noise_3d(x, y, z + 2.0, 8.0, 2.0, 0.9, 1337), 0.0);
    }

    #[test]
    fn the_resource_and_the_node_agree_on_where_the_spots_are() {
        let cfg = SpotGridConfig::new(8.0, 0.9, 4.0, 1337).unwrap();
        for x in -40..40 {
            for y in -40..40 {
                let (x, y) = (x as f32 * 0.75, y as f32 * 0.75);
                assert_eq!(
                    spot_grid_noise_2d(cfg, x, y),
                    spot_noise_2d(x, y, cfg.cell_size, cfg.spot_radius, cfg.jitter, cfg.seed)
                );
                assert_eq!(
                    spot_grid_noise_3d(cfg, x, y, 3.5),
                    spot_noise_3d(
                        x,
                        y,
                        3.5,
                        cfg.cell_size,
                        cfg.spot_radius,
                        cfg.jitter,
                        cfg.seed
                    )
                );
            }
        }
    }

    #[test]
    fn enumeration_is_bounded_and_inverted_areas_are_empty() {
        let cfg = SpotGridConfig::new(1.0, 0.5, 0.5, 1).unwrap();
        assert!(spot_centers_in_rect(cfg, (0.0, 0.0, 1000.0, 1000.0)).is_err());
        assert!(spot_centers_in_aabb(cfg, (0.0, 0.0, 0.0, 1000.0, 10.0, 1000.0)).is_err());
        assert!(spot_centers_in_aabb(cfg, (0.0, 0.0, 0.0, 4.0, 1_000_000.0, 4.0)).is_err());
        assert_eq!(
            spot_centers_in_aabb(cfg, (0.0, 0.0, 0.0, 4.0, 4.0, 4.0))
                .unwrap()
                .len(),
            64
        );
        assert!(spot_centers_in_rect(cfg, (10.0, 10.0, -10.0, -10.0))
            .unwrap()
            .is_empty());
        assert!(spot_centers_in_aabb(cfg, (0.0, 5.0, 0.0, 10.0, -5.0, 10.0))
            .unwrap()
            .is_empty());
        assert!(spot_centers_in_rect(cfg, (f32::NAN, 0.0, 1.0, 1.0)).is_err());
        assert!(spot_centers_in_aabb(cfg, (0.0, 0.0, 0.0, f32::INFINITY, 1.0, 1.0)).is_err());
        assert!(SpotGridConfig::new(0.0, 0.5, 1.0, 1).is_err());
        assert!(SpotGridConfig::new(1.0, 1.5, 1.0, 1).is_err());
    }

    #[test]
    fn the_range_is_what_the_noise_gives_over_a_box() {
        // A point away from any spot is 0, alone.
        let (cx, cy) = spot_position_norm_2d(0, 0, 0.9, 1337);
        let far = point(cx * 32.0 + 20.0, cy * 32.0 + 20.0);
        assert_eq!(
            spot_noise_2d_range(far, 32.0, Interval::single(5.0), 0.9, 1337),
            Interval::single(0.0)
        );
        assert_eq!(
            spot_noise_3d_range(
                Interval3 {
                    x: far.x,
                    y: far.y,
                    z: Interval::single(1.0)
                },
                32.0,
                Interval::single(5.0),
                0.9,
                1337
            ),
            Interval::single(0.0)
        );
        // The center of a spot is in a box, and so is its rim: the full range.
        let center = point(cx * 32.0, cy * 32.0);
        assert_eq!(
            spot_noise_2d_range(center, 32.0, Interval::single(5.0), 0.9, 1337),
            Interval::new(0.0, 1.0)
        );
        // A box too large to look through is taken to hold a spot, and so is one with no end.
        let wide = Interval2 {
            x: Interval::new(-1000.0, 1000.0),
            y: Interval::new(-1.0, 1.0),
        };
        assert_eq!(
            spot_noise_2d_range(wide, 32.0, Interval::single(5.0), 0.9, 1337),
            Interval::new(0.0, 1.0)
        );
        let endless = Interval2 {
            x: Interval::new(f32::NEG_INFINITY, 0.0),
            y: Interval::single(3.0),
        };
        assert_eq!(
            spot_noise_2d_range(endless, 32.0, Interval::single(5.0), 0.9, 1337),
            Interval::new(0.0, 1.0)
        );
        let endless3 = Interval3 {
            x: Interval::new(f32::NEG_INFINITY, f32::INFINITY),
            y: Interval::single(3.0),
            z: Interval::single(4.0),
        };
        assert_eq!(
            spot_noise_3d_range(endless3, 32.0, Interval::single(5.0), 0.9, 1337),
            Interval::new(0.0, 1.0)
        );
        // A small radius around a point away from the spot stays 0; a radius reaching the spot widens the range.
        let (near_x, near_y) = (cx * 32.0 + 7.0, cy * 32.0);
        let near = point(near_x, near_y);
        assert_eq!(
            spot_noise_2d_range(near, 32.0, Interval::single(1.0), 0.9, 1337),
            Interval::single(0.0)
        );
        assert_eq!(
            spot_noise_2d_range(near, 32.0, Interval::new(1.0, 9.0), 0.9, 1337),
            Interval::new(0.0, 1.0)
        );
    }

    #[test]
    fn the_parameters_of_a_node_are_checked_as_upstream_does() {
        let spot = SpotNoise::new(42, 32.0, 0.9).unwrap();
        assert_eq!(
            (spot.seed(), spot.cell_size(), spot.jitter()),
            (42, 32.0, 0.9)
        );
        assert_eq!(SpotNoise::new(42, 32.0, 0.9), Ok(spot));
        // Both ends of each range are taken, and so is the smallest cell.
        SpotNoise::new(i32::MIN, SPOT_MIN_CELL_SIZE, 0.0).unwrap();
        SpotNoise::new(i32::MAX, 1.0e6, 1.0).unwrap();
        for (cell_size, jitter, message) in [
            (32.0, -0.1, "Jitter cannot be negative"),
            (32.0, 1.5, "Jitter must be between 0 and 1"),
            (-1.0, 0.9, "Cell size cannot be negative"),
            (0.0, 0.9, "Cell size is too small"),
            (0.009, 0.9, "Cell size is too small"),
            (f32::NAN, 0.9, "Cell size is too small"),
            (32.0, f32::NAN, "Jitter cannot be negative"),
        ] {
            assert_eq!(
                SpotNoise::new(1, cell_size, jitter).unwrap_err(),
                message,
                "cell {cell_size}, jitter {jitter}"
            );
        }
        // The jitter comes first, as upstream checks it.
        assert_eq!(
            SpotNoise::new(1, -1.0, -1.0).unwrap_err(),
            "Jitter cannot be negative"
        );
    }

    #[test]
    fn a_node_reads_what_the_noise_does() {
        let spot = SpotNoise::new(1337, 8.0, 0.9).unwrap();
        let config = SpotGridConfig {
            cell_size: spot.cell_size(),
            jitter: spot.jitter(),
            spot_radius: 0.0,
            seed: spot.seed(),
        };
        let (cx, cy, cz) = spot_center_3d(config, 3, -4, 5);
        for step in [-3.0, -1.5, 0.0, 0.75, 2.0, 9.0] {
            let (x, y, z) = (cx + step, cy - step * 0.5, cz + step * 2.0);
            assert_eq!(
                spot.noise_2d(x, y, 2.0),
                spot_noise_2d(x, y, 8.0, 2.0, 0.9, 1337)
            );
            assert_eq!(
                spot.noise_3d(x, y, z, 2.0),
                spot_noise_3d(x, y, z, 8.0, 2.0, 0.9, 1337)
            );
            let box2 = Interval2 {
                x: Interval::new(x - 1.0, x + 1.0),
                y: Interval::single(y),
            };
            assert_eq!(
                spot.range_2d(box2, Interval::single(2.0)),
                spot_noise_2d_range(box2, 8.0, Interval::single(2.0), 0.9, 1337)
            );
            let box3 = Interval3 {
                x: Interval::new(x - 1.0, x + 1.0),
                y: Interval::single(y),
                z: Interval::single(z),
            };
            assert_eq!(
                spot.range_3d(box3, Interval::single(2.0)),
                spot_noise_3d_range(box3, 8.0, Interval::single(2.0), 0.9, 1337)
            );
        }
        // A box on the center of a spot holds a 1.
        let center = Interval2 {
            x: Interval::new(cx - 0.5, cx + 0.5),
            y: Interval::new(cy - 0.5, cy + 0.5),
        };
        assert_eq!(
            spot.range_2d(center, Interval::single(2.0)),
            Interval::new(0.0, 1.0)
        );
    }
}
