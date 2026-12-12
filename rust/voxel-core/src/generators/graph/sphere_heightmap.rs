//! Upstream's `SdfSphereHeightmap` node: the signed distance to a sphere
//! whose surface is lifted by a heightmap in panoramic projection (an
//! equirectangular sky image), which generates planets from a heightmap.
//!
//! Two things are here, as upstream has them in `nodes/image.h` and
//! `image_range_grid.cpp`: the distance, and the range grid that tells what
//! the heightmap gives over a whole area of it without a sample per pixel, so
//! that a block's range can be found.

use crate::generators::graph::image::Image2D;
use crate::math::funcs::ceildiv;
use crate::math::interval::{self as iv, Interval, OptionalInterval};
use std::sync::Arc;

/// Whether a count of pixels is a power of two: an image repeats sooner when
/// it is not.
fn is_power_of_two(pixels: i32) -> bool {
    u32::try_from(pixels).is_ok_and(|pixels| pixels.is_power_of_two())
}

/// `1 / (2π)`: an angle as a fraction of a turn.
const INV_TAU: f32 = 0.159_154_94;

/// The side of a chunk of the image at the first level of the grid, in pixels.
const LOD_BASE: u32 = 4;

/// How many levels the grid has at most.
const MAX_LODS: usize = 16;

/// The least and the greatest value of an image over each area of it, at
/// several levels of detail. The first level takes chunks of 16×16 pixels and
/// every next one four of the level before.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImageRangeGrid {
    levels: Vec<Level>,
    pixels_x: i32,
    pixels_y: i32,
    pixels_x_is_power_of_2: bool,
    pixels_y_is_power_of_2: bool,
    total: Interval,
}

#[derive(Debug, Clone, PartialEq)]
struct Level {
    /// The range of one chunk, row by row.
    data: Vec<Interval>,
    /// The size in chunks.
    size_x: i32,
    size_y: i32,
}

/// The least and the greatest value of the pixels in a rectangle of an image.
fn rectangle_range(image: &Image2D, min_x: i32, min_y: i32, max_x: i32, max_y: i32) -> Interval {
    let mut range = Interval::single(image.get_pixel(min_x as u32, min_y as u32));
    for y in min_y..max_y {
        for x in min_x..max_x {
            range.add_point(image.get_pixel(x as u32, y as u32));
        }
    }
    range
}

/// Where an interval of pixel coordinates lies in an image that repeats past
/// every edge: whole pixels, in a space twice the length of the image.
fn interval_to_pixels_repeat(interval: Interval, image_len: i64) -> (i64, i64) {
    let mut min = interval.min.floor() as i64;
    let max = (interval.max.ceil() as f64) as i64;
    // A length that overflows a pixel count is one that covers everything.
    if !interval.min.is_finite() || max.saturating_sub(min) >= image_len {
        return (0, image_len);
    }
    let length = max - min;
    min = min.rem_euclid(image_len);
    let mut max = max.rem_euclid(image_len);
    if min > max {
        max = min + length;
    }
    if min < 0 {
        min += image_len;
        max += image_len;
    }
    (min, max)
}

impl ImageRangeGrid {
    /// The grid of an image. An empty one has no level and a range of zero.
    pub fn generate(&mut self, image: &Image2D) {
        self.levels.clear();
        self.pixels_x = image.width() as i32;
        self.pixels_y = image.height() as i32;
        self.pixels_x_is_power_of_2 = is_power_of_two(self.pixels_x);
        self.pixels_y_is_power_of_2 = is_power_of_two(self.pixels_y);
        self.total = Interval::single(0.0);
        if self.pixels_x == 0 || self.pixels_y == 0 {
            return;
        }
        let chunk = 1 << LOD_BASE;
        let (size_x, size_y) = (ceildiv(self.pixels_x, chunk), ceildiv(self.pixels_y, chunk));
        let mut data = Vec::with_capacity((size_x * size_y) as usize);
        for cy in 0..size_y {
            for cx in 0..size_x {
                let (min_x, min_y) = (cx * chunk, cy * chunk);
                data.push(rectangle_range(
                    image,
                    min_x,
                    min_y,
                    (min_x + chunk).min(self.pixels_x),
                    (min_y + chunk).min(self.pixels_y),
                ));
            }
        }
        self.levels.push(Level {
            data,
            size_x,
            size_y,
        });
        // Every next level out of four chunks of the one before.
        while self.levels.len() < MAX_LODS {
            let previous = self.levels.last().expect("a first level");
            if previous.size_x == 1 && previous.size_y == 1 {
                break;
            }
            let (size_x, size_y) = (ceildiv(previous.size_x, 2), ceildiv(previous.size_y, 2));
            let mut data = Vec::with_capacity((size_x * size_y) as usize);
            for cy in 0..size_y {
                let source_y = (cy * 2).min(previous.size_y);
                for cx in 0..size_x {
                    let source_x = (cx * 2).min(previous.size_x);
                    let chunk = |x: i32, y: i32| previous.data[(x + y * previous.size_x) as usize];
                    let mut range = chunk(source_x, source_y);
                    if source_x + 1 < previous.size_x {
                        range.add_interval(chunk(source_x + 1, source_y));
                    }
                    if source_y + 1 < previous.size_y {
                        range.add_interval(chunk(source_x, source_y + 1));
                    }
                    if source_x + 1 < previous.size_x && source_y + 1 < previous.size_y {
                        range.add_interval(chunk(source_x + 1, source_y + 1));
                    }
                    data.push(range);
                }
            }
            self.levels.push(Level {
                data,
                size_x,
                size_y,
            });
        }
        let last = self.levels.last().expect("a first level");
        let mut total = last.data[0];
        for range in &last.data {
            total.add_interval(*range);
        }
        self.total = total;
    }

    /// The range of the whole image.
    pub fn range(&self) -> Interval {
        self.total
    }

    /// An upper bound of the range of the image over an area of it, in pixel
    /// coordinates. An area past an edge of the image continues at the
    /// opposite one, as if the image repeated forever.
    pub fn range_repeat(&self, x: Interval, y: Interval) -> Interval {
        if self.levels.is_empty() {
            return self.total;
        }
        let (min_x, max_x) = interval_to_pixels_repeat(x, i64::from(self.pixels_x));
        let (min_y, max_y) = interval_to_pixels_repeat(y, i64::from(self.pixels_y));
        // The coarsest level whose chunks are no larger than half the area:
        // fewer of them to look at.
        let chunk = 1_i64 << LOD_BASE;
        let mut pixel_length = (max_x - min_x).max(max_y - min_y);
        let mut index = 0usize;
        while pixel_length > chunk * 2 && index + 1 < self.levels.len() {
            index += 1;
            pixel_length >>= 1;
        }
        let shift = LOD_BASE + index as u32;
        let (chunk_min_x, chunk_min_y) = (min_x >> shift, min_y >> shift);
        let (mut chunk_max_x, mut chunk_max_y) = (max_x >> shift, max_y >> shift);
        // An image whose size is not a power of two repeats sooner than its
        // rounded-up chunks: an area crossing that edge reaches a chunk
        // further.
        if !self.pixels_x_is_power_of_2 && max_x >= i64::from(self.pixels_x) {
            chunk_max_x += 1;
        }
        if !self.pixels_y_is_power_of_2 && max_y >= i64::from(self.pixels_y) {
            chunk_max_y += 1;
        }
        let level = &self.levels[index];
        let (size_x, size_y) = (i64::from(level.size_x), i64::from(level.size_y));
        let at = |chunk_x: i64, chunk_y: i64| {
            level.data[(chunk_x.rem_euclid(size_x) + chunk_y.rem_euclid(size_y) * size_x) as usize]
        };
        let mut range = at(chunk_min_x, chunk_min_y);
        for chunk_y in chunk_min_y..=chunk_max_y {
            for chunk_x in chunk_min_x..=chunk_max_x {
                range.add_interval(at(chunk_x, chunk_y));
            }
        }
        range
    }
}

/// A heightmap on a sphere: what upstream's `SdfSphereHeightmap` node holds.
/// The sphere has `radius`, and the image lifts its surface by `factor` times
/// the image's value, read in panoramic projection: an equirectangular map,
/// as planets are made from.
#[derive(Debug, Clone)]
pub struct SphereHeightmap {
    image: Arc<Image2D>,
    /// What the image gives over each area of it.
    ranges: ImageRangeGrid,
    radius: f32,
    factor: f32,
    /// The range of the image's values, times the factor: how far the surface
    /// can move.
    heights: Interval,
}

impl PartialEq for SphereHeightmap {
    fn eq(&self, other: &Self) -> bool {
        self.image == other.image
            && self.ranges == other.ranges
            && self.radius == other.radius
            && self.factor == other.factor
    }
}

impl SphereHeightmap {
    /// `Err` for an image without pixels. Upstream's node refuses that one no
    /// earlier than at its first sample.
    pub fn new(image: Arc<Image2D>, radius: f32, factor: f32) -> Result<Self, String> {
        if image.width() == 0 || image.height() == 0 {
            return Err("Image is empty".to_owned());
        }
        Ok(Self::build(image, radius, factor))
    }

    /// The sphere alone: no image lifts it. What a compact spec keeps of the
    /// node, which cannot carry an image.
    pub fn plain(radius: f32, factor: f32) -> Self {
        Self::build(Arc::new(Image2D::new_filled(1, 1, 0.0)), radius, factor)
    }

    /// Built without the check. An image without pixels gives no lift, since
    /// every sample of it reads zero.
    fn build(image: Arc<Image2D>, radius: f32, factor: f32) -> Self {
        let mut ranges = ImageRangeGrid::default();
        ranges.generate(&image);
        let heights = ranges.range() * factor;
        Self {
            image,
            ranges,
            radius,
            factor,
            heights: Interval::from_unordered(heights.min, heights.max),
        }
    }

    /// The sphere's radius.
    pub fn image(&self) -> &Image2D {
        &self.image
    }

    /// The image, shared: what the node holds.
    pub fn shared_image(&self) -> &Arc<Image2D> {
        &self.image
    }

    pub fn radius(&self) -> f32 {
        self.radius
    }

    pub fn factor(&self) -> f32 {
        self.factor
    }

    /// How far the surface can move: the image's range of values times the
    /// factor.
    pub fn heights(&self) -> Interval {
        self.heights
    }

    /// The signed distance to the surface at `(x, y, z)`.
    pub fn sdf(&self, x: f32, y: f32, z: f32) -> f32 {
        let d = (x * x + y * y + z * z).sqrt() + 0.0001;
        let sd = d - self.radius;
        // Far enough from the surface the heightmap changes nothing: the
        // sphere's distance. This makes a step, which a clamped storage takes.
        let margin = 1.2 * self.heights.length();
        if sd > self.heights.max + margin || sd < self.heights.min - margin {
            return sd;
        }
        let (height, _) = self.look_up(x / d, y / d, z / d);
        sd - self.factor * height
    }

    /// Where a direction looks in the image, and the image's value there.
    fn look_up(&self, nx: f32, ny: f32, nz: f32) -> (f32, (f32, f32)) {
        // The angle around the vertical axis, as a fraction of a turn.
        let u = -nz.atan2(nx) * INV_TAU + 0.5;
        // An approximation of `asin(ny) / (π / 2)`.
        let v = -0.5 * ((ny * ny * ny + ny) * 0.5) + 0.5;
        let (px, py) = (
            u * self.image.width() as f32,
            v * self.image.height() as f32,
        );
        (self.image.sample_repeat_bilinear(px, py), (px, py))
    }

    /// What the distance gives over a whole box of positions: every `sdf` of
    /// the box lies in it.
    pub fn range(&self, x: Interval, y: Interval, z: Interval) -> Interval {
        // A box without an end can look anywhere: nothing narrower holds.
        if [x.min, x.max, y.min, y.max, z.min, z.max]
            .iter()
            .any(|value| !value.is_finite())
        {
            return Interval::infinity();
        }
        let d = iv::get_length3(x, y, z) + 0.0001;
        let sd = d - self.radius;
        // Where the heightmap changes nothing, the distance is the sphere's.
        let margin = 1.2 * self.heights.length();
        let (low, high) = (self.heights.min - margin, self.heights.max + margin);
        if sd.max < low || sd.min > high {
            return sd;
        }
        // The heightmap's range over every place the box can look at.
        let (nx, ny, nz) = (x / d, y / d, z / d);
        let v = (-0.5 * ((iv::cubed(ny) + ny) * 0.5) + 0.5) * self.image.height() as f32;
        let mut second = OptionalInterval::default();
        let angle = iv::atan2(nz, nx, Some(&mut second));
        let mut height = self
            .ranges
            .range_repeat((-angle * INV_TAU + 0.5) * self.image.width() as f32, v);
        // The angle can wrap around: the other side of the image counts too.
        if second.valid {
            height.add_interval(self.ranges.range_repeat(
                (-second.value * INV_TAU + 0.5) * self.image.width() as f32,
                v,
            ));
        }
        // Only the part of the box within reach of the surface is lifted.
        let lifted = Interval::new(sd.min.max(low), sd.max.min(high)) - self.factor * height;
        if sd.min < low || sd.max > high {
            // The rest keeps the sphere's distance.
            Interval::new(sd.min.min(lifted.min), sd.max.max(lifted.max))
        } else {
            lifted
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small random generator, so a failure repeats.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32) / (1u64 << 31) as f32
        }
    }

    fn image(width: u32, height: u32, random: &mut Random) -> Image2D {
        Image2D::from_data(
            width,
            height,
            (0..width * height).map(|_| random.next()).collect(),
        )
    }

    #[test]
    fn the_grid_holds_every_pixel_of_every_area() {
        let mut random = Random(0x1234_5678_9abc_def0);
        // Sizes that are powers of two and sizes that are not, and thin ones.
        for (width, height) in [
            (64u32, 32u32),
            (100u32, 70u32),
            (13u32, 200u32),
            (256u32, 256u32),
            (1u32, 1u32),
        ] {
            let image = image(width, height, &mut random);
            let mut grid = ImageRangeGrid::default();
            grid.generate(&image);
            // The whole image: the least and the greatest pixel.
            let (least, greatest) = image.value_range();
            assert_eq!(grid.range(), Interval::new(least, greatest));
            for _ in 0..2000 {
                // An area of the image, in pixel coordinates: narrow or wide,
                // inside the image or across its edge.
                let (x0, y0) = (
                    random.next() * width as f32 * 2.0 - width as f32 * 0.5,
                    random.next() * height as f32 * 2.0 - height as f32 * 0.5,
                );
                let (x1, y1) = (
                    x0 + random.next() * width as f32 * 1.5,
                    y0 + random.next() * height as f32 * 1.5,
                );
                let range = grid.range_repeat(Interval::new(x0, x1), Interval::new(y0, y1));
                assert!(range.min <= range.max, "{width}x{height}: {range:?}");
                // Every pixel the area covers is within the range.
                for _ in 0..60 {
                    let (px, py) = (
                        x0 + random.next() * (x1 - x0),
                        y0 + random.next() * (y1 - y0),
                    );
                    let value = image.sample_repeat_nearest(px.floor(), py.floor());
                    assert!(
                        range.contains_value(value),
                        "{width}x{height} over ({x0}..{x1}, {y0}..{y1}): pixel at ({px}, {py}) is {value}, outside {range:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_box_far_from_the_surface_is_the_sphere() {
        let mut random = Random(77);
        let heightmap =
            SphereHeightmap::new(Arc::new(image(48, 24, &mut random)), 100.0, 20.0).unwrap();
        assert_eq!(heightmap.heights(), heightmap.ranges.range() * 20.0);
        for _ in 0..2000 {
            // A point anywhere around the sphere.
            let (x, y, z) = (
                random.next() * 500.0 - 250.0,
                random.next() * 500.0 - 250.0,
                random.next() * 500.0 - 250.0,
            );
            let distance = (x * x + y * y + z * z).sqrt() + 0.0001 - 100.0;
            let value = heightmap.sdf(x, y, z);
            let outside = distance > heightmap.heights().max + 1.2 * heightmap.heights().length()
                || distance < heightmap.heights().min - 1.2 * heightmap.heights().length();
            if outside {
                assert_eq!(value, distance, "at ({x}, {y}, {z})");
            } else {
                // Within reach: the sphere's distance less the heightmap's lift.
                assert!(
                    heightmap
                        .heights()
                        .padded(1.0e-3)
                        .contains_value(distance - value),
                    "at ({x}, {y}, {z}): lifted by {}",
                    distance - value
                );
            }
        }
    }

    #[test]
    fn a_constant_image_leaves_the_sphere_where_upstreams_shortcut_reaches() {
        // Every pixel the same: the surface can move by one amount only, so
        // the margin around it is zero, and everywhere but exactly there
        // upstream's shortcut gives the sphere's own distance.
        let lifted =
            SphereHeightmap::new(Arc::new(Image2D::new_filled(16, 8, 0.25)), 50.0, 8.0).unwrap();
        assert_eq!(lifted.heights(), Interval::single(2.0));
        for index in 0..2000 {
            let (x, y, z) = (
                index as f32 * 0.73 - 700.0,
                index as f32 * 1.91 - 1800.0,
                index as f32 * 0.37 - 300.0,
            );
            let distance = (x * x + y * y + z * z).sqrt() + 0.0001 - 50.0;
            assert_ne!(distance, 2.0);
            assert_eq!(lifted.sdf(x, y, z), distance, "at ({x}, {y}, {z})");
        }
        // A zero factor is the sphere itself.
        let plain =
            SphereHeightmap::new(Arc::new(Image2D::new_filled(16, 8, 0.25)), 50.0, 0.0).unwrap();
        assert_eq!(
            plain.sdf(3.0, 4.0, 5.0),
            (9.0f32 + 16.0 + 25.0).sqrt() + 0.0001 - 50.0
        );
    }

    #[test]
    fn the_range_holds_what_the_node_gives_over_a_box() {
        let mut random = Random(0xbeef_cafe);
        // Images whose values span zero and images whose values do not: far
        // from the surface the node gives the sphere's distance, which the
        // lifted surface's range alone would not hold.
        for (least, span) in [(0.0f32, 1.0f32), (0.3, 0.6), (0.6, 0.3), (-1.0, 2.0)] {
            let pixels = image(40, 24, &mut random);
            let shifted = Image2D::from_data(
                40,
                24,
                (0..40 * 24)
                    .map(|index| least + span * pixels.get_pixel(index % 40, index / 40))
                    .collect(),
            );
            let heightmap = SphereHeightmap::new(Arc::new(shifted), 100.0, 30.0).unwrap();
            assert!(heightmap.heights().min >= least * 30.0 - 1.0e-4);
            assert!(
                heightmap.heights().min <= least * 30.0 + 30.0 * span * 0.05,
                "{:?}",
                heightmap.heights()
            );
            for _ in 0..1500 {
                // A box around the sphere: a point, a voxel, or a block.
                let size = 0.001 + random.next() * 20.0;
                let (x, y, z) = (
                    random.next() * 360.0 - 180.0,
                    random.next() * 360.0 - 180.0,
                    random.next() * 360.0 - 180.0,
                );
                let (bx, by, bz) = (
                    Interval::new(x - size, x + size),
                    Interval::new(y - size, y + size),
                    Interval::new(z - size, z + size),
                );
                let range = heightmap.range(bx, by, bz);
                assert!(range.is_valid(), "{range:?}");
                for (px, py, pz) in [
                    (x, y, z),
                    (x - size, y - size, z - size),
                    (x + size, y + size, z + size),
                    (x - size, y + size, z + size),
                ] {
                    let value = heightmap.sdf(px, py, pz);
                    assert!(
                        range.contains_value(value),
                        "least {least}, span {span}: {value} at ({px}, {py}, {pz}) in {range:?}, over ({bx:?}, {by:?}, {bz:?})"
                    );
                }
            }
        }
    }

    #[test]
    fn a_small_box_near_the_surface_has_a_narrow_range() {
        // What lets a block be filled without sampling: the range of a small
        // box is a fraction of what the surface can reach. Over a ramp the
        // chunk a point looks at spans a quarter of the image.
        let ramp = Image2D::from_data(
            64,
            32,
            (0..64 * 32)
                .map(|index| (index % 64) as f32 / 63.0)
                .collect(),
        );
        let heightmap = SphereHeightmap::new(Arc::new(ramp), 100.0, 10.0).unwrap();
        assert_eq!(heightmap.heights(), Interval::new(0.0, 10.0));
        let point = heightmap.range(
            Interval::single(100.0),
            Interval::single(0.0),
            Interval::single(0.0),
        );
        assert!(point.length() < 2.5, "{point:?}");
        assert!(point.contains_value(heightmap.sdf(100.0, 0.0, 0.0)));
        let block = heightmap.range(
            Interval::new(99.0, 101.0),
            Interval::new(-1.0, 1.0),
            Interval::new(-1.0, 1.0),
        );
        assert!(block.length() < 12.5, "{block:?}");
        assert!(block.length() > 1.0, "{block:?}");
        for index in 0..500 {
            let (x, y, z) = (
                (index % 10) as f32 * 0.2 - 1.0,
                (index / 10 % 10) as f32 * 0.2 - 1.0,
                (index / 100) as f32 * 0.4 - 1.0,
            );
            assert!(
                block.contains_value(heightmap.sdf(100.0 + x, y, z)),
                "{} at ({x}, {y}, {z}) outside {block:?}",
                heightmap.sdf(100.0 + x, y, z)
            );
        }
        // Deep inside, the distance is the sphere's, to within what the box spans.
        let inside = heightmap.range(
            Interval::new(-2.0, 2.0),
            Interval::new(-2.0, 2.0),
            Interval::new(-2.0, 2.0),
        );
        assert_eq!(inside.min, -100.0 + 0.0001);
        assert!(
            (inside.max - (-100.0 + 12.0f32.sqrt() + 0.0001)).abs() < 1.0e-4,
            "{inside:?}"
        );
        // A box without an end covers everything.
        let endless = heightmap.range(
            Interval::new(f32::NEG_INFINITY, f32::INFINITY),
            Interval::single(0.0),
            Interval::single(0.0),
        );
        assert_eq!(endless, Interval::infinity());
    }

    #[test]
    fn an_image_without_pixels_is_refused() {
        assert_eq!(
            SphereHeightmap::new(Arc::new(Image2D::new_filled(0, 0, 1.0)), 10.0, 1.0,).err(),
            Some("Image is empty".to_owned())
        );
        let mut grid = ImageRangeGrid::default();
        grid.generate(&Image2D::new_filled(0, 4, 1.0));
        assert!(grid.range() == Interval::single(0.0));
        assert_eq!(
            grid.range_repeat(Interval::single(0.0), Interval::single(0.0)),
            Interval::single(0.0)
        );
    }
}
