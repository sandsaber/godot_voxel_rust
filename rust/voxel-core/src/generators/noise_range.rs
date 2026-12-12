//! What a noise gives over a whole box of positions, so that a block whose
//! range lies on one side of the iso-surface is filled without a sample per
//! voxel.
//!
//! The shape of the analysis is upstream's `fast_noise_lite_range.cpp`: a
//! fractal is composed of its octaves, each bounded around the middle of the
//! box by the steepest slope of its kind, a warp widens the box first, and
//! cellular noise has a table. The numbers are not upstream's: they were taken
//! from the library this port samples with, and several of upstream's are
//! below what the library does. Its steepest slopes are lower than the real
//! ones (3D OpenSimplex2S climbs to 7.5 where it takes 2.5, before the square
//! root of 2 it multiplies by), it has no slope at all for the smooth kinds
//! in 2D and gives them the whole range there, and several of its cellular
//! bounds are exceeded (Euclidean distance reaches 0.136 where it takes 0.08).
//! A range too narrow fills a block uniformly that is not.
//!
//! 3D OpenSimplex2 gets no slope at all: the library adds one neighbour term
//! there, along the axis with the largest offset, and where two offsets are
//! equal the term changes axis and its value jumps (by up to about 0.015;
//! measured: 0.004 to 0.01 at one such seam). No number bounds the slope over
//! a seam, so this kind only gets the whole range.

use crate::generators::simple::NoiseConfig;
use crate::math::interval::{self as iv, Interval, Interval2, Interval3};
use fastnoise_lite::{
    CellularDistanceFunction, CellularReturnType, FastNoiseLite, FractalType, NoiseType,
};

/// The whole range of one sample of the smooth kinds of noise.
const FULL: Interval = Interval {
    min: -1.0,
    max: 1.0,
};

/// How much a kind of noise changes per unit of distance at frequency 1, at
/// the very most. Every sample of the box lies within this times the
/// distance from the middle of the box, so it is taken with room to spare.
///
/// Measured on the library: the gradient was climbed from several starts in
/// every seed's configuration, 60000 seeds each (300000 for 3D OpenSimplex2S),
/// close to the origin where the differences are exact. It settled at 7.38
/// (OpenSimplex2), 4.62 (OpenSimplex2S), 2.95 (Perlin), 1.59 (ValueCubic) and
/// 2.99 (Value) in 2D, and at 7.51 (OpenSimplex2S), 3.21 (Perlin), 1.20
/// (ValueCubic) and 3.00 (Value) in 3D. A third is left on top of each, since
/// a rarer configuration may still climb higher (3000 seeds had found no more
/// than 6.5 of the 7.5 above), and value noise, which is bounded by 3 exactly
/// (its two neighbours in the lattice lie at most 2 apart and its fade rises
/// at most 1.5), only a little.
///
/// Sampling the noise at random points finds far less than its steepest
/// slope: a third of it, for value noise. The configurations were searched
/// instead. A quotient of differences taken far from the origin is no way
/// either: there a step of `1e-5` rounds to nothing and a jump of rounding
/// reads as a slope of 40.
///
/// Returns `None` where no slope holds: 3D OpenSimplex2, which has seams.
const fn steepest(kind: NoiseType, three_d: bool) -> Option<f32> {
    match (kind, three_d) {
        (NoiseType::OpenSimplex2, false) => Some(9.5),
        (NoiseType::OpenSimplex2, true) => None,
        (NoiseType::OpenSimplex2S, false) => Some(6.0),
        (NoiseType::OpenSimplex2S, true) => Some(10.5),
        (NoiseType::Perlin, false) => Some(3.8),
        (NoiseType::Perlin, true) => Some(4.2),
        (NoiseType::ValueCubic, false) => Some(2.1),
        (NoiseType::ValueCubic, true) => Some(1.6),
        (NoiseType::Value, _) => Some(3.2),
        (NoiseType::Cellular, _) => None,
    }
}

/// How far the library moves the point of a cell along an axis at most, for a
/// jitter of 1: its tables hold numbers within `-1..1`, scaled by these.
const CELL_REACH_2D: f32 = 0.43701595;
const CELL_REACH_3D: f32 = 0.39614353;

/// The most each return of cellular noise reaches, for a jitter within `0..1`
/// and no fractal. Its least is `-1` exactly: the library takes 1 off a
/// distance, and a distance is never below 0. `Distance2Div` is never above 0
/// for the same reason: it is the nearest distance over the second nearest,
/// less 1. The cell value is not in the table: whether a box has one value is
/// found out by looking at the box.
///
/// Measured on the library twice, over 8 seeds and 4 jitters with 4 million
/// samples each, then 64 seeds and 11 jitters with 1 million, and widened by
/// 15% of the way back to `-1` (at least 0.05), rounded up. A combination
/// that ended up at or above 1 is the whole range.
const CELLULAR_MAX_2D: [f32; 28] = [
    // Euclidean distance
    1.0, 0.307, 0.626, 0.309, 0.353, -0.255, 0.0, // Euclidean distance squared
    1.0, 0.485, 1.0, 0.489, 1.0, -0.036, 0.0, // Manhattan distance
    1.0, 0.848, 0.861, 0.848, 0.823, 0.484, 0.0, // Hybrid distance
    1.0, 2.332, 3.087, 2.337, 2.444, 3.84, 0.0,
];

/// The same in 3D, where cells meet differently: the plain distances reach
/// less far than in 2D, and hybrid further (its two distances add up to more
/// with a third axis).
const CELLULAR_MAX_3D: [f32; 28] = [
    // Euclidean distance
    1.0, 0.315, 0.518, 0.319, 0.265, -0.244, 0.0, // Euclidean distance squared
    1.0, 0.502, 1.0, 0.514, 0.787, -0.006, 0.0, // Manhattan distance
    1.0, 1.0, 1.0, 1.0, 0.913, 1.0, 0.0, // Hybrid distance
    1.0, 2.689, 2.841, 2.732, 2.428, 5.055, 0.0,
];

/// A way of measuring the distance to a cell, as the tables count them.
const fn distance_index(distance: CellularDistanceFunction) -> usize {
    match distance {
        CellularDistanceFunction::Euclidean => 0,
        CellularDistanceFunction::EuclideanSq => 7,
        CellularDistanceFunction::Manhattan => 14,
        CellularDistanceFunction::Hybrid => 21,
    }
}

/// A thing a cell returns, as the tables count them.
const fn return_index(return_type: CellularReturnType) -> usize {
    match return_type {
        CellularReturnType::CellValue => 0,
        CellularReturnType::Distance => 1,
        CellularReturnType::Distance2 => 2,
        CellularReturnType::Distance2Add => 3,
        CellularReturnType::Distance2Sub => 4,
        CellularReturnType::Distance2Mul => 5,
        CellularReturnType::Distance2Div => 6,
    }
}

/// A box of positions: `(x, y)` in 2D, `(x, y, z)` in 3D.
struct PositionBox {
    x: Interval,
    y: Interval,
    z: Option<Interval>,
}

impl From<Interval2> for PositionBox {
    fn from(boxed: Interval2) -> Self {
        Self {
            x: boxed.x,
            y: boxed.y,
            z: None,
        }
    }
}

impl From<Interval3> for PositionBox {
    fn from(boxed: Interval3) -> Self {
        Self {
            x: boxed.x,
            y: boxed.y,
            z: Some(boxed.z),
        }
    }
}

impl PositionBox {
    /// The range of cellular noise without a fractal over the box.
    fn cellular(&self, noise: &FastNoiseLite) -> Interval {
        let jitter = noise.cellular_jitter_modifier;
        // A jitter outside the unit range is in no table: what the library
        // does bounds it instead.
        if !(0.0..=1.0).contains(&jitter) {
            return Self::spread(
                jitter,
                noise.cellular_distance_function,
                noise.cellular_return_type,
                self.z.is_some(),
            );
        }
        if noise.cellular_return_type == CellularReturnType::CellValue {
            return self.cell_value(noise);
        }
        let table = match self.z {
            Some(_) => &CELLULAR_MAX_3D,
            None => &CELLULAR_MAX_2D,
        };
        let index = distance_index(noise.cellular_distance_function)
            + return_index(noise.cellular_return_type);
        Interval::new(-1.0, table[index])
    }

    /// The range of cellular noise from what the library does, for a jitter
    /// the tables were not measured on. A position lies at most half a unit
    /// from the point its cell rounds to, that point is moved by up to the
    /// jitter along each axis, and the second nearest cell lies a step away
    /// along an axis. So this is how far the nearest and the second nearest
    /// cell can be, and every return follows.
    fn spread(
        jitter: f32,
        distance: CellularDistanceFunction,
        return_type: CellularReturnType,
        three_d: bool,
    ) -> Interval {
        // A jitter that is not a number is no bound at all.
        if !jitter.is_finite() {
            return FULL;
        }
        let reach = jitter.abs()
            * if three_d {
                CELL_REACH_3D
            } else {
                CELL_REACH_2D
            };
        let axes: f32 = if three_d { 3.0 } else { 2.0 };
        let near = 0.5 + reach;
        let side = 1.5 + reach;
        let (nearest, second) = match distance {
            CellularDistanceFunction::Euclidean => (
                near * axes.sqrt(),
                (side * side + near * near * (axes - 1.0)).sqrt(),
            ),
            CellularDistanceFunction::EuclideanSq => {
                (axes * near * near, side * side + near * near * (axes - 1.0))
            }
            CellularDistanceFunction::Manhattan => (axes * near, side + near * (axes - 1.0)),
            CellularDistanceFunction::Hybrid => {
                let along = side + near * (axes - 1.0);
                let squared = side * side + near * near * (axes - 1.0);
                (axes * near * (1.0 + near), along + squared)
            }
        };
        if return_type == CellularReturnType::CellValue {
            return FULL;
        }
        if return_type == CellularReturnType::Distance2Div {
            return Interval::new(-1.0, 0.0);
        }
        let max = match return_type {
            CellularReturnType::Distance => nearest - 1.0,
            CellularReturnType::Distance2 => second - 1.0,
            CellularReturnType::Distance2Add => (nearest + second) * 0.5 - 1.0,
            CellularReturnType::Distance2Sub => second - 1.0,
            CellularReturnType::Distance2Mul => nearest * second * 0.5 - 1.0,
            _ => unreachable!("handled above"),
        };
        Interval::new(-1.0, max.max(-1.0))
    }

    /// The value of the nearest cell over the box. Its region is a convex
    /// body when the distance is Euclidean, so a box whose corners all lie in
    /// it lies in it altogether: one value. Another distance guarantees
    /// nothing. (Upstream looks at 5 corners in 3D; all 8 are looked at here.)
    fn cell_value(&self, noise: &FastNoiseLite) -> Interval {
        let convex = matches!(
            noise.cellular_distance_function,
            CellularDistanceFunction::Euclidean | CellularDistanceFunction::EuclideanSq
        );
        if !convex {
            return FULL;
        }
        let sample = |x: f32, y: f32, z: f32| match self.z {
            Some(_) => noise.get_noise_3d(x, y, z),
            None => noise.get_noise_2d(x, y),
        };
        let ends = |interval: Interval| [interval.min, interval.max];
        let z_ends = self.z.map_or([0.0; 2], ends);
        let first = sample(self.x.min, self.y.min, z_ends[0]);
        for x in ends(self.x) {
            for y in ends(self.y) {
                for z in z_ends {
                    if sample(x, y, z).to_bits() != first.to_bits() {
                        return FULL;
                    }
                }
            }
        }
        Interval::single(first)
    }

    /// The range of a smooth noise over the box: its value in the middle, and
    /// what its steepest slope can change over the distance from the middle
    /// to a corner. `slope` already counts the frequency.
    fn by_slope(&self, noise: &FastNoiseLite, slope: f32) -> Interval {
        let (mid_x, mid_y) = (
            (self.x.min + self.x.max) * 0.5,
            (self.y.min + self.y.max) * 0.5,
        );
        let mid_z = self.z.map_or(0.0, |z| (z.min + z.max) * 0.5);
        // The square of the box's diagonal: a corner lies half of it from the
        // middle.
        let diagonal = self.x.length().powi(2)
            + self.y.length().powi(2)
            + self.z.map_or(0.0, |z| z.length().powi(2));
        let middle = match self.z {
            Some(_) => noise.get_noise_3d(mid_x, mid_y, mid_z),
            None => noise.get_noise_2d(mid_x, mid_y),
        };
        // A box too far out for its middle to be a number: the whole range.
        if ![mid_x, mid_y, mid_z, middle]
            .iter()
            .all(|value| value.is_finite())
        {
            return FULL;
        }
        let reach = slope * (0.5 * diagonal.sqrt());
        let min = (middle - reach).max(FULL.min);
        let max = (middle + reach).min(FULL.max);
        if min > max {
            return Interval::single(middle.clamp(FULL.min, FULL.max));
        }
        Interval::new(min, max)
    }

    /// Whether an end of the box is not a number.
    fn has_no_end(&self) -> bool {
        [self.x.min, self.x.max, self.y.min, self.y.max]
            .iter()
            .any(|value| !value.is_finite())
            || self
                .z
                .is_some_and(|z| !z.min.is_finite() || !z.max.is_finite())
    }
}

/// By how much the octaves of a fractal are scaled for their sum to stay
/// within the range of one: the library's `calculate_fractal_bounding`.
fn fractal_bounding(gain: f32, octaves: i32) -> f32 {
    let gain = gain.abs();
    let mut amp = gain;
    let mut amp_fractal = 1.0;
    for _ in 1..octaves.max(1) {
        amp_fractal += amp;
        amp *= gain;
    }
    1.0 / amp_fractal
}

impl NoiseConfig {
    /// Upstream's `get_fnl_range_2d`: what the noise gives over a box of 2D
    /// positions `(x, y)`, its warp, its fractal and its transforms included.
    pub fn range_2d(&self, x: Interval, y: Interval) -> Interval {
        let (x, y) = (x - self.offset[0], y - self.offset[1]);
        // A warp moves the positions before the noise samples them, so the
        // range is the one over the box grown by the warp's amplitude on
        // every side.
        let area = match &self.warp {
            Some(warp) => warp.range_2d(x, y).into(),
            None => PositionBox { x, y, z: None },
        };
        self.range_of(&area)
    }

    /// Upstream's `get_fnl_range_3d`, over a box of 3D positions.
    pub fn range_3d(&self, x: Interval, y: Interval, z: Interval) -> Interval {
        let (x, y, z) = (x - self.offset[0], y - self.offset[1], z - self.offset[2]);
        let area = match &self.warp {
            Some(warp) => warp.range_3d(x, y, z).into(),
            None => PositionBox { x, y, z: Some(z) },
        };
        self.range_of(&area)
    }

    /// The noise over a box the offset and the warp already took care of,
    /// then the terrace and the remap of a `FastNoise2` resource.
    fn range_of(&self, area: &PositionBox) -> Interval {
        let library = FastNoiseLite::default();
        let fractal_type = self.fractal_type.unwrap_or(library.fractal_type);
        let octaves = self.fractal_octaves.unwrap_or(library.octaves).max(1);
        let lacunarity = self.fractal_lacunarity.unwrap_or(library.lacunarity);
        let gain = self.fractal_gain.unwrap_or(library.gain);
        let weighted_strength = self
            .fractal_weighted_strength
            .unwrap_or(library.weighted_strength);
        let seed = self.seed.unwrap_or(library.seed);
        // One octave at a time: the same noise with no fractal.
        let mut single = self.build();
        single.set_fractal_type(Some(FractalType::None));

        // As the library composes a fractal, with intervals for the noise.
        let mut octave_box = PositionBox {
            x: area.x,
            y: area.y,
            z: area.z,
        };
        let mut amp = Interval::single(fractal_bounding(gain, octaves));
        let mut sum = Interval::single(0.0);
        let mut range = FULL;
        for octave in 0..octaves {
            single.seed = seed.wrapping_add(octave);
            let noise = if octave_box.has_no_end() {
                FULL
            } else {
                match single.noise_type {
                    NoiseType::Cellular => octave_box.cellular(&single),
                    kind => steepest(kind, octave_box.z.is_some()).map_or(FULL, |slope| {
                        octave_box.by_slope(&single, slope * single.frequency)
                    }),
                }
            };
            match fractal_type {
                FractalType::None => {
                    range = noise;
                    break;
                }
                FractalType::FBm => {
                    sum = sum + noise * amp;
                    // An octave weighs more where the one before is high, by
                    // the weighted strength.
                    let weight = if octave_box.z.is_some() {
                        (noise + 1.0) * 0.5
                    } else {
                        iv::min_interval(noise + 1.0, Interval::single(2.0)) * 0.5
                    };
                    amp = amp
                        * iv::lerp(
                            Interval::single(1.0),
                            weight,
                            Interval::single(weighted_strength),
                        );
                }
                FractalType::Ridged => {
                    let ridge = iv::abs(noise);
                    sum = sum + (ridge * -2.0 + 1.0) * amp;
                    amp = amp
                        * iv::lerp(
                            Interval::single(1.0),
                            Interval::single(1.0) - ridge,
                            Interval::single(weighted_strength),
                        );
                }
                // The library's ping-pong has no analysis here, as upstream.
                _ => {
                    range = FULL;
                    break;
                }
            }
            range = sum;
            octave_box.x = octave_box.x * lacunarity;
            octave_box.y = octave_box.y * lacunarity;
            if let Some(z) = octave_box.z.as_mut() {
                *z = *z * lacunarity;
            }
            amp = amp * gain;
        }
        if let Some(terrace) = self.terrace {
            range = terrace.range(range);
        }
        if let Some(remap) = self.remap {
            range = remap.range(range);
        }
        range
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generators::fast_noise2::{Remap, Terrace};
    use crate::generators::noise::WarpConfig;
    use fastnoise_lite::RotationType3D;

    const SMOOTH: [NoiseType; 5] = [
        NoiseType::OpenSimplex2,
        NoiseType::OpenSimplex2S,
        NoiseType::Perlin,
        NoiseType::ValueCubic,
        NoiseType::Value,
    ];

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

        fn unit(&mut self) -> f32 {
            self.next() * 2.0 - 1.0
        }
    }

    fn shaped(kind: NoiseType, fractal: FractalType, octaves: i32, weighted: f32) -> NoiseConfig {
        NoiseConfig {
            seed: Some(4321),
            frequency: Some(0.05),
            noise_type: Some(kind),
            fractal_type: Some(fractal),
            fractal_octaves: Some(octaves),
            fractal_lacunarity: Some(2.3),
            fractal_gain: Some(0.55),
            fractal_weighted_strength: Some(weighted),
            ..NoiseConfig::default()
        }
    }

    /// Samples a config over random boxes: every sample must lie in the range
    /// of its box.
    fn check_boxes(config: &NoiseConfig, three_d: bool, boxes: usize, random: &mut Random) {
        let sampler = config.sampler();
        for _ in 0..boxes {
            let size = 1.0 + random.next() * 60.0;
            let (ox, oy, oz) = (
                random.unit() * 3000.0,
                random.unit() * 3000.0,
                random.unit() * 3000.0,
            );
            let (x, y, z) = (
                Interval::new(ox - size, ox + size),
                Interval::new(oy - size * 0.5, oy + size * 0.5),
                Interval::new(oz - size * 0.25, oz + size * 0.25),
            );
            let range = if three_d {
                config.range_3d(x, y, z)
            } else {
                config.range_2d(x, y)
            };
            // A 4×4×4 lattice in the box, its corners included.
            for i in 0..4 {
                for j in 0..4 {
                    for k in 0..4 {
                        let (px, py, pz) = (
                            x.min + x.length() * i as f32 / 3.0,
                            y.min + y.length() * j as f32 / 3.0,
                            z.min + z.length() * k as f32 / 3.0,
                        );
                        let value = if three_d {
                            sampler.get_noise_3d(px, py, pz)
                        } else {
                            sampler.get_noise_2d(px, py)
                        };
                        assert!(
                            range.contains_value(value),
                            "{:?} {:?} {:?} over ({x:?}, {y:?}, {z:?}): {value} outside {range:?}",
                            config.noise_type,
                            config.fractal_type,
                            config.cellular_return_type
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn every_sample_of_a_box_lies_within_the_range() {
        let mut random = Random(0x1234_5678_9abc_def0);
        for kind in [
            NoiseType::OpenSimplex2,
            NoiseType::OpenSimplex2S,
            NoiseType::Cellular,
            NoiseType::Perlin,
            NoiseType::ValueCubic,
            NoiseType::Value,
        ] {
            for fractal in [
                FractalType::None,
                FractalType::FBm,
                FractalType::Ridged,
                FractalType::PingPong,
            ] {
                for (octaves, weighted, gain) in [
                    (1, 0.0, 0.55),
                    (3, 0.0, 0.55),
                    (4, 0.7, 0.55),
                    (6, 1.0, 1.3),
                    (5, 0.4, -0.5),
                ] {
                    let mut config = shaped(kind, fractal, octaves, weighted);
                    config.fractal_gain = Some(gain);
                    check_boxes(&config, false, 30, &mut random);
                    check_boxes(&config, true, 30, &mut random);
                }
            }
        }
    }

    #[test]
    fn every_cellular_combination_stays_within_its_table_entry() {
        let mut random = Random(0x0fed_cba9_8765_4321);
        for distance in [
            CellularDistanceFunction::Euclidean,
            CellularDistanceFunction::EuclideanSq,
            CellularDistanceFunction::Manhattan,
            CellularDistanceFunction::Hybrid,
        ] {
            for return_type in [
                CellularReturnType::CellValue,
                CellularReturnType::Distance,
                CellularReturnType::Distance2,
                CellularReturnType::Distance2Add,
                CellularReturnType::Distance2Sub,
                CellularReturnType::Distance2Mul,
                CellularReturnType::Distance2Div,
            ] {
                for jitter in [1.0, 0.75, 0.618, 0.3, 0.0] {
                    // Seeds the table was not measured on.
                    for seed in [17, 2024, 99991] {
                        let config = NoiseConfig {
                            seed: Some(seed),
                            frequency: Some(0.02),
                            noise_type: Some(NoiseType::Cellular),
                            fractal_type: Some(FractalType::None),
                            cellular_distance_function: Some(distance),
                            cellular_return_type: Some(return_type),
                            cellular_jitter: Some(jitter),
                            ..NoiseConfig::default()
                        };
                        check_boxes(&config, false, 4, &mut random);
                        check_boxes(&config, true, 4, &mut random);
                    }
                }
            }
        }
    }

    #[test]
    fn a_cell_whose_corners_share_a_value_is_one_value() {
        let config = NoiseConfig {
            seed: Some(3),
            frequency: Some(0.1),
            noise_type: Some(NoiseType::Cellular),
            fractal_type: Some(FractalType::None),
            cellular_return_type: Some(CellularReturnType::CellValue),
            ..NoiseConfig::default()
        };
        let sampler = config.sampler();
        // A small enough box lies in one cell, so it has one value: the one
        // sampled in it.
        for index in 0..400 {
            let (x, y) = (index as f32 * 0.37 - 70.0, index as f32 * 0.91 - 180.0);
            let range = config.range_2d(Interval::new(x, x + 0.001), Interval::new(y, y + 0.001));
            assert_eq!(
                range,
                Interval::single(sampler.get_noise_2d(x, y)),
                "at {x}, {y}"
            );
        }
        // Manhattan distance has cells that are not convex: no corner to go by.
        let manhattan = NoiseConfig {
            cellular_distance_function: Some(CellularDistanceFunction::Manhattan),
            ..config.clone()
        };
        assert_eq!(
            manhattan.range_2d(Interval::new(0.0, 0.01), Interval::single(0.0)),
            FULL
        );
    }

    #[test]
    fn a_jitter_beyond_its_range_is_bounded_by_what_the_library_does() {
        let mut random = Random(0x55aa_55aa_1234_9876);
        for distance in [
            CellularDistanceFunction::Euclidean,
            CellularDistanceFunction::EuclideanSq,
            CellularDistanceFunction::Manhattan,
            CellularDistanceFunction::Hybrid,
        ] {
            for return_type in [
                CellularReturnType::CellValue,
                CellularReturnType::Distance,
                CellularReturnType::Distance2,
                CellularReturnType::Distance2Add,
                CellularReturnType::Distance2Sub,
                CellularReturnType::Distance2Mul,
                CellularReturnType::Distance2Div,
            ] {
                for jitter in [1.5f32, 3.0, 12.0] {
                    let config = NoiseConfig {
                        seed: Some(91),
                        frequency: Some(0.05),
                        noise_type: Some(NoiseType::Cellular),
                        fractal_type: Some(FractalType::None),
                        cellular_distance_function: Some(distance),
                        cellular_return_type: Some(return_type),
                        cellular_jitter: Some(jitter),
                        ..NoiseConfig::default()
                    };
                    check_boxes(&config, false, 6, &mut random);
                    check_boxes(&config, true, 6, &mut random);
                }
            }
        }
        // What follows from the library: the nearest distance is never
        // negative, so no return is below -1; the nearest over the second
        // nearest is never above 1.
        let point = (Interval::single(4.0), Interval::single(-2.0));
        let base = NoiseConfig {
            noise_type: Some(NoiseType::Cellular),
            fractal_type: Some(FractalType::None),
            cellular_jitter: Some(2.0),
            ..NoiseConfig::default()
        };
        let divided = NoiseConfig {
            cellular_return_type: Some(CellularReturnType::Distance2Div),
            ..base.clone()
        };
        assert_eq!(divided.range_2d(point.0, point.1), Interval::new(-1.0, 0.0));
        let value = NoiseConfig {
            cellular_return_type: Some(CellularReturnType::CellValue),
            ..base.clone()
        };
        assert_eq!(value.range_2d(point.0, point.1), FULL);
        // A jitter that is not a number bounds nothing.
        let wild = NoiseConfig {
            cellular_jitter: Some(f32::NAN),
            ..base.clone()
        };
        assert_eq!(wild.range_2d(point.0, point.1), FULL);
        // A negative jitter moves the cells as much as its size.
        let negative = NoiseConfig {
            cellular_jitter: Some(-2.0),
            ..base.clone()
        };
        assert_eq!(
            negative.range_2d(point.0, point.1),
            base.range_2d(point.0, point.1)
        );
        // A jitter within its range takes the table, which is tighter.
        let table = NoiseConfig {
            noise_type: Some(NoiseType::Cellular),
            fractal_type: Some(FractalType::None),
            cellular_return_type: Some(CellularReturnType::Distance),
            cellular_distance_function: Some(CellularDistanceFunction::Euclidean),
            ..NoiseConfig::default()
        };
        let near = table.range_2d(point.0, point.1);
        assert_eq!(near, Interval::new(-1.0, 0.307));
        let far = NoiseConfig {
            cellular_jitter: Some(1.001),
            ..table.clone()
        };
        assert!(far.range_2d(point.0, point.1).max > near.max);
    }

    #[test]
    fn a_warp_and_the_transforms_are_part_of_the_range() {
        // A remap is affine, so it maps the range as it maps the values.
        let plain = NoiseConfig {
            frequency: Some(0.01),
            ..shaped(NoiseType::Perlin, FractalType::FBm, 3, 0.0)
        };
        let remapped = NoiseConfig {
            remap: Some(Remap {
                in_min: -1.0,
                in_max: 1.0,
                out_min: 0.0,
                out_max: 100.0,
            }),
            ..plain.clone()
        };
        let mut random = Random(77);
        for _ in 0..40 {
            let (x, y, z) = (
                random.unit() * 500.0,
                random.unit() * 500.0,
                random.unit() * 500.0,
            );
            let (ix, iy, iz) = (
                Interval::new(x - 3.0, x + 3.0),
                Interval::new(y - 3.0, y + 3.0),
                Interval::new(z - 3.0, z + 3.0),
            );
            let plain_range = plain.range_3d(ix, iy, iz);
            let expected = Interval::new(
                (plain_range.min + 1.0) * 50.0,
                (plain_range.max + 1.0) * 50.0,
            );
            let got = remapped.range_3d(ix, iy, iz);
            assert!(
                (got.min - expected.min).abs() < 1e-3 && (got.max - expected.max).abs() < 1e-3,
                "{got:?} vs {expected:?}"
            );
        }
        check_boxes(&remapped, true, 30, &mut Random(78));
        // A warp moves positions by up to its amplitude: the range is the one
        // of the box grown by it on every side.
        let warped = NoiseConfig {
            warp: Some(Box::new(WarpConfig {
                amplitude: Some(5.0),
                ..WarpConfig::default()
            })),
            ..plain.clone()
        };
        assert_eq!(
            warped.range_3d(
                Interval::new(10.0, 12.0),
                Interval::new(30.0, 33.0),
                Interval::new(-8.0, -7.0)
            ),
            plain.range_3d(
                Interval::new(5.0, 17.0),
                Interval::new(25.0, 38.0),
                Interval::new(-13.0, -2.0)
            )
        );
        check_boxes(&warped, true, 40, &mut Random(4242));
        check_boxes(&warped, false, 40, &mut Random(4243));
        // A terrace only rises with its input, so its range lies between what
        // it gives the two ends of the box's.
        let terraced = NoiseConfig {
            terrace: Some(Terrace {
                multiplier: 6.0,
                smoothness: 0.3,
            }),
            ..shaped(NoiseType::Value, FractalType::None, 1, 0.0)
        };
        check_boxes(&terraced, false, 40, &mut Random(91));
        check_boxes(&terraced, true, 40, &mut Random(92));
        // An offset moves the box the range is taken over.
        let shifted = NoiseConfig {
            offset: [30.0, -40.0, 50.0],
            ..shaped(NoiseType::OpenSimplex2, FractalType::FBm, 3, 0.5)
        };
        assert_eq!(
            shifted.range_3d(
                Interval::new(0.0, 4.0),
                Interval::new(0.0, 4.0),
                Interval::new(0.0, 4.0)
            ),
            shaped(NoiseType::OpenSimplex2, FractalType::FBm, 3, 0.5).range_3d(
                Interval::new(-30.0, -26.0),
                Interval::new(40.0, 44.0),
                Interval::new(-50.0, -46.0)
            )
        );
        check_boxes(&shifted, true, 30, &mut Random(93));
    }

    #[test]
    fn the_range_of_a_point_is_that_sample_and_of_an_endless_box_is_whole() {
        for kind in SMOOTH {
            let config = shaped(kind, FractalType::FBm, 4, 0.5);
            let sampler = config.sampler();
            for index in 0..50 {
                let x = index as f32 * 13.7 - 300.0;
                // A point: its value, and nothing else.
                let point = config.range_2d(Interval::single(x), Interval::single(4.0));
                let sample = sampler.get_noise_2d(x, 4.0);
                assert!(point.is_single_value(), "{kind:?}: {point:?}");
                assert!(
                    (point.min - sample).abs() < 1.0e-5,
                    "{kind:?}: {point:?} vs {sample}"
                );
            }
            // A box without an end.
            let endless = Interval::new(f32::NEG_INFINITY, f32::INFINITY);
            assert_eq!(config.range_2d(endless, Interval::single(0.0)), FULL);
            assert_eq!(config.range_2d(Interval::single(0.0), endless), FULL);
            assert_eq!(
                config.range_3d(Interval::single(0.0), endless, Interval::single(0.0)),
                FULL
            );
        }
        // 3D OpenSimplex2 has seams: even a point gets the whole range there.
        let seamed = shaped(NoiseType::OpenSimplex2, FractalType::None, 1, 0.0);
        assert_eq!(
            seamed.range_3d(
                Interval::single(1.0),
                Interval::single(2.0),
                Interval::single(3.0)
            ),
            FULL
        );
        // A huge box is the whole range, not a narrower one by overflow.
        let config = shaped(NoiseType::OpenSimplex2, FractalType::FBm, 4, 0.5);
        let huge = Interval::new(-1.0e38, 1.0e38);
        assert_eq!(config.range_2d(huge, Interval::single(0.0)), FULL);
        // A parameter that is not a number is the whole range.
        let mut nan = shaped(NoiseType::Perlin, FractalType::FBm, 4, 0.5);
        nan.frequency = Some(f32::NAN);
        assert_eq!(
            nan.range_2d(Interval::new(0.0, 1.0), Interval::single(0.0)),
            FULL
        );
        // The 3D rotations are isometries, the same slopes hold under them.
        let mut random = Random(31337);
        for rotation in [
            RotationType3D::None,
            RotationType3D::ImproveXYPlanes,
            RotationType3D::ImproveXZPlanes,
        ] {
            for kind in [
                NoiseType::OpenSimplex2S,
                NoiseType::Perlin,
                NoiseType::ValueCubic,
                NoiseType::Value,
            ] {
                let turned = NoiseConfig {
                    rotation_type_3d: Some(rotation),
                    ..shaped(kind, FractalType::None, 1, 0.0)
                };
                check_boxes(&turned, true, 25, &mut random);
            }
        }
    }

    /// The steepest slopes hold at every point: around a tiny box the noise
    /// changes no more than the slope says, however steep the spot.
    #[test]
    fn a_tiny_box_changes_no_more_than_the_steepest_slope() {
        let step = 0.002;
        let mut random = Random(0xbeef_cafe_f00d_dead);
        for kind in SMOOTH {
            for three_d in [false, true] {
                if three_d && kind == NoiseType::OpenSimplex2 {
                    continue;
                }
                let config = NoiseConfig {
                    frequency: Some(1.0),
                    ..shaped(kind, FractalType::None, 1, 0.0)
                };
                let sampler = config.sampler();
                let corners: Vec<Vec<f32>> = if three_d {
                    (0..8)
                        .map(|bits| {
                            vec![
                                if bits & 1 == 0 { -step } else { step },
                                if bits & 2 == 0 { -step } else { step },
                                if bits & 4 == 0 { -step } else { step },
                            ]
                        })
                        .collect()
                } else {
                    (0..4)
                        .map(|bits| {
                            vec![
                                if bits & 1 == 0 { -step } else { step },
                                if bits & 2 == 0 { -step } else { step },
                            ]
                        })
                        .collect()
                };
                for _ in 0..6000 {
                    let x = random.unit() * 40.0;
                    let y = random.unit() * 40.0;
                    let z = random.unit() * 40.0;
                    let range = if three_d {
                        config.range_3d(
                            Interval::new(x - step, x + step),
                            Interval::new(y - step, y + step),
                            Interval::new(z - step, z + step),
                        )
                    } else {
                        config.range_2d(
                            Interval::new(x - step, x + step),
                            Interval::new(y - step, y + step),
                        )
                    };
                    assert!(range.length() < 0.2, "{kind:?}: {range:?}");
                    for corner in &corners {
                        let value = if three_d {
                            sampler.get_noise_3d(x + corner[0], y + corner[1], z + corner[2])
                        } else {
                            sampler.get_noise_2d(x + corner[0], y + corner[1])
                        };
                        assert!(
                            range.contains_value(value),
                            "{kind:?} near ({x}, {y}, {z}): {value} outside {range:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_range_is_narrower_than_the_whole_range_near_a_block() {
        // What lets a block be filled without sampling: a small box has a
        // range narrower than the whole one, for each smooth kind.
        for kind in SMOOTH {
            let config = shaped(kind, FractalType::FBm, 4, 0.0);
            let range = config.range_2d(Interval::new(100.0, 101.5), Interval::new(-200.0, -198.5));
            assert!(range.length() < 1.9, "{kind:?}: {range:?}");
            // One octave changes no more than its steepest slope says over
            // the distance from the middle to a corner.
            let single = shaped(kind, FractalType::None, 1, 0.0);
            let range = single.range_2d(Interval::new(100.0, 101.5), Interval::new(-200.0, -198.5));
            let by_slope = steepest(kind, false).unwrap() * 0.05 * 1.5f32 * 2.0f32.sqrt();
            assert!(range.length() <= by_slope + 1.0e-5, "{kind:?}: {range:?}");
            let wide = config.range_2d(Interval::new(-2000.0, 2000.0), Interval::single(0.0));
            assert_eq!(wide, FULL, "{kind:?}");
        }
        // A block of terrain: 32 voxels at a low frequency give a range a
        // fifth of the whole one, so blocks far from the surface are one
        // value without a sample per voxel. (3D OpenSimplex2 has no slope.)
        let low = NoiseConfig {
            frequency: Some(0.001),
            ..shaped(NoiseType::Perlin, FractalType::FBm, 4, 0.0)
        };
        let range = low.range_2d(
            Interval::new(5000.0, 5032.0),
            Interval::new(-3000.0, -2968.0),
        );
        assert!(range.length() < 0.5, "{range:?}");
        let seamed = NoiseConfig {
            frequency: Some(0.001),
            ..shaped(NoiseType::OpenSimplex2, FractalType::FBm, 4, 0.0)
        };

        assert_eq!(
            seamed.range_3d(
                Interval::new(5000.0, 5032.0),
                Interval::new(-3000.0, -2968.0),
                Interval::new(0.0, 32.0)
            ),
            FULL
        );
    }
}
