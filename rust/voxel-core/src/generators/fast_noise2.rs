//! What the port's `FastNoise2` resource computes. Upstream's is the C++
//! FastNoise2 library, which the port replaces with the same FastNoiseLite
//! engine its other noise resources use. What it adds on top are the two
//! transforms the resource may apply to what it samples, a terrace and a
//! remap, and its own way of counting kinds of noise and cellular settings.

use crate::math::interval::Interval;
use fastnoise_lite::{CellularDistanceFunction, CellularReturnType, FractalType, NoiseType};

/// A linear map of `[in_min, in_max]` onto `[out_min, out_max]`, never
/// clamped: `out_min + (v - in_min) / (in_max - in_min) * (out_max - out_min)`.
/// A range without width is where the library divides by zero; here the value
/// passes through.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Remap {
    pub in_min: f32,
    pub in_max: f32,
    pub out_min: f32,
    pub out_max: f32,
}

impl Remap {
    pub fn apply(&self, value: f32) -> f32 {
        if self.in_min == self.in_max {
            return value;
        }
        (value - self.in_min) / (self.in_max - self.in_min) * (self.out_max - self.out_min)
            + self.out_min
    }

    /// The remap of every value of a range.
    pub fn range(&self, value: Interval) -> Interval {
        Interval::from_unordered(self.apply(value.min), self.apply(value.max))
    }
}

/// Stepped terraces: the value is snapped to a level `1 / multiplier` apart,
/// and a band around each step is smoothed, by `smoothness` in `[0, 1]`: 0 is
/// a hard stair, 1 the value itself. The construction is upstream's
/// `Terrace::GenT`, whose raw smoothness `s / (1 - s)` reaches the identity
/// only in the limit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Terrace {
    pub multiplier: f32,
    pub smoothness: f32,
}

impl Terrace {
    pub fn apply(&self, value: f32) -> f32 {
        let multiplier = self.multiplier;
        // A step count that is not a number or is zero: the value passes through.
        if !multiplier.is_finite() || multiplier == 0.0 {
            return value;
        }
        let smoothness = if self.smoothness.is_finite() {
            self.smoothness.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let scaled = value * multiplier;
        let rounded = scaled.round();
        if smoothness == 0.0 {
            return rounded / multiplier;
        }
        // The distance from the step the value rounds to, and how much of the
        // band around that step is left once it is widened by `1 / smoothness`.
        let diff = rounded - scaled;
        let band = (0.5 - diff.abs()) / smoothness;
        let band = if band > 0.5 { 0.5 } else { band };
        let adjusted = if diff < 0.0 { 0.5 - band } else { band - 0.5 };
        (rounded + adjusted) / multiplier
    }

    /// The terrace of every value of a range. The terrace only ever rises with
    /// its input, whatever the sign of its multiplier, so what it gives lies
    /// between what it gives the two ends.
    pub fn range(&self, value: Interval) -> Interval {
        Interval::from_unordered(self.apply(value.min), self.apply(value.max))
    }
}

/// The kind of noise a `FastNoise2.NoiseType` stands for in the engine.
/// `TYPE_SIMPLEX` is the smooth simplex, `TYPE_PERLIN`, `TYPE_VALUE` and
/// `TYPE_CELLULAR` keep their meaning, and `TYPE_OPEN_SIMPLEX_2`,
/// `TYPE_ENCODED_NODE_TREE` and `TYPE_CELLULAR_VALUE` are sampled as
/// OpenSimplex2, the library having no node tree to decode.
pub fn noise_type_from_fastnoise2(value: i32) -> Option<NoiseType> {
    (0..=6).contains(&value).then_some(match value {
        1 => NoiseType::OpenSimplex2S,
        2 => NoiseType::Perlin,
        3 => NoiseType::Value,
        4 => NoiseType::Cellular,
        _ => NoiseType::OpenSimplex2,
    })
}

/// The distance a `FastNoise2.CellularDistanceFunction` measures. The library
/// has no distance along the longest axis, so that one is the plain Euclidean
/// distance.
pub fn cellular_distance_from_fastnoise2(value: i32) -> Option<CellularDistanceFunction> {
    match value {
        1 => Some(CellularDistanceFunction::EuclideanSq),
        2 => Some(CellularDistanceFunction::Manhattan),
        3 => Some(CellularDistanceFunction::Hybrid),
        0 | 4 => Some(CellularDistanceFunction::Euclidean),
        _ => None,
    }
}

/// What a `FastNoise2.CellularReturnType` gives, as the library's closest:
/// the index of the nearest cell is the value of its cell, and the return
/// types of two cells are the same combination of their distances.
pub fn cellular_return_from_fastnoise2(value: i32) -> Option<CellularReturnType> {
    match value {
        0 => Some(CellularReturnType::CellValue),
        1 => Some(CellularReturnType::Distance2Add),
        2 => Some(CellularReturnType::Distance2Sub),
        3 => Some(CellularReturnType::Distance2Mul),
        4 => Some(CellularReturnType::Distance2Div),
        _ => None,
    }
}

/// A `FastNoise2.FractalType`, counted as the library counts it.
pub fn fractal_type_from_fastnoise2(value: i32) -> Option<FractalType> {
    match value {
        0 => Some(FractalType::None),
        1 => Some(FractalType::FBm),
        2 => Some(FractalType::Ridged),
        3 => Some(FractalType::PingPong),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_remap_moves_its_range_onto_another() {
        let remap = Remap {
            in_min: -1.0,
            in_max: 1.0,
            out_min: 0.0,
            out_max: 1.0,
        };
        assert_eq!(remap.apply(-1.0), 0.0);
        assert_eq!(remap.apply(0.0), 0.5);
        assert_eq!(remap.apply(1.0), 1.0);
        assert_eq!(remap.apply(0.25), 0.625);
        // Never clamped: a value outside the range maps outside as well.
        assert_eq!(remap.apply(3.0), 2.0);
        for step in -20..=20 {
            let value = step as f32 * 0.05;
            assert!((0.0..=1.0).contains(&remap.apply(value)));
        }
        assert_eq!(
            remap.range(Interval::new(-0.5, 0.5)),
            Interval::new(0.25, 0.75)
        );
        // A range mapped the other way round.
        let flipped = Remap {
            in_min: 0.0,
            in_max: 4.0,
            out_min: 10.0,
            out_max: 2.0,
        };
        assert_eq!(
            flipped.range(Interval::new(1.0, 3.0)),
            Interval::new(4.0, 8.0)
        );
        // A range without width lets the value through, never a division by zero.
        let flat = Remap {
            in_min: 2.0,
            in_max: 2.0,
            out_min: 0.0,
            out_max: 1.0,
        };
        assert_eq!(flat.apply(0.7), 0.7);
        assert_eq!(
            flat.range(Interval::new(-1.0, 1.0)),
            Interval::new(-1.0, 1.0)
        );
    }

    #[test]
    fn a_terrace_steps_its_input_as_its_smoothness_says() {
        let multiplier = 4.0;
        // A smoothness of 1 is the input itself.
        let smooth = Terrace {
            multiplier,
            smoothness: 1.0,
        };
        for step in 0..=40 {
            let value = -1.0 + step as f32 * 0.05;
            assert!((smooth.apply(value) - value).abs() < 1e-6);
        }
        // A smoothness of 0 is a hard stair a step apart.
        let hard = Terrace {
            multiplier,
            smoothness: 0.0,
        };
        for step in 0..=40 {
            let value = -1.0 + step as f32 * 0.05;
            let stepped = hard.apply(value);
            assert_eq!(stepped, (value * multiplier).round() / multiplier);
        }
        assert_eq!(hard.range(Interval::new(0.1, 0.6)), Interval::new(0.0, 0.5));
        assert_eq!(
            smooth.range(Interval::new(0.1, 0.6)),
            Interval::new(0.1, 0.6)
        );
    }

    #[test]
    fn a_terrace_only_rises_with_its_input_and_stays_within_half_a_step() {
        for multiplier in [0.5, 1.0, 2.0, 4.0, 10.0, 25.0, -4.0] {
            for smoothness_step in 0..=20 {
                let smoothness = smoothness_step as f32 / 20.0;
                let terrace = Terrace {
                    multiplier,
                    smoothness,
                };
                let mut previous = terrace.apply(-2.0);
                for step in 0..=4000 {
                    let value = -2.0 + step as f32 * 0.001;
                    let out = terrace.apply(value);
                    // Rising with its input, whichever way the step count points.
                    assert!(
                        out >= previous,
                        "{terrace:?} at {value}: {out} after {previous}"
                    );
                    assert!(
                        (out - value).abs() <= 0.5 / multiplier.abs() + 1e-5,
                        "{terrace:?} moved {value} to {out}"
                    );
                    previous = out;
                }
                // So a range of the terrace lies between its two ends.
                let (a, b) = (-0.77, 0.31);
                let range = terrace.range(Interval::new(a, b));
                assert_eq!(
                    range,
                    Interval::from_unordered(terrace.apply(a), terrace.apply(b))
                );
            }
        }
        // A step count that is not a number or is zero lets the value through.
        let through = Terrace {
            multiplier: f32::NAN,
            smoothness: 0.5,
        };
        assert_eq!(through.apply(0.37), 0.37);
        assert_eq!(
            Terrace {
                multiplier: 0.0,
                smoothness: 0.5
            }
            .apply(0.37),
            0.37
        );
        // A smoothness that is not a number is the smoothest.
        assert_eq!(
            Terrace {
                multiplier: 4.0,
                smoothness: f32::NAN
            }
            .apply(0.37),
            0.37
        );
    }

    #[test]
    fn fastnoise2_enums_map_onto_the_engine() {
        use fastnoise_lite::FractalType as Fractal;
        assert_eq!(noise_type_from_fastnoise2(0), Some(NoiseType::OpenSimplex2));
        assert_eq!(
            noise_type_from_fastnoise2(1),
            Some(NoiseType::OpenSimplex2S)
        );
        assert_eq!(noise_type_from_fastnoise2(2), Some(NoiseType::Perlin));
        assert_eq!(noise_type_from_fastnoise2(3), Some(NoiseType::Value));
        assert_eq!(noise_type_from_fastnoise2(4), Some(NoiseType::Cellular));
        assert_eq!(noise_type_from_fastnoise2(5), Some(NoiseType::OpenSimplex2));
        assert_eq!(noise_type_from_fastnoise2(6), Some(NoiseType::OpenSimplex2));
        assert_eq!(noise_type_from_fastnoise2(7), None);
        assert_eq!(
            cellular_distance_from_fastnoise2(0),
            Some(CellularDistanceFunction::Euclidean)
        );
        assert_eq!(
            cellular_distance_from_fastnoise2(1),
            Some(CellularDistanceFunction::EuclideanSq)
        );
        assert_eq!(
            cellular_distance_from_fastnoise2(2),
            Some(CellularDistanceFunction::Manhattan)
        );
        assert_eq!(
            cellular_distance_from_fastnoise2(3),
            Some(CellularDistanceFunction::Hybrid)
        );
        assert_eq!(
            cellular_distance_from_fastnoise2(4),
            Some(CellularDistanceFunction::Euclidean)
        );
        assert_eq!(cellular_distance_from_fastnoise2(5), None);
        assert_eq!(
            cellular_return_from_fastnoise2(0),
            Some(CellularReturnType::CellValue)
        );
        assert_eq!(
            cellular_return_from_fastnoise2(3),
            Some(CellularReturnType::Distance2Mul)
        );
        assert_eq!(cellular_return_from_fastnoise2(5), None);
        assert_eq!(fractal_type_from_fastnoise2(3), Some(Fractal::PingPong));
        assert_eq!(fractal_type_from_fastnoise2(4), None);
    }
}
