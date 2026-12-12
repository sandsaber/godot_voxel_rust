//! The engine the port samples noise with, against upstream's own C++.
//!
//! `rust/cpp-baseline/dump_noise.cpp` compiles the real
//! `thirdparty/fast_noise/FastNoiseLite.h` of upstream at its pinned commit (the
//! engine behind `ZN_FastNoiseLite`, and the one Godot's `FastNoiseLite` wraps)
//! and prints what it gives: every kind with every fractal and two sets of
//! fractal settings, every way a cell is measured with everything it returns,
//! the rotations of the 3D coordinates, and every domain warp with every warp
//! fractal. Each at the points the file lists, in 2D and in 3D. The file is
//! `voxel-core/tests/golden/fastnoise_lite_cpp.txt`; regenerate it with
//! `rust/cpp-baseline/build_noise.sh`.
//!
//! Every value must come out in the same bits. That is a stronger claim than
//! it looks: 3D OpenSimplex2 has seams, where the term it adds along one axis
//! changes for another, so a value that differs in its last bit anywhere
//! before a seam can differ by the whole jump after it. The published crate
//! the port used wrote three sums of that kernel another way than the C++
//! does, equal in exact arithmetic and not in floats; the vendored copy under
//! `rust/vendor/fastnoise-lite` has them as the C++ has.
//!
//! Both sides round once per operation: Rust never folds a multiplication into
//! an addition, and the C++ is compiled for a desktop target, which has no
//! fused operation to fold into. (A C++ built for a target that has, with the
//! compiler allowed to, could differ from this file in the last bit.)

use fastnoise_lite::{
    CellularDistanceFunction, CellularReturnType, DomainWarpType, FractalType, NoiseType,
    RotationType3D,
};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use voxel_core::generators::noise::WarpConfig;
use voxel_core::generators::simple::NoiseConfig;

const NOISE_TYPES: [&str; 6] = [
    "OpenSimplex2",
    "OpenSimplex2S",
    "Cellular",
    "Perlin",
    "ValueCubic",
    "Value",
];
const FRACTAL_TYPES: [&str; 4] = ["None", "FBm", "Ridged", "PingPong"];
const DISTANCES: [&str; 4] = ["Euclidean", "EuclideanSq", "Manhattan", "Hybrid"];
const RETURNS: [&str; 7] = [
    "CellValue",
    "Distance",
    "Distance2",
    "Distance2Add",
    "Distance2Sub",
    "Distance2Mul",
    "Distance2Div",
];
const JITTERS: [f32; 5] = [1.0, 0.75, 0.0, 1.5, -1.0];
const WARP_TYPES: [&str; 3] = ["OpenSimplex2", "OpenSimplex2Reduced", "BasicGrid"];
const WARP_FRACTALS: [&str; 3] = ["None", "Progressive", "Independent"];
const ROTATIONS: [&str; 3] = ["None", "ImproveXYPlanes", "ImproveXZPlanes"];

/// The two sets of fractal settings the golden was made with: the library's
/// own, and others.
const FRACTAL_SETTINGS: [(i32, f32, f32, f32, f32); 2] =
    [(3, 2.0, 0.5, 0.0, 2.0), (5, 1.7, 0.6, 0.4, 2.5)];
/// The two sets of warp fractal settings: the library's own, and what Godot's
/// resource starts from.
const WARP_SETTINGS: [(i32, f32); 2] = [(3, 2.0), (5, 6.0)];

/// The settings of one block of the golden.
#[derive(Debug, PartialEq)]
enum Settings {
    Noise {
        kind: &'static str,
        fractal: &'static str,
        set: usize,
    },
    Cellular {
        distance: &'static str,
        returns: &'static str,
        jitter: f32,
    },
    Rotation {
        kind: &'static str,
        rotation: &'static str,
    },
    Warp {
        kind: &'static str,
        fractal: &'static str,
        set: usize,
    },
}

impl Settings {
    fn family(&self) -> &'static str {
        match self {
            Settings::Noise { .. } => "noise",
            Settings::Cellular { .. } => "cellular",
            Settings::Rotation { .. } => "rotation",
            Settings::Warp { .. } => "warp",
        }
    }

    fn values_per_point(&self) -> usize {
        match self {
            Settings::Warp { .. } => 5,
            _ => 2,
        }
    }
}

/// One block of the golden: its settings, and what the C++ gives at each
/// point in a row.
struct Block {
    settings: Settings,
    values: Vec<f32>,
}

/// The golden as a whole.
struct Golden {
    points: Vec<[f32; 3]>,
    blocks: Vec<Block>,
}

fn one_of<const N: usize>(name: &str, names: [&'static str; N]) -> &'static str {
    names
        .iter()
        .find(|candidate| **candidate == name)
        .unwrap_or_else(|| panic!("the golden names a setting this test does not know: {name}"))
}

fn place() -> NoiseConfig {
    NoiseConfig {
        frequency: Some(0.06),
        seed: Some(42),
        ..NoiseConfig::default()
    }
}

fn noise_kind(kind: &str) -> NoiseType {
    match kind {
        "OpenSimplex2" => NoiseType::OpenSimplex2,
        "OpenSimplex2S" => NoiseType::OpenSimplex2S,
        "Cellular" => NoiseType::Cellular,
        "Perlin" => NoiseType::Perlin,
        "ValueCubic" => NoiseType::ValueCubic,
        _ => NoiseType::Value,
    }
}

/// The port's settings for a block of noise values.
fn noise_config(settings: &Settings) -> NoiseConfig {
    let mut config = place();
    match *settings {
        Settings::Noise { kind, fractal, set } => {
            let (octaves, lacunarity, gain, weighted, ping_pong) = FRACTAL_SETTINGS[set];
            config.noise_type = Some(noise_kind(kind));
            config.fractal_type = Some(match fractal {
                "None" => FractalType::None,
                "FBm" => FractalType::FBm,
                "Ridged" => FractalType::Ridged,
                _ => FractalType::PingPong,
            });
            config.fractal_octaves = Some(octaves);
            config.fractal_lacunarity = Some(lacunarity);
            config.fractal_gain = Some(gain);
            config.fractal_weighted_strength = Some(weighted);
            config.fractal_ping_pong_strength = Some(ping_pong);
        }
        Settings::Cellular {
            distance,
            returns,
            jitter,
        } => {
            config.noise_type = Some(NoiseType::Cellular);
            config.cellular_distance_function = Some(match distance {
                "Euclidean" => CellularDistanceFunction::Euclidean,
                "EuclideanSq" => CellularDistanceFunction::EuclideanSq,
                "Manhattan" => CellularDistanceFunction::Manhattan,
                _ => CellularDistanceFunction::Hybrid,
            });
            config.cellular_return_type = Some(match returns {
                "CellValue" => CellularReturnType::CellValue,
                "Distance" => CellularReturnType::Distance,
                "Distance2" => CellularReturnType::Distance2,
                "Distance2Add" => CellularReturnType::Distance2Add,
                "Distance2Sub" => CellularReturnType::Distance2Sub,
                "Distance2Mul" => CellularReturnType::Distance2Mul,
                _ => CellularReturnType::Distance2Div,
            });
            config.cellular_jitter = Some(jitter);
        }
        Settings::Rotation { kind, rotation } => {
            config.noise_type = Some(noise_kind(kind));
            config.rotation_type_3d = Some(match rotation {
                "None" => RotationType3D::None,
                "ImproveXYPlanes" => RotationType3D::ImproveXYPlanes,
                _ => RotationType3D::ImproveXZPlanes,
            });
        }
        Settings::Warp { .. } => unreachable!("a warp block is not sampled"),
    }
    config
}

/// The port's settings for a block of moved positions.
fn warp_config(kind: &str, fractal: &str, set: usize) -> WarpConfig {
    let (octaves, lacunarity) = WARP_SETTINGS[set];
    WarpConfig {
        noise_type: Some(match kind {
            "OpenSimplex2" => DomainWarpType::OpenSimplex2,
            "OpenSimplex2Reduced" => DomainWarpType::OpenSimplex2Reduced,
            _ => DomainWarpType::BasicGrid,
        }),
        fractal_type: Some(match fractal {
            "None" => FractalType::None,
            "Progressive" => FractalType::DomainWarpProgressive,
            _ => FractalType::DomainWarpIndependent,
        }),
        fractal_octaves: Some(octaves),
        fractal_lacunarity: Some(lacunarity),
        fractal_gain: Some(0.5),
        frequency: Some(0.06),
        amplitude: Some(25.0),
        seed: Some(42),
        ..WarpConfig::default()
    }
}

/// What the port gives for a block, in the order the golden lists it: a noise
/// value in 2D then in 3D per point, or where the warp moves the point in 2D
/// then in 3D.
fn port_values(block: &Block, points: &[[f32; 3]]) -> Vec<f32> {
    match &block.settings {
        Settings::Warp { kind, fractal, set } => {
            let warp = warp_config(kind, fractal, *set).build();
            let mut values = Vec::with_capacity(points.len() * 5);
            for [x, y, z] in points {
                let (mx, my) = warp.domain_warp_2d(*x, *z);
                values.extend_from_slice(&[mx, my]);
                let (mx, my, mz) = warp.domain_warp_3d(*x, *y, *z);
                values.extend_from_slice(&[mx, my, mz]);
            }
            values
        }
        settings => {
            let sampler = noise_config(settings).sampler();
            let mut values = Vec::with_capacity(points.len() * 2);
            // In 2D the point is `(x, z)`, as a 2D noise of a terrain samples it.
            for [x, y, z] in points {
                values.extend_from_slice(&[
                    sampler.get_noise_2d(*x, *z),
                    sampler.get_noise_3d(*x, *y, *z),
                ]);
            }
            values
        }
    }
}

fn numbers(line: &str) -> Vec<f32> {
    line.split_whitespace()
        .map(|word| word.parse::<f32>().expect("the golden holds numbers"))
        .collect()
}

fn read_golden() -> Golden {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/fastnoise_lite_cpp.txt"
    );
    let file = std::fs::File::open(path).expect("the golden is in the repository");
    let mut lines = BufReader::new(file)
        .lines()
        .map(|line| line.expect("the golden is UTF-8"));
    assert_eq!(
        lines.next().as_deref(),
        Some("FASTNOISELITE_CPP 1"),
        "the golden's banner"
    );
    let count_line = lines.next().expect("the golden lists its points");
    let point_count: usize = count_line
        .strip_prefix("POINTS ")
        .expect("the second line counts the points")
        .parse()
        .expect("a number of points");
    let points: Vec<[f32; 3]> = (0..point_count)
        .map(|_| {
            let numbers = numbers(&lines.next().expect("a point per line"));
            [numbers[0], numbers[1], numbers[2]]
        })
        .collect();

    let mut blocks = Vec::new();
    while let Some(header) = lines.next() {
        let words: Vec<&str> = header.split_whitespace().collect();
        let settings = match words[0] {
            "NOISE" => Settings::Noise {
                kind: one_of(words[1], NOISE_TYPES),
                fractal: one_of(words[2], FRACTAL_TYPES),
                set: words[3].parse().expect("a set of settings"),
            },
            "CELLULAR" => Settings::Cellular {
                distance: one_of(words[1], DISTANCES),
                returns: one_of(words[2], RETURNS),
                jitter: JITTERS[words[3].parse::<usize>().expect("a jitter")],
            },
            "ROTATION" => Settings::Rotation {
                kind: one_of(words[1], NOISE_TYPES),
                rotation: one_of(words[2], ROTATIONS),
            },
            "WARP" => Settings::Warp {
                kind: one_of(words[1], WARP_TYPES),
                fractal: one_of(words[2], WARP_FRACTALS),
                set: words[3].parse().expect("a set of settings"),
            },
            other => panic!("the golden has a block this test does not know: {other}"),
        };
        let values = numbers(&lines.next().expect("a line of values follows a header"));
        assert_eq!(
            values.len(),
            point_count * settings.values_per_point(),
            "{header}: a value per point"
        );
        blocks.push(Block { settings, values });
    }
    Golden { points, blocks }
}

/// A number the way a message shows it: its digits and its bits.
fn shown(value: f32) -> String {
    format!("{value:.9} (0x{:08x})", value.to_bits())
}

/// The bits of some numbers.
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn every_noise_and_warp_of_the_c_library_comes_out_in_the_same_bits() {
    let golden = read_golden();
    let point_count = golden.points.len();
    // Enough that a truncated golden cannot pass: every kind with every
    // fractal and both sets of settings, every cellular combination with
    // every jitter, the rotations, and every warp with both of its sets.
    assert_eq!(
        golden.blocks.len(),
        NOISE_TYPES.len() * FRACTAL_TYPES.len() * FRACTAL_SETTINGS.len()
            + DISTANCES.len() * RETURNS.len() * JITTERS.len()
            + (NOISE_TYPES.len() - 1) * ROTATIONS.len()
            + WARP_TYPES.len() * WARP_FRACTALS.len() * WARP_SETTINGS.len()
    );
    assert!(point_count >= 32, "the golden lists its points");

    let mut compared = 0usize;
    let mut different = Vec::new();
    let mut per_family: BTreeMap<&'static str, usize> = BTreeMap::new();
    for block in &golden.blocks {
        let port = port_values(block, &golden.points);
        assert_eq!(port.len(), block.values.len(), "{:?}", block.settings);
        *per_family.entry(block.settings.family()).or_default() += port.len();
        compared += port.len();
        let per_point = block.settings.values_per_point();
        for (index, (got, expected)) in port.iter().zip(&block.values).enumerate() {
            if got.to_bits() != expected.to_bits() {
                let (which, dimension) = match per_point {
                    5 => (
                        index / 5,
                        ["2D x", "2D y", "3D x", "3D y", "3D z"][index % 5],
                    ),
                    _ => (index / 2, ["2D", "3D"][index % 2]),
                };
                different.push(format!(
                    "{:?}, point {:?}, {dimension}: the port gives {}, the C++ {}",
                    block.settings,
                    golden.points[which],
                    shown(*got),
                    shown(*expected)
                ));
            }
        }
    }
    // Values of each family, so a family that fell out of the golden is seen.
    for (family, count) in &per_family {
        assert!(*count > 100, "{family}: only {count} values compared");
    }
    assert!(
        different.is_empty(),
        "{} of {compared} values differ from the C++:\n{}",
        different.len(),
        different
            .iter()
            .take(20)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// The golden is checked to hold the seams the first test speaks of: the value
/// the C++ gives at the point where the published crate went another way.
#[test]
fn the_golden_holds_the_seam_the_published_crate_missed() {
    let golden = read_golden();
    let seam = [0.25f32, 0.5, 0.75];
    let index = golden
        .points
        .iter()
        .position(|point| *point == seam)
        .expect("the point of the seam is in the golden");
    let block = golden
        .blocks
        .iter()
        .find(|block| {
            block.settings
                == Settings::Warp {
                    kind: "OpenSimplex2",
                    fractal: "Progressive",
                    set: 1,
                }
        })
        .expect("the block of the seam is in the golden");
    // Where the C++ moves it in 3D. The published crate moved it to
    // (3.936254501, -0.351539105, 0.527233720): a last bit the other way,
    // then the other side of a seam in the fifth octave.
    let moved = [
        block.values[index * 5 + 2],
        block.values[index * 5 + 3],
        block.values[index * 5 + 4],
    ];
    // (3.93684387, -0.364241779, 0.53644532), by its bits.
    let expected = [0x407bf540_u32, 0xbeba7de6, 0x3f09547b];
    assert_eq!(
        moved.map(f32::to_bits),
        expected,
        "the C++ moves the point of the seam to {moved:?}"
    );
    // The port moves it there too, bit for bit.
    let port = port_values(block, &golden.points);
    assert_eq!(
        bits(&port[index * 5..index * 5 + 5]),
        bits(&block.values[index * 5..index * 5 + 5])
    );
}
