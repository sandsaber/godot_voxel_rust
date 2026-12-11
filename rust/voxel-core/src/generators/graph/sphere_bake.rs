//! Bakes of a graph's signed distance over a sphere, in panorama projection:
//! the height map and the normal map a shader can use to sharpen a planet
//! seen from far away. Ports the two `bake_sphere_*` functions of upstream's
//! `VoxelGeneratorGraph`.
//!
//! A panorama wraps the sphere once along its width: pixel `ix` of row `iy`
//! looks along [`panorama_direction`]`(ix / width, iy / height)`, so its top
//! row is the south pole and its bottom row the north pole. A row is one
//! latitude, so the graph samples a whole row as one slice.

use std::fmt;

use super::{CompiledGraph, CompiledScratch, GraphInputs, GraphOutput};
use crate::math::vector3::math as v3;
use crate::math::Vector3f;

/// Below this size a strength of the normal map keeps its sign but is taken
/// as this, since it is divided by. As upstream.
const SMALLEST_STRENGTH: f32 = 0.001;

/// Why a sphere bake cannot run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SphereBakeError {
    /// The graph has no SDF output to sample.
    NoSdfOutput,
    /// An image has no pixels, an argument is not finite, or the two bounds
    /// of the height map are the same.
    InvalidInput,
}

impl fmt::Display for SphereBakeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSdfOutput => write!(f, "the graph has no SDF output"),
            Self::InvalidInput => write!(
                f,
                "the dimensions must be above zero, the arguments finite, and the two bounds of the height map different"
            ),
        }
    }
}

/// The direction a panorama pixel looks, on the unit sphere. `u` is the
/// longitude, wrapping once from `0` to `1`; `v` the latitude, from the
/// south pole at `0` to the north pole at `1`.
pub fn panorama_direction(u: f32, v: f32) -> Vector3f {
    let longitude = -std::f32::consts::TAU * u - std::f32::consts::PI;
    let latitude = std::f32::consts::PI * (v - 0.5);
    let (sin_latitude, cos_latitude) = latitude.sin_cos();
    let (sin_longitude, cos_longitude) = longitude.sin_cos();
    Vector3f::new(
        cos_longitude * cos_latitude,
        sin_latitude,
        sin_longitude * cos_latitude,
    )
}

/// Bakes a height map of the graph's signed distance on the sphere of
/// `ref_radius` around the origin, over a `width` by `height` panorama: one
/// value per pixel, row by row. Each is the distance brought from
/// `sdf_min..sdf_max` to `0..1` and turned around, so that the brighter a
/// pixel is, the closer the surface is to the sphere.
///
/// A graph that reads an SDF (`InputSdf`) gets zero for it, as upstream.
pub fn bake_sphere_bumpmap(
    compiled: &CompiledGraph,
    width: usize,
    height: usize,
    ref_radius: f32,
    sdf_min: f32,
    sdf_max: f32,
) -> Result<Vec<f32>, SphereBakeError> {
    check(width, height, &[ref_radius, sdf_min, sdf_max])?;
    if sdf_min == sdf_max {
        return Err(SphereBakeError::InvalidInput);
    }
    let mut rows = Rows::new(compiled, width, ref_radius)?;
    let scale = 1.0 / (sdf_max - sdf_min);
    let mut pixels = Vec::new();
    for iy in 0..height {
        pixels.extend(
            rows.sample(iy as f32 / height as f32, 0.0)
                .into_iter()
                .map(|sdf| (-sdf - sdf_min) * scale),
        );
    }
    Ok(pixels)
}

/// Bakes a normal map of the same surface over the same panorama: one color
/// per pixel, row by row, as `[red, green, blue]` in `0..1`. A normal is
/// read from the distance at the pixel and half a pixel east and north of
/// it; `strength` says how much a difference in distance tilts it (the
/// greater, the more), and its sign which way is out. A normal pointing
/// straight out of the sphere is `(0.5, 0.5, 1)`.
pub fn bake_sphere_normalmap(
    compiled: &CompiledGraph,
    width: usize,
    height: usize,
    ref_radius: f32,
    strength: f32,
) -> Result<Vec<[f32; 3]>, SphereBakeError> {
    check(width, height, &[ref_radius, strength])?;
    let mut rows = Rows::new(compiled, width, ref_radius)?;
    // A strength too small to divide by keeps its sign, at the smallest one.
    let strength = if strength.abs() < SMALLEST_STRENGTH {
        if strength > 0.0 {
            SMALLEST_STRENGTH
        } else {
            -SMALLEST_STRENGTH
        }
    } else {
        strength
    };
    let up = 2.0 / strength;
    // The neighbors are half a pixel away on each side.
    let (east, north) = (0.5 / width as f32, 0.5 / height as f32);
    let mut pixels = Vec::new();
    for iy in 0..height {
        let v = iy as f32 / height as f32;
        let here = rows.sample(v, 0.0);
        let east = rows.sample(v, east);
        let north = rows.sample(v + north, 0.0);
        for i in 0..width {
            let normal = v3::normalized(Vector3f::new(east[i] - here[i], up, north[i] - here[i]));
            pixels.push([
                0.5 * normal.x + 0.5,
                -0.5 * normal.z + 0.5,
                0.5 * normal.y + 0.5,
            ]);
        }
    }
    Ok(pixels)
}

fn check(width: usize, height: usize, arguments: &[f32]) -> Result<(), SphereBakeError> {
    if width == 0 || height == 0 || arguments.iter().any(|value| !value.is_finite()) {
        return Err(SphereBakeError::InvalidInput);
    }
    Ok(())
}

/// Samples the graph along the rows of a panorama of `width` pixels on the
/// sphere of `radius`, keeping its buffers from one row to the next.
struct Rows<'a> {
    compiled: &'a CompiledGraph,
    count: usize,
    width: f32,
    radius: f32,
    scratch: CompiledScratch,
    /// What the graph reads as `InputX` and `InputZ` in the row being sampled.
    xs: Vec<f32>,
    zs: Vec<f32>,
    outputs: Vec<(GraphOutput, Vec<f32>)>,
}

impl<'a> Rows<'a> {
    fn new(
        compiled: &'a CompiledGraph,
        width: usize,
        radius: f32,
    ) -> Result<Self, SphereBakeError> {
        if !compiled.nodes().iter().any(|node| node.kind.is_output()) {
            return Err(SphereBakeError::NoSdfOutput);
        }
        Ok(Self {
            compiled,
            count: width,
            width: width as f32,
            radius,
            scratch: CompiledScratch::new(),
            xs: Vec::with_capacity(width),
            zs: Vec::with_capacity(width),
            outputs: Vec::new(),
        })
    }

    /// The signed distance at each pixel of latitude `v`, their longitudes
    /// shifted by `du`. A graph whose output gives nothing reads as `NaN`.
    fn sample(&mut self, v: f32, du: f32) -> Vec<f32> {
        self.xs.clear();
        self.zs.clear();
        let mut y = 0.0;
        for ix in 0..self.count {
            let direction = panorama_direction(ix as f32 / self.width + du, v);
            self.xs.push(direction.x * self.radius);
            self.zs.push(direction.z * self.radius);
            y = direction.y * self.radius;
        }
        let inputs = GraphInputs {
            x: &self.xs,
            y,
            z: &self.zs,
        };
        self.compiled.generate_slice(
            &inputs,
            self.count,
            &mut self.scratch,
            &mut self.outputs,
            false,
        );
        // The first SDF output is the one sampled.
        let values = (!self.outputs.is_empty()).then(|| self.outputs.swap_remove(0).1);
        self.outputs.clear();
        values.unwrap_or_else(|| vec![f32::NAN; self.count])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generators::graph::{Graph, GraphPort, NodeKind};

    /// A compiled graph whose SDF output is `output`.
    fn graph_with_output(output: NodeKind) -> CompiledGraph {
        let mut graph = Graph::new();
        let node = graph.push(output);
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(node)),
        });
        CompiledGraph::compile(&graph).expect("the test graph compiles")
    }

    fn close(actual: f32, expected: f32) -> bool {
        (actual - expected).abs() < 1e-4
    }

    #[test]
    fn a_panorama_wraps_the_sphere_once_from_south_to_north() {
        let directions = [
            ((0.0, 0.5), (-1.0, 0.0, 0.0)),
            ((0.25, 0.5), (0.0, 0.0, 1.0)),
            ((0.5, 0.5), (1.0, 0.0, 0.0)),
            ((0.75, 0.5), (0.0, 0.0, -1.0)),
            // The top row is the south pole, the bottom row the north one.
            ((0.0, 0.0), (0.0, -1.0, 0.0)),
            ((0.0, 1.0), (0.0, 1.0, 0.0)),
        ];
        for ((u, v), (x, y, z)) in directions {
            let direction = panorama_direction(u, v);
            assert!(
                close(direction.x, x) && close(direction.y, y) && close(direction.z, z),
                "pixel ({u}, {v}) looks along {direction:?}, not ({x}, {y}, {z})"
            );
        }
        // Longitudes run the other way around: a quarter of the image on is
        // the west of where a half is.
        for i in 0..100 {
            for j in 0..50 {
                let direction = panorama_direction(i as f32 / 100.0, j as f32 / 50.0);
                assert!(
                    close(v3::length(direction), 1.0),
                    "{direction:?} is not unit"
                );
            }
        }
    }

    #[test]
    fn the_bumpmap_is_the_distance_turned_around_over_the_sphere() {
        // 16 by 8 pixels, a sphere of radius 10, distances from -10 to 10.
        let (width, height) = (16, 8);
        for (axis, component) in [
            (NodeKind::InputX, 0usize),
            (NodeKind::InputY, 1),
            (NodeKind::InputZ, 2),
        ] {
            let compiled = graph_with_output(axis);
            let bumpmap =
                bake_sphere_bumpmap(&compiled, width, height, 10.0, -10.0, 10.0).expect("baked");
            assert_eq!(bumpmap.len(), width * height);
            for iy in 0..height {
                for ix in 0..width {
                    let on_sphere = panorama_direction(ix as f32 / 16.0, iy as f32 / 8.0);
                    let distance = 10.0 * [on_sphere.x, on_sphere.y, on_sphere.z][component];
                    let expected = (-distance + 10.0) / 20.0;
                    let baked = bumpmap[iy * width + ix];
                    assert!(
                        close(baked, expected),
                        "pixel ({ix}, {iy}) of axis {component}: {baked}, expected {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_bumpmap_scales_to_its_bounds() {
        let compiled = graph_with_output(NodeKind::Constant(-4.0));
        // (-(-4) - -6) / (2 - -6) = 10 / 8
        let bumpmap = bake_sphere_bumpmap(&compiled, 3, 2, 5.0, -6.0, 2.0).expect("baked");
        assert!(bumpmap.iter().all(|value| close(*value, 1.25)));
    }

    #[test]
    fn an_sdf_input_the_graph_reads_is_zero() {
        let compiled = graph_with_output(NodeKind::InputSdf);
        let bumpmap = bake_sphere_bumpmap(&compiled, 4, 2, 5.0, -1.0, 1.0).expect("baked");
        assert!(bumpmap.iter().all(|value| close(*value, 0.5)));
    }

    #[test]
    fn a_flat_surface_gives_normals_pointing_straight_out() {
        for constant in [NodeKind::Constant(0.0), NodeKind::Constant(-7.5)] {
            let compiled = graph_with_output(constant);
            let normalmap = bake_sphere_normalmap(&compiled, 12, 6, 300.0, 1.0).expect("baked");
            assert_eq!(normalmap.len(), 72);
            for normal in &normalmap {
                assert_eq!(normal, &[0.5, 0.5, 1.0]);
            }
        }
    }

    #[test]
    fn a_slope_tilts_the_normals() {
        // The surface is the plane z = 0: it rises towards +z, which is the
        // east a quarter of the way around the sphere.
        let (width, height, radius) = (32, 16, 100.0);
        let compiled = graph_with_output(NodeKind::InputZ);
        let normalmap =
            bake_sphere_normalmap(&compiled, width, height, radius, 1.0).expect("baked");
        let pixel = |ix: usize, iy: usize| {
            let v = iy as f32 / height as f32;
            let distance = |u: f32, v: f32| panorama_direction(u, v).z * radius;
            let here = distance(ix as f32 / width as f32, v);
            let east = distance(ix as f32 / width as f32 + 0.5 / width as f32, v);
            let north = distance(ix as f32 / width as f32, v + 0.5 / height as f32);
            v3::normalized(Vector3f::new(east - here, 2.0, north - here))
        };
        for iy in 0..height {
            for ix in 0..width {
                let normal = pixel(ix, iy);
                let expected = [
                    0.5 * normal.x + 0.5,
                    -0.5 * normal.z + 0.5,
                    0.5 * normal.y + 0.5,
                ];
                let baked = normalmap[iy * width + ix];
                for component in 0..3 {
                    assert!(
                        close(baked[component], expected[component]),
                        "pixel ({ix}, {iy}): {baked:?}, expected {expected:?}"
                    );
                }
            }
        }
        // At the west of the sphere on the equator the surface rises to the
        // east (+z): the normal leans east, so its red is above the middle.
        let west = normalmap[(height / 2) * width];
        assert!(
            west[0] > 0.5 && close(west[1], 0.5) && west[2] < 1.0,
            "{west:?}"
        );
    }

    #[test]
    fn the_strength_says_how_much_and_which_way() {
        let (width, height) = (32, 16);
        let compiled = graph_with_output(NodeKind::InputZ);
        let bake = |strength: f32| {
            bake_sphere_normalmap(&compiled, width, height, 100.0, strength).expect("baked")
        };
        let west = |map: &Vec<[f32; 3]>| map[(height / 2) * width];
        // The greater the strength, the more the same slope tilts the normal
        // away from pointing straight out.
        let gentle = bake(0.1);
        let steep = bake(10.0);
        assert!(
            west(&gentle)[2] > west(&steep)[2],
            "{:?} vs {:?}",
            west(&gentle),
            west(&steep)
        );
        // A negative strength turns the normal over: it points into the sphere.
        let flipped = bake(-1.0);
        assert!(
            west(&flipped)[2] < 0.5 && close(west(&flipped)[1], 0.5),
            "{:?}",
            west(&flipped)
        );
        // A strength too small to divide by keeps its sign, at the smallest
        // one: the normals then point almost straight, in or out.
        for (strength, inward) in [(0.0, true), (-0.0005, true), (0.0005, false)] {
            for normal in bake(strength) {
                let sideways = (normal[0] - 0.5).abs() < 0.01 && (normal[1] - 0.5).abs() < 0.01;
                let along = if inward {
                    normal[2] < 0.01
                } else {
                    normal[2] > 0.99
                };
                assert!(sideways && along, "strength {strength}: {normal:?}");
            }
        }
    }

    #[test]
    fn what_cannot_be_baked_is_refused() {
        let mut graph = Graph::new();
        graph.push(NodeKind::InputX);
        let outputless = CompiledGraph::compile(&graph).expect("compiles");
        assert_eq!(
            bake_sphere_bumpmap(&outputless, 4, 4, 1.0, -1.0, 1.0),
            Err(SphereBakeError::NoSdfOutput)
        );
        assert_eq!(
            bake_sphere_normalmap(&outputless, 4, 4, 1.0, 1.0),
            Err(SphereBakeError::NoSdfOutput)
        );

        let compiled = graph_with_output(NodeKind::InputX);
        assert_eq!(
            bake_sphere_bumpmap(&compiled, 0, 4, 1.0, -1.0, 1.0),
            Err(SphereBakeError::InvalidInput)
        );
        assert_eq!(
            bake_sphere_bumpmap(&compiled, 4, 0, 1.0, -1.0, 1.0),
            Err(SphereBakeError::InvalidInput)
        );
        assert_eq!(
            bake_sphere_bumpmap(&compiled, 4, 4, f32::NAN, -1.0, 1.0),
            Err(SphereBakeError::InvalidInput)
        );
        assert_eq!(
            bake_sphere_bumpmap(&compiled, 4, 4, 1.0, 2.0, 2.0),
            Err(SphereBakeError::InvalidInput)
        );
        assert_eq!(
            bake_sphere_normalmap(&compiled, 4, 4, 1.0, f32::INFINITY),
            Err(SphereBakeError::InvalidInput)
        );
    }
}
