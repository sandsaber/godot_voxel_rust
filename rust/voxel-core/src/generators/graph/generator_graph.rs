//! [`GraphGenerator`] — adapts a [`Graph`] to the [`VoxelGenerator`] trait.
//!
//! Ports the engine-agnostic half of `generators/graph/voxel_generator_graph.cpp`
//! — its `generate_block`: the block is analysed in sections, a section whose
//! SDF the range analysis shows to lie on one side of the surface is filled
//! without a sample, and any other is walked in Y-slices that the runtime
//! evaluates into the SDF channel. Skips the Godot `Resource`/editor/GPU/
//! serialization machinery and the texture outputs; those live in
//! `voxel-gdext`.

use crate::generators::base::{GenResult, VoxelGenerator, VoxelQueryData};
use crate::generators::graph::{
    CompiledGraph, CompiledScratch, Graph, GraphInputs, GraphNodeId, GraphOutput, GraphScratch,
    NodeKind,
};
use crate::math::{Interval, Vector3i};
use crate::storage::mixel4::{
    encode_indices_to_packed_u16, encode_weights_to_packed_u16_lossy,
    make_encoded_indices_for_single_texture, make_encoded_weights_for_single_texture,
};
use crate::storage::voxel_buffer::{real_to_raw_voxel, SDF_FAR_INSIDE, SDF_FAR_OUTSIDE};
use crate::storage::{ChannelId, VoxelBuffer};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

/// Beyond this distance from the iso-surface, in voxels at LOD 0, a section
/// of a block whose whole range lies is air or matter. Upstream's default.
pub const DEFAULT_SDF_CLIP_THRESHOLD: f32 = 1.5;

/// The side of the sections a block is analysed in. Upstream's default.
pub const DEFAULT_SUBDIVISION_SIZE: u32 = 16;

/// How a graph fills a block: upstream's performance tuning of
/// `VoxelGeneratorGraph`.
///
/// A terrain keeps the generator it was given, so the settings are shared
/// between a resource and every generator built from it, and are read at each
/// block: one changed later holds from then on. Each is an atomic, since
/// paging threads generate blocks while the main thread changes them.
#[derive(Debug)]
pub struct GraphGeneratorSettings {
    /// How far from the iso-surface, in voxels at LOD 0, a section whose whole
    /// range lies beyond is air or matter: it is filled with one value and not
    /// sampled. A high value turns it off and gives a consistent SDF.
    sdf_clip_threshold: AtomicU32,
    /// Whether a block is analysed in sections, so that a block the surface
    /// crosses still has its far parts filled without sampling.
    use_subdivision: AtomicBool,
    /// The side of a section, as it was set. A block is subdivided only if
    /// its size is a multiple of it, and if it is at least 1.
    subdivision_size: AtomicI64,
    /// Whether nodes that read only X and Z are computed on the first slice
    /// of a section and kept for the next ones.
    use_xz_caching: AtomicBool,
    /// Whether a clipped section is filled the other way round, so that it
    /// shows.
    debug_block_clipping: AtomicBool,
    /// How the texture outputs of a graph are stored. Upstream's value: 0 is
    /// [`TextureMode::Mixel4`], 1 is [`TextureMode::Single`].
    texture_mode: AtomicI64,
}

impl Default for GraphGeneratorSettings {
    fn default() -> Self {
        Self::new()
    }
}

impl GraphGeneratorSettings {
    /// Upstream's defaults.
    pub fn new() -> Self {
        Self {
            sdf_clip_threshold: AtomicU32::new(DEFAULT_SDF_CLIP_THRESHOLD.to_bits()),
            use_subdivision: AtomicBool::new(true),
            subdivision_size: AtomicI64::new(i64::from(DEFAULT_SUBDIVISION_SIZE)),
            use_xz_caching: AtomicBool::new(true),
            debug_block_clipping: AtomicBool::new(false),
            texture_mode: AtomicI64::new(TextureMode::Mixel4.value()),
        }
    }

    pub fn sdf_clip_threshold(&self) -> f32 {
        f32::from_bits(self.sdf_clip_threshold.load(Ordering::Relaxed))
    }

    /// A negative threshold is zero. One that is not a number never clips,
    /// as in upstream where no range is beyond it.
    pub fn set_sdf_clip_threshold(&self, threshold: f32) {
        let threshold = if threshold.is_finite() {
            threshold.max(0.0)
        } else {
            f32::INFINITY
        };
        self.sdf_clip_threshold
            .store(threshold.to_bits(), Ordering::Relaxed);
    }

    pub fn use_subdivision(&self) -> bool {
        self.use_subdivision.load(Ordering::Relaxed)
    }

    pub fn set_use_subdivision(&self, enabled: bool) {
        self.use_subdivision.store(enabled, Ordering::Relaxed);
    }

    pub fn subdivision_size(&self) -> i64 {
        self.subdivision_size.load(Ordering::Relaxed)
    }

    /// Stored as given. A block is subdivided by it only if its size is a
    /// multiple of it, so a size below 1 never subdivides.
    pub fn set_subdivision_size(&self, size: i64) {
        self.subdivision_size.store(size, Ordering::Relaxed);
    }

    pub fn use_xz_caching(&self) -> bool {
        self.use_xz_caching.load(Ordering::Relaxed)
    }

    pub fn set_use_xz_caching(&self, enabled: bool) {
        self.use_xz_caching.store(enabled, Ordering::Relaxed);
    }

    pub fn debug_block_clipping(&self) -> bool {
        self.debug_block_clipping.load(Ordering::Relaxed)
    }

    pub fn set_debug_block_clipping(&self, enabled: bool) {
        self.debug_block_clipping.store(enabled, Ordering::Relaxed);
    }

    /// How the texture outputs of a graph are stored.
    pub fn texture_mode(&self) -> TextureMode {
        TextureMode::from_value(self.texture_mode.load(Ordering::Relaxed))
            .unwrap_or(TextureMode::Mixel4)
    }

    pub fn set_texture_mode(&self, mode: TextureMode) {
        self.texture_mode.store(mode.value(), Ordering::Relaxed);
    }
}

/// Wraps a [`Graph`] in a [`VoxelGenerator`] that fills a `VoxelBuffer` block
/// by executing the graph a Y-slice of a section at a time. The graph must
/// contain at least one `OutputSdf` node; otherwise `generate_block` is a
/// no-op.
///
/// The graph is compiled once (lazily on first `generate_block`) into a
/// [`CompiledGraph`], which caches the topological order, classifies
/// Y-independent nodes (XZ-outer-group prefix), and uses dense scratch
/// buffers. Y-independent subgraphs are evaluated once per section and kept
/// across its Y-slices instead of recomputed every slice.
///
/// A section whose SDF the analysis shows to lie entirely on one side of the
/// iso-surface is filled without sampling: upstream's `sdf_clip_threshold`,
/// `use_subdivision` and `subdivision_size`, in [`GraphGeneratorSettings`].
pub struct GraphGenerator {
    graph: Graph,
    /// Per-instance scratch for the legacy free-function path.
    scratch: Mutex<GraphScratch>,
    /// Lazily-compiled analysis of `graph` (built on first `generate_block`).
    /// Shared via `Arc` so `generate_block` hands out cheap references
    /// instead of deep-cloning the compiled node vector per block.
    compiled: Mutex<Option<Arc<CompiledGraph>>>,
    /// Dense scratch for the compiled path.
    compiled_scratch: Mutex<CompiledScratch>,
    /// Optional scaling applied to world coordinates before they're fed into
    /// the graph (mirrors C++ `lod` stride handling). `1.0` is the identity.
    coordinate_scale: f32,
    settings: Arc<GraphGeneratorSettings>,
}

impl GraphGenerator {
    pub fn new(graph: Graph) -> Self {
        Self {
            graph,
            scratch: Mutex::new(GraphScratch::new()),
            compiled: Mutex::new(None),
            compiled_scratch: Mutex::new(CompiledScratch::new()),
            coordinate_scale: 1.0,
            settings: Arc::new(GraphGeneratorSettings::new()),
        }
    }

    /// Shares `settings`, instead of starting a set of its own.
    pub fn with_settings(mut self, settings: Arc<GraphGeneratorSettings>) -> Self {
        self.settings = settings;
        self
    }

    /// The settings, to change what the next blocks do.
    pub fn settings(&self) -> &GraphGeneratorSettings {
        &self.settings
    }

    /// Scales input coordinates by `scale` (useful for LOD: `1 << lod`).
    pub fn with_coordinate_scale(mut self, scale: f32) -> Self {
        self.coordinate_scale = scale;
        self
    }

    /// Enables/disables the XZ-prefix cache of the compiled path (upstream
    /// `use_xz_caching`). Disabling forces full re-evaluation every Y-slice.
    pub fn with_xz_caching(self, enabled: bool) -> Self {
        self.settings.set_use_xz_caching(enabled);
        self
    }

    /// Read-only access to the underlying graph.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Returns the node id of the first `OutputSdf` node, if any. Used by
    /// tests to assert the graph has at least one output before generation.
    pub fn first_sdf_output(&self) -> Option<GraphNodeId> {
        self.graph
            .nodes()
            .iter()
            .find(|n| matches!(n.kind, NodeKind::OutputSdf { .. }))
            .map(|n| n.id)
    }

    /// Ensure the compiled graph is built (once). Returns a cheap `Arc`
    /// handle so the caller doesn't hold the lock across generation and
    /// doesn't pay a deep clone of the compiled nodes per block. On a
    /// topology error (cycle / dangling port) the legacy path is used
    /// instead.
    fn ensure_compiled(&self) -> Option<Arc<CompiledGraph>> {
        let mut guard = self.compiled.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = CompiledGraph::compile(&self.graph).ok().map(Arc::new);
        }
        guard.clone()
    }
}

impl VoxelGenerator for GraphGenerator {
    fn generate_block(&self, input: VoxelQueryData<'_>) -> GenResult {
        // Prefer the compiled path. Fall back to the legacy path if the
        // graph failed to compile (cycle / dangling port).
        if let Some(compiled) = self.ensure_compiled() {
            let mut cscratch = self
                .compiled_scratch
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            generate_block_with_compiled_graph(
                &compiled,
                input,
                &mut cscratch,
                self.coordinate_scale,
                &self.settings,
            )
        } else {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            generate_block_with_graph(&self.graph, input, &mut scratch, self.coordinate_scale);
            GenResult::default()
        }
    }

    /// Which channels the graph writes. A graph that did not compile reports
    /// none.
    fn used_channels_mask(&self) -> u32 {
        let Some(compiled) = self.ensure_compiled() else {
            return 0;
        };
        let mut mask = 0;
        for (kind, _) in compiled.outputs() {
            match kind {
                GraphOutput::Sdf => mask |= 1 << ChannelId::Sdf.index(),
                GraphOutput::Type => mask |= 1 << ChannelId::Type.index(),
                GraphOutput::SingleTexture | GraphOutput::Weight(_) => {
                    mask |= 1 << ChannelId::Indices.index();
                    if self.settings.texture_mode() == TextureMode::Mixel4 {
                        mask |= 1 << ChannelId::Weights.index();
                    }
                }
            }
        }
        mask
    }
}

/// Free-function form of [`GraphGenerator::generate_block`] on the interpreter,
/// for a graph that did not compile. The C++ side has the same split (the
/// runtime is independent of the `VoxelGenerator` wrapper).
pub fn generate_block_with_graph(
    graph: &Graph,
    input: VoxelQueryData<'_>,
    scratch: &mut GraphScratch,
    coordinate_scale: f32,
) {
    let size = input.buffer.size();
    let sdf_channel = ChannelId::Sdf.index();
    let lod = input.lod;
    let lod_stride = (1u32 << lod) as f32;

    // Pre-allocated scratch buffers for the per-slice X/Z world coordinates.
    // Reused across Y-slices to avoid reallocation. The slice has
    // `size.x * size.z` voxels (ZXY layout — Y innermost).
    let slice_size = (size.x as usize) * (size.z as usize);
    let mut xs: Vec<f32> = vec![0.0; slice_size];
    let mut zs: Vec<f32> = vec![0.0; slice_size];
    let mut outputs: Vec<(GraphOutput, Vec<f32>)> = Vec::new();

    // Build the X and Z coordinate slices once: they are independent of y
    // (ZXY layout — only `world_y` changes per slice).
    for z in 0..size.z {
        for x in 0..size.x {
            let i = (x as usize) + (z as usize) * (size.x as usize);
            xs[i] = (input.origin_in_voxels.x as f32 + x as f32 * lod_stride) * coordinate_scale;
            zs[i] = (input.origin_in_voxels.z as f32 + z as f32 * lod_stride) * coordinate_scale;
        }
    }

    for y in 0..size.y {
        let world_y = (input.origin_in_voxels.y as f32 + y as f32 * lod_stride) * coordinate_scale;
        let inputs = GraphInputs {
            x: &xs,
            y: world_y,
            z: &zs,
        };
        if graph
            .generate(&inputs, slice_size, scratch, &mut outputs)
            .is_err()
        {
            // Topology error: bail out (matches the C++ behaviour of
            // printing an error and leaving the block at its default).
            return;
        }

        // Copy the SDF output into the VoxelBuffer's SDF channel for this
        // slice. This path is for a graph that did not compile: it writes
        // the SDF and nothing else.
        if let Some((GraphOutput::Sdf, slice)) =
            outputs.iter().find(|(kind, _)| *kind == GraphOutput::Sdf)
        {
            write_sdf_slice(input.buffer, sdf_channel, size, y, slice);
        }
    }

    input.buffer.compress_uniform_channels();
}

/// The world coordinates a block's section spans: from its first voxel to
/// where the next one begins.
fn world_span(first: i32, past_last: i32, scale: f32) -> Interval {
    Interval::new(first as f32 * scale, past_last as f32 * scale)
}

/// How a graph's texture outputs are stored. Upstream's `TextureMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureMode {
    /// Four indices and four weights of 4 bits per voxel, in the Indices and
    /// Weights channels. The default.
    Mixel4,
    /// One index of 8 bits per voxel, in the Indices channel: the texture
    /// with the highest weight.
    Single,
}

impl TextureMode {
    /// Upstream's value of the mode.
    pub fn value(self) -> i64 {
        match self {
            TextureMode::Mixel4 => 0,
            TextureMode::Single => 1,
        }
    }

    /// The mode of upstream's value, if it is one.
    pub fn from_value(value: i64) -> Option<Self> {
        match value {
            0 => Some(TextureMode::Mixel4),
            1 => Some(TextureMode::Single),
            _ => None,
        }
    }
}

/// The most weight outputs a graph can have, and the most layers: upstream's
/// fixed array of them.
pub const MAX_WEIGHT_OUTPUTS: usize = 16;

/// Fills a block from a [`CompiledGraph`], as upstream's
/// `VoxelGeneratorGraph::generate` does.
///
/// The block is analysed in sections: the whole block, unless `use_subdivision`
/// is on and the block's size is a multiple of `subdivision_size`. What the
/// analysis says of each output's range over a section decides how it is
/// filled:
///
/// - a section whose SDF range lies entirely beyond `sdf_clip_threshold`
///   (times the LOD stride) on one side: one value, [`SDF_FAR_OUTSIDE`] or
///   [`SDF_FAR_INSIDE`], without sampling;
/// - an output whose range is one single value: that value, without sampling;
///   the type truncated, a single texture the index it rounds to;
/// - any other: sampled voxel by voxel, a Y-slice at a time. A type is
///   rounded. A single texture is the index it rounds to.
/// - the weights: gathered wherever the SDF is not air, in every section
///   sampled for it or for another output. Each weight output is the weight
///   of its texture layer, and the voxels keep the four in [`TextureMode`]:
///   with fewer than four weight outputs the rest of the slots take layers
///   nothing writes, with more than four the ones above a fifth. Where the
///   SDF came out air, the texture outputs are skipped: there is no matter
///   to give a texture to.
///
/// Returns [`GenResult::max_lod`] when the graph has an SDF output and no
/// type output, and every section came out air or every one matter: the
/// iso-surface is not in the block, however precise. With
/// `debug_block_clipping` on, the clipped sections are filled the other way
/// round, so that they show.
pub fn generate_block_with_compiled_graph(
    compiled: &CompiledGraph,
    mut input: VoxelQueryData<'_>,
    scratch: &mut CompiledScratch,
    coordinate_scale: f32,
    settings: &GraphGeneratorSettings,
) -> GenResult {
    let size = input.buffer.size();
    let buffer = &mut input.buffer;
    let sdf_channel = ChannelId::Sdf.index();
    let type_channel = ChannelId::Type.index();
    let indices_channel = ChannelId::Indices.index();
    let weights_channel = ChannelId::Weights.index();
    let lod = input.lod;
    let lod_stride = (1u32 << lod) as f32;
    let origin = input.origin_in_voxels;
    let texture_mode = settings.texture_mode();

    // No output node → leave the buffer at its defaults.
    if compiled.outputs().is_empty() {
        return GenResult::default();
    }

    // Clip threshold must be higher for higher lod indexes because distances
    // for one sampled voxel are also larger.
    let clip_threshold = settings.sdf_clip_threshold() * lod_stride;
    // Block size must be a multiple of section size, as all sections must
    // have the same size.
    let subdivision = settings.subdivision_size();
    let subdivides = settings.use_subdivision()
        && subdivision >= 1
        && i64::from(size.x) % subdivision == 0
        && i64::from(size.y) % subdivision == 0
        && i64::from(size.z) % subdivision == 0;
    let section = if subdivides {
        Vector3i::splat(subdivision as i32)
    } else {
        size
    };
    let (air_sdf, matter_sdf) = if settings.debug_block_clipping() {
        (SDF_FAR_INSIDE, SDF_FAR_OUTSIDE)
    } else {
        (SDF_FAR_OUTSIDE, SDF_FAR_INSIDE)
    };
    let depth = buffer.channel_depth(sdf_channel);

    let other = OtherOutputs::of(compiled.outputs());
    // Whether every section so far is air, and whether every one is matter.
    // A type output can tell matter apart where the SDF says only "air".
    let sdf_alone = other.sdf_at.is_some() && other.type_at.is_none();
    let (mut all_air, mut all_matter) = (sdf_alone, sdf_alone);
    let (mut xs, mut zs) = (Vec::<f32>::new(), Vec::<f32>::new());
    let mut outputs: Vec<(GraphOutput, Vec<f32>)> = Vec::new();

    // For each subdivision of the block.
    for sz in (0..size.z).step_by(section.z as usize) {
        for sy in (0..size.y).step_by(section.y as usize) {
            for sx in (0..size.x).step_by(section.x as usize) {
                let rmin = Vector3i::new(sx, sy, sz);
                let rmax = rmin + section;
                let gmin = origin + (rmin << lod);
                let gmax = origin + (rmax << lod);

                // A quick analysis of the area. It is only sampled if
                // necessary.
                let ranges = compiled.analyze_outputs(
                    world_span(gmin.x, gmax.x, coordinate_scale),
                    world_span(gmin.y, gmax.y, coordinate_scale),
                    world_span(gmin.z, gmax.z, coordinate_scale),
                );
                let range_of = |at: usize| ranges[at].1;

                let mut sample = false;
                let mut sdf_is_air = true;
                let mut sdf_is_matter = false;
                let mut sdf_is_uniform = true;
                if let Some(range) = other.sdf_at.map(range_of) {
                    if range.min > clip_threshold && range.max > clip_threshold {
                        buffer.fill_area(
                            real_to_raw_voxel(air_sdf, depth),
                            rmin,
                            rmax,
                            sdf_channel,
                        );
                    } else if range.min < -clip_threshold && range.max < -clip_threshold {
                        buffer.fill_area(
                            real_to_raw_voxel(matter_sdf, depth),
                            rmin,
                            rmax,
                            sdf_channel,
                        );
                        sdf_is_air = false;
                        sdf_is_matter = true;
                    } else if range.is_single_value() {
                        buffer.fill_area(
                            real_to_raw_voxel(range.min, depth),
                            rmin,
                            rmax,
                            sdf_channel,
                        );
                        sdf_is_air = range.min > 0.0;
                        sdf_is_matter = !sdf_is_air;
                    } else {
                        // The SDF is not uniform: it is computed per voxel.
                        sample = true;
                        sdf_is_air = false;
                        sdf_is_uniform = false;
                    }
                    all_air &= sdf_is_air;
                    all_matter &= sdf_is_matter;
                }

                let mut type_is_uniform = false;
                if let Some(range) = other.type_at.map(range_of) {
                    if range.is_single_value() {
                        buffer.fill_area(range.min as i64 as u64, rmin, rmax, type_channel);
                        type_is_uniform = true;
                    } else {
                        sample = true;
                    }
                }

                let mut single_texture_is_uniform = false;
                if let Some(range) = other
                    .single_texture_at
                    .map(range_of)
                    .filter(|_| !sdf_is_air)
                {
                    if range.is_single_value() {
                        fill_single_texture(buffer, rmin, rmax, range.min as i64, texture_mode);
                        single_texture_is_uniform = true;
                    } else {
                        sample = true;
                    }
                }

                // The weights are gathered wherever the SDF is not air, as
                // upstream does: there is matter to give a texture to.
                let gathers_weights = !other.weights.is_empty() && !sdf_is_air;
                sample |= gathers_weights;

                // We found all we need with range analysis, no need to
                // calculate per voxel.
                if !sample {
                    continue;
                }
                // In Mixel4 mode a single texture leaves full weight to its
                // slot and none to the others.
                if !single_texture_is_uniform
                    && other.single_texture_at.is_some()
                    && texture_mode == TextureMode::Mixel4
                {
                    buffer.fill_area(
                        u64::from(make_encoded_weights_for_single_texture()),
                        rmin,
                        rmax,
                        weights_channel,
                    );
                }

                // XZ coordinates are the same on every Y-slice of the section.
                let slice_size = (section.x as usize) * (section.z as usize);
                xs.resize(slice_size, 0.0);
                zs.resize(slice_size, 0.0);
                for rz in rmin.z..rmax.z {
                    for rx in rmin.x..rmax.x {
                        let i =
                            (rx - rmin.x) as usize + (rz - rmin.z) as usize * section.x as usize;
                        xs[i] = (origin.x as f32 + rx as f32 * lod_stride) * coordinate_scale;
                        zs[i] = (origin.z as f32 + rz as f32 * lod_stride) * coordinate_scale;
                    }
                }
                // First slice: the whole graph. The next ones: what reads
                // only X and Z is kept, unless the cache is off.
                for ry in rmin.y..rmax.y {
                    let world_y = (origin.y as f32 + ry as f32 * lod_stride) * coordinate_scale;
                    let inputs = GraphInputs {
                        x: &xs,
                        y: world_y,
                        z: &zs,
                    };
                    compiled.generate_slice(
                        &inputs,
                        slice_size,
                        scratch,
                        &mut outputs,
                        settings.use_xz_caching() && ry != rmin.y,
                    );
                    let slice_of = |kind: GraphOutput| {
                        outputs
                            .iter()
                            .find(|(found, _)| *found == kind)
                            .map(|(_, slice)| slice.as_slice())
                    };
                    if let Some(slice) = other
                        .sdf_at
                        .and_then(|at| slice_of(compiled.outputs()[at].0))
                    {
                        if !sdf_is_uniform {
                            write_sdf_section_slice(buffer, sdf_channel, rmin, rmax, ry, slice);
                        }
                    }
                    if !type_is_uniform {
                        if let Some(slice) = other
                            .type_at
                            .and_then(|at| slice_of(compiled.outputs()[at].0))
                        {
                            write_integer_section_slice(
                                buffer,
                                type_channel,
                                rmin,
                                rmax,
                                ry,
                                slice,
                            );
                        }
                    }
                    if !single_texture_is_uniform && other.single_texture_at.is_some() {
                        if let Some(slice) = other
                            .single_texture_at
                            .and_then(|at| slice_of(compiled.outputs()[at].0))
                        {
                            write_single_texture_section_slice(
                                buffer,
                                rmin,
                                rmax,
                                ry,
                                slice,
                                texture_mode,
                            );
                        }
                    }
                    if gathers_weights {
                        let values: Vec<&[f32]> = other
                            .weights
                            .iter()
                            .map(|(_, at)| slice_of(compiled.outputs()[*at].0).unwrap_or(&[]))
                            .collect();
                        let layers: Vec<u8> =
                            other.weights.iter().map(|(layer, _)| *layer).collect();
                        let at = SliceAt { rmin, rmax, ry };
                        match texture_mode {
                            TextureMode::Mixel4 => write_weight_section_slice_mixel4(
                                buffer,
                                (indices_channel, weights_channel),
                                at,
                                &values,
                                &layers,
                                other.spare_indices,
                            ),
                            TextureMode::Single => write_weight_section_slice_single(
                                buffer,
                                indices_channel,
                                at,
                                &values,
                                &layers,
                            ),
                        }
                    }
                }
            }
        }
    }

    buffer.compress_uniform_channels();
    // Different from finding the block uniform: the analysis says the SDF
    // never crosses zero in this area, no matter how precise. Relying on
    // the block's uniform channels would bring up false positives due to LOD
    // aliasing.
    if all_air || all_matter {
        GenResult::max_lod()
    } else {
        GenResult::default()
    }
}

/// The outputs of a graph other than its SDF, and where each is in the
/// graph's list of outputs.
struct OtherOutputs {
    sdf_at: Option<usize>,
    type_at: Option<usize>,
    single_texture_at: Option<usize>,
    /// The weight outputs by layer: the layer, and where the output is.
    weights: Vec<(u8, usize)>,
    /// Four layers no weight output writes, for the slots the weights leave.
    spare_indices: [u8; 4],
}

impl OtherOutputs {
    fn of(outputs: &[(GraphOutput, usize)]) -> Self {
        let at = |wanted: GraphOutput| outputs.iter().position(|(found, _)| *found == wanted);
        let mut weights: Vec<(u8, usize)> = outputs
            .iter()
            .enumerate()
            .filter_map(|(at, (found, _))| match found {
                GraphOutput::Weight(layer) => Some((*layer, at)),
                _ => None,
            })
            .collect();
        // By layer, for determinism.
        weights.sort_unstable();
        let mut spare_indices = [0u8; 4];
        let mut count = 0;
        for layer in 0..16u8 {
            if count == spare_indices.len() {
                break;
            }
            if !weights.iter().any(|(used, _)| *used == layer) {
                spare_indices[count] = layer;
                count += 1;
            }
        }
        Self {
            sdf_at: at(GraphOutput::Sdf),
            type_at: at(GraphOutput::Type),
            single_texture_at: at(GraphOutput::SingleTexture),
            weights,
            spare_indices,
        }
    }
}

/// One Y-slice of a section of a block: the section's place in the block,
/// and the row.
#[derive(Clone, Copy)]
struct SliceAt {
    rmin: Vector3i,
    rmax: Vector3i,
    ry: i32,
}

impl SliceAt {
    /// Every voxel of the slice with its index in the slice: a row at a
    /// time, and along the row.
    fn voxels(self) -> impl Iterator<Item = (i32, i32, usize)> {
        let width = (self.rmax.x - self.rmin.x) as usize;
        (self.rmin.z..self.rmax.z).flat_map(move |rz| {
            (self.rmin.x..self.rmax.x).map(move |rx| {
                (
                    rx,
                    rz,
                    (rx - self.rmin.x) as usize + (rz - self.rmin.z) as usize * width,
                )
            })
        })
    }
}

/// The weight of an output at voxel `i` of its slice. A slice with one
/// value is that value everywhere.
fn weight_at(slice: &[f32], i: usize) -> f32 {
    slice[i.min(slice.len() - 1)]
}

/// What a weight becomes in Mixel4: `255` times it, cut off at both ends
/// and truncated to a byte.
fn weight_byte(weight: f32) -> u8 {
    crate::math::funcs::clamp(weight * 255.0, 0.0, 255.0) as u8
}

/// A section whose single texture is one value.
fn fill_single_texture(
    buffer: &mut VoxelBuffer,
    rmin: Vector3i,
    rmax: Vector3i,
    index: i64,
    mode: TextureMode,
) {
    match mode {
        TextureMode::Mixel4 => {
            let index = i64::clamp(index, 0, 15) as u8;
            buffer.fill_area(
                u64::from(make_encoded_indices_for_single_texture(index)),
                rmin,
                rmax,
                ChannelId::Indices.index(),
            );
            buffer.fill_area(
                u64::from(make_encoded_weights_for_single_texture()),
                rmin,
                rmax,
                ChannelId::Weights.index(),
            );
        }
        TextureMode::Single => buffer.fill_area(
            i64::clamp(index, 0, 255) as u64,
            rmin,
            rmax,
            ChannelId::Indices.index(),
        ),
    }
}

/// The index a single texture takes where it is sampled: the value rounded,
/// and kept to what the mode can hold.
fn sampled_texture_index(value: f32, mode: TextureMode) -> u8 {
    let top = match mode {
        TextureMode::Mixel4 => 15,
        TextureMode::Single => 255,
    };
    i64::clamp(value.round() as i64, 0, top) as u8
}

/// Writes one Y-slice of a section's single texture.
fn write_single_texture_section_slice(
    buffer: &mut VoxelBuffer,
    rmin: Vector3i,
    rmax: Vector3i,
    ry: i32,
    slice: &[f32],
    mode: TextureMode,
) {
    let width = (rmax.x - rmin.x) as usize;
    let channel = ChannelId::Indices.index();
    for rz in rmin.z..rmax.z {
        for rx in rmin.x..rmax.x {
            let i = (rx - rmin.x) as usize + (rz - rmin.z) as usize * width;
            let index = sampled_texture_index(slice[i], mode);
            let value = match mode {
                TextureMode::Mixel4 => u64::from(make_encoded_indices_for_single_texture(index)),
                TextureMode::Single => u64::from(index),
            };
            buffer.set_voxel(value, rx, ry, rz, channel);
        }
    }
}

/// Writes one Y-slice of a section: `slice` holds the section's `x` by `z`
/// voxels of its row `ry`, the row by row.
fn write_sdf_section_slice(
    buffer: &mut VoxelBuffer,
    channel: usize,
    rmin: Vector3i,
    rmax: Vector3i,
    ry: i32,
    slice: &[f32],
) {
    let width = (rmax.x - rmin.x) as usize;
    for rz in rmin.z..rmax.z {
        for rx in rmin.x..rmax.x {
            let i = (rx - rmin.x) as usize + (rz - rmin.z) as usize * width;
            buffer.set_voxel_f(slice[i], rx, ry, rz, channel);
        }
    }
}

/// Writes one Y-slice of a section's type: each value rounded.
fn write_integer_section_slice(
    buffer: &mut VoxelBuffer,
    channel: usize,
    rmin: Vector3i,
    rmax: Vector3i,
    ry: i32,
    slice: &[f32],
) {
    let width = (rmax.x - rmin.x) as usize;
    for rz in rmin.z..rmax.z {
        for rx in rmin.x..rmax.x {
            let i = (rx - rmin.x) as usize + (rz - rmin.z) as usize * width;
            buffer.set_voxel(slice[i].round() as i64 as u64, rx, ry, rz, channel);
        }
    }
}

/// Writes one Y-slice of a section's weights in Mixel4: four slots a voxel.
/// With four weight outputs or fewer, each takes a slot and the rest keep
/// layers nothing writes. With more, the four first above a fifth are kept.
fn write_weight_section_slice_mixel4(
    buffer: &mut VoxelBuffer,
    channels: (usize, usize),
    at: SliceAt,
    values: &[&[f32]],
    layers: &[u8],
    spare_indices: [u8; 4],
) {
    let (indices_channel, weights_channel) = channels;
    for (rx, rz, i) in at.voxels() {
        let (weights, indices) = if values.len() <= 4 {
            let mut weights = [0u8; 4];
            let mut indices = spare_indices;
            for (oi, value) in values.iter().enumerate() {
                weights[oi] = weight_byte(weight_at(value, i));
                indices[oi] = layers[oi];
            }
            (weights, indices)
        } else {
            // More weights than a voxel has slots. The ones above a fifth
            // come first; this is not a sort, but faster.
            const PIVOT: f32 = 1.0 / 5.0;
            let mut weights = [255u8, 0, 0, 0];
            let mut indices = [0u8; 4];
            let mut skipped = [0usize; MAX_WEIGHT_OUTPUTS];
            let mut skipped_count = 0;
            let mut recorded = 0;
            for oi in 0..values.len() {
                if recorded == 4 {
                    break;
                }
                let weight = weight_at(values[oi], i);
                if weight > PIVOT {
                    weights[recorded] = weight_byte(weight);
                    indices[recorded] = layers[oi];
                    recorded += 1;
                } else {
                    skipped[skipped_count] = oi;
                    skipped_count += 1;
                }
            }
            // Fewer above the pivot than there are slots: the slots left
            // take layers of outputs below it, whose weight stays zero.
            // An index left twice would let the later of two weights win.
            for slot in recorded..4 {
                if slot - recorded >= skipped_count {
                    break;
                }
                indices[slot] = layers[skipped[slot - recorded]];
            }
            (weights, indices)
        };
        let encoded_indices =
            encode_indices_to_packed_u16(indices[0], indices[1], indices[2], indices[3]);
        let encoded_weights =
            encode_weights_to_packed_u16_lossy(weights[0], weights[1], weights[2], weights[3]);
        buffer.set_voxel(u64::from(encoded_indices), rx, at.ry, rz, indices_channel);
        buffer.set_voxel(u64::from(encoded_weights), rx, at.ry, rz, weights_channel);
    }
}

/// Writes one Y-slice of a section's weights in Single mode: the layer of
/// the highest weight.
fn write_weight_section_slice_single(
    buffer: &mut VoxelBuffer,
    channel: usize,
    at: SliceAt,
    values: &[&[f32]],
    layers: &[u8],
) {
    for (rx, rz, i) in at.voxels() {
        let mut highest = 0.0f32;
        let mut selected = 0u8;
        for (value, layer) in values.iter().zip(layers) {
            let weight = weight_at(value, i);
            if weight > highest {
                highest = weight;
                selected = *layer;
            }
        }
        buffer.set_voxel(u64::from(selected), rx, at.ry, rz, channel);
    }
}

/// Writes one Y-slice of the whole block.
fn write_sdf_slice(
    buffer: &mut VoxelBuffer,
    channel: usize,
    size: Vector3i,
    y: i32,
    slice: &[f32],
) {
    for z in 0..size.z {
        for x in 0..size.x {
            let i = (x as usize) + (z as usize) * (size.x as usize);
            buffer.set_voxel_f(slice[i], x, y, z, channel);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generators::graph::GraphPort;
    use crate::math::Vector3i;
    use crate::storage::{ChannelDepth, Compression, VoxelFormat};

    /// A threshold no SDF of these tests reaches: nothing is clipped.
    const NO_CLIPPING: f32 = 1.0e30;

    /// A generator of `graph` that samples every voxel.
    fn unclipped(graph: Graph) -> GraphGenerator {
        let generator = GraphGenerator::new(graph);
        generator.settings().set_sdf_clip_threshold(NO_CLIPPING);
        generator
    }

    /// A 32-bit SDF block of `size`.
    fn block(size: Vector3i) -> VoxelBuffer {
        let mut buffer = VoxelBuffer::with_size(size);
        let mut format = VoxelFormat::new();
        format.depths[ChannelId::Sdf.index()] = ChannelDepth::Bit32;
        format.configure_buffer(&mut buffer);
        buffer
    }

    fn sdf(buffer: &VoxelBuffer, x: i32, y: i32, z: i32) -> f32 {
        buffer.get_voxel_f(x, y, z, ChannelId::Sdf.index())
    }

    fn generate(
        generator: &GraphGenerator,
        buffer: &mut VoxelBuffer,
        origin: Vector3i,
        lod: u32,
    ) -> GenResult {
        generator.generate_block(VoxelQueryData {
            buffer,
            origin_in_voxels: origin,
            lod,
        })
    }

    /// `sdf = y - height`: ground with nothing on it.
    fn plane_graph(height: f32) -> Graph {
        let mut graph = Graph::new();
        let y = graph.push(NodeKind::InputY);
        let ground = graph.push(NodeKind::Constant(height));
        let plane = graph.push(NodeKind::SdfPlane {
            y: Some(GraphPort::new(y)),
            height: Some(GraphPort::new(ground)),
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(plane)),
        });
        graph
    }

    /// Build a graph that computes `sin(x) + 1` and writes the result to the
    /// SDF channel. With a constant offset, every voxel of the resulting
    /// buffer is `>= 1.0`, so the block is fully "outside" any iso-surface.
    fn sin_plus_one_graph() -> Graph {
        let mut graph = Graph::new();
        let x = graph.push(NodeKind::InputX);
        let sin = graph.push(NodeKind::Sin {
            a: Some(GraphPort::new(x)),
        });
        let one = graph.push(NodeKind::Constant(1.0));
        let add = graph.push(NodeKind::Add {
            a: Some(GraphPort::new(sin)),
            b: Some(GraphPort::new(one)),
        });
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(add)),
        });
        graph
    }

    #[test]
    fn generate_block_writes_sin_plus_one_into_sdf_channel() {
        let graph = sin_plus_one_graph();
        let generator = GraphGenerator::new(graph);

        let mut buffer = block(Vector3i::new(4, 2, 4));

        let origin = Vector3i::new(10, 0, 0);
        let _ = generator.generate_block(VoxelQueryData {
            buffer: &mut buffer,
            origin_in_voxels: origin,
            lod: 0,
        });

        // SDF value at (x=10, y=0, z=0) should be sin(10) + 1.
        let expected = (10.0f32).sin() + 1.0;
        let actual = buffer.get_voxel_f(0, 0, 0, ChannelId::Sdf.index());
        assert!(
            (actual - expected).abs() < 1e-4,
            "expected {expected}, got {actual}"
        );

        // And at (x=12, y=1, z=2).
        let expected2 = (12.0f32).sin() + 1.0;
        let actual2 = buffer.get_voxel_f(2, 1, 2, ChannelId::Sdf.index());
        assert!(
            (actual2 - expected2).abs() < 1e-4,
            "expected {expected2}, got {actual2}"
        );
    }

    #[test]
    fn generate_block_skips_silently_when_the_graph_has_no_output() {
        let mut graph = Graph::new();
        let _ = graph.push(NodeKind::InputX); // no OutputSdf
        let generator = GraphGenerator::new(graph);

        let mut buffer = block(Vector3i::new(2, 2, 2));

        let _ = generator.generate_block(VoxelQueryData {
            buffer: &mut buffer,
            origin_in_voxels: Vector3i::zero(),
            lod: 0,
        });

        // Buffer stays at the SDF default (SDF_FAR_OUTSIDE).
        assert_eq!(sdf(&buffer, 0, 0, 0), SDF_FAR_OUTSIDE);
    }

    fn x_graph() -> Graph {
        let mut graph = Graph::new();
        let x = graph.push(NodeKind::InputX);
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(x)),
        });
        graph
    }

    /// What the graph writes is the coordinate. Clipped by default, since
    /// every voxel is far in the air: clipping is off here.
    #[test]
    fn coordinate_scale_stretches_input_coordinates() {
        // X is scaled by 2.0: voxel (0,0,0) gets world X 10*2 = 20, and
        // (1,0,0) gets 11*2 = 22.
        let mut buffer = block(Vector3i::new(2, 1, 1));
        generate(
            &unclipped(x_graph()).with_coordinate_scale(2.0),
            &mut buffer,
            Vector3i::new(10, 0, 0),
            0,
        );
        assert_eq!(sdf(&buffer, 0, 0, 0), 20.0);
        assert_eq!(sdf(&buffer, 1, 0, 0), 22.0);
    }

    #[test]
    fn lod_stride_scales_local_coordinates_without_scaling_origin() {
        // At LOD 1 a voxel is 2 wide: world X 10, then 12.
        let mut buffer = block(Vector3i::new(2, 1, 1));
        generate(
            &unclipped(x_graph()),
            &mut buffer,
            Vector3i::new(10, 0, 0),
            1,
        );
        assert_eq!(sdf(&buffer, 0, 0, 0), 10.0);
        assert_eq!(sdf(&buffer, 1, 0, 0), 12.0);
    }

    #[test]
    fn generate_block_compresses_uniform_sdf_output() {
        let mut graph = Graph::new();
        let value = graph.push(NodeKind::Constant(2.0));
        graph.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(value)),
        });

        // Clipping off: the constant, compressed.
        let mut buffer = block(Vector3i::new(4, 4, 4));
        unclipped(graph.clone()).generate_block(VoxelQueryData {
            buffer: &mut buffer,
            origin_in_voxels: Vector3i::zero(),
            lod: 0,
        });
        assert_eq!(
            buffer.channel_compression(ChannelId::Sdf.index()),
            Compression::Uniform
        );
        assert!(buffer.is_uniform(ChannelId::Sdf.index()));
        assert_eq!(sdf(&buffer, 0, 0, 0), 2.0);

        // Clipping on: 2 is beyond the threshold, so the block is air.
        let mut buffer = block(Vector3i::new(4, 4, 4));
        let result = generate(
            &GraphGenerator::new(graph),
            &mut buffer,
            Vector3i::zero(),
            0,
        );
        assert!(buffer.is_uniform(ChannelId::Sdf.index()));
        assert_eq!(sdf(&buffer, 3, 2, 1), SDF_FAR_OUTSIDE);
        assert!(result.max_lod_hint);
    }

    #[test]
    fn used_channels_mask_follows_the_outputs() {
        let bit = |channel: ChannelId| 1u32 << channel.index();
        // A graph with no output writes nothing.
        assert_eq!(GraphGenerator::new(Graph::new()).used_channels_mask(), 0);
        assert_eq!(
            GraphGenerator::new(ground_graph(None, None, &[])).used_channels_mask(),
            bit(ChannelId::Sdf)
        );
        assert_eq!(
            GraphGenerator::new(ground_graph(Some(NodeKind::Constant(1.0)), None, &[]))
                .used_channels_mask(),
            bit(ChannelId::Sdf) | bit(ChannelId::Type)
        );
        // Weights, or a single texture: indices and weights in Mixel4.
        let single = GraphGenerator::new(ground_graph(None, Some(NodeKind::Constant(1.0)), &[]));
        let expected = bit(ChannelId::Sdf) | bit(ChannelId::Indices) | bit(ChannelId::Weights);
        assert_eq!(single.used_channels_mask(), expected);
        let weights =
            GraphGenerator::new(ground_graph(None, None, &[(2, NodeKind::Constant(1.0))]));
        assert_eq!(weights.used_channels_mask(), expected);
        // In Single mode, indices alone.
        let settings = Arc::new(GraphGeneratorSettings::new());
        settings.set_texture_mode(TextureMode::Single);
        let single = GraphGenerator::new(ground_graph(None, Some(NodeKind::Constant(1.0)), &[]))
            .with_settings(settings.clone());
        let without_weights = bit(ChannelId::Sdf) | bit(ChannelId::Indices);
        assert_eq!(single.used_channels_mask(), without_weights);
        let weights =
            GraphGenerator::new(ground_graph(None, None, &[(2, NodeKind::Constant(1.0))]))
                .with_settings(settings);
        assert_eq!(weights.used_channels_mask(), without_weights);
    }

    // -----------------------------------------------------------------------
    // The other outputs of a graph: the type, the single texture, the weights.
    // -----------------------------------------------------------------------

    /// A block with every channel a graph writes: the SDF in 32 bits, the
    /// others in 16.
    fn all_channels_block(size: Vector3i) -> VoxelBuffer {
        let mut buffer = VoxelBuffer::with_size(size);
        let mut format = VoxelFormat::new();
        format.depths[ChannelId::Sdf.index()] = ChannelDepth::Bit32;
        for channel in [ChannelId::Type, ChannelId::Indices, ChannelId::Weights] {
            format.depths[channel.index()] = ChannelDepth::Bit16;
        }
        format.configure_buffer(&mut buffer);
        buffer
    }

    fn raw(buffer: &VoxelBuffer, channel: ChannelId, x: i32, y: i32, z: i32) -> u64 {
        buffer.get_voxel(x, y, z, channel.index())
    }

    /// Ground at `y = 10`, with what feeds the type output, the single
    /// texture and the weight outputs by layer. `None` leaves an output out.
    fn ground_graph(
        kind: Option<NodeKind>,
        single_texture: Option<NodeKind>,
        weights: &[(u8, NodeKind)],
    ) -> Graph {
        let mut graph = plane_graph(10.0);
        if let Some(source) = kind {
            let node = graph.push(source);
            graph.push(NodeKind::OutputType {
                a: Some(GraphPort::new(node)),
            });
        }
        if let Some(source) = single_texture {
            let node = graph.push(source);
            graph.push(NodeKind::OutputSingleTexture {
                a: Some(GraphPort::new(node)),
            });
        }
        for (layer, source) in weights {
            let node = graph.push(source.clone());
            graph.push(NodeKind::OutputWeight {
                a: Some(GraphPort::new(node)),
                layer: *layer,
            });
        }
        graph
    }

    fn graph_with(
        kind: Option<NodeKind>,
        single: Option<NodeKind>,
        weights: &[(u8, f32)],
    ) -> Graph {
        let mut graph = plane_graph(10.0);
        if let Some(source) = kind {
            let node = graph.push(source);
            graph.push(NodeKind::OutputType {
                a: Some(GraphPort::new(node)),
            });
        }
        if let Some(source) = single {
            let node = graph.push(source);
            graph.push(NodeKind::OutputSingleTexture {
                a: Some(GraphPort::new(node)),
            });
        }
        for (layer, value) in weights {
            let node = graph.push(NodeKind::Constant(*value));
            graph.push(NodeKind::OutputWeight {
                a: Some(GraphPort::new(node)),
                layer: *layer,
            });
        }
        graph
    }

    /// A type output fills the Type channel where it is one value, and is
    /// sampled where it varies, even in a block the SDF fills as air. With
    /// one, a block is never final.
    #[test]
    fn a_type_output_fills_the_type_channel() {
        let generator = GraphGenerator::new(ground_graph(Some(NodeKind::Constant(2.7)), None, &[]));
        let mut buffer = all_channels_block(Vector3i::splat(8));
        let result = generate(&generator, &mut buffer, Vector3i::new(64, 32, 0), 0);
        assert!(buffer.is_uniform(ChannelId::Type.index()));
        assert_eq!(
            raw(&buffer, ChannelId::Type, 3, 3, 3),
            2,
            "cut off, not rounded"
        );
        assert_eq!(sdf(&buffer, 3, 3, 3), SDF_FAR_OUTSIDE);
        assert!(
            !result.max_lod_hint,
            "a type output can tell kinds of matter apart"
        );

        let generator = GraphGenerator::new(ground_graph(Some(NodeKind::InputX), None, &[]));
        let mut buffer = all_channels_block(Vector3i::splat(8));
        let result = generate(&generator, &mut buffer, Vector3i::new(10, 32, 0), 0);
        assert!(!buffer.is_uniform(ChannelId::Type.index()));
        for x in 0..8 {
            assert_eq!(raw(&buffer, ChannelId::Type, x, 4, 2), 10 + x as u64);
        }
        // The SDF of that block is still air alone.
        assert!(buffer.is_uniform(ChannelId::Sdf.index()));
        assert_eq!(sdf(&buffer, 0, 0, 0), SDF_FAR_OUTSIDE);
        assert!(!result.max_lod_hint);
    }

    /// A graph with a type output and no SDF output is valid, writes its
    /// type and leaves the SDF channel alone.
    #[test]
    fn a_type_output_alone_leaves_the_sdf_alone() {
        let mut graph = Graph::new();
        let x = graph.push(NodeKind::InputX);
        graph.push(NodeKind::OutputType {
            a: Some(GraphPort::new(x)),
        });
        let generator = GraphGenerator::new(graph);
        let mut buffer = all_channels_block(Vector3i::splat(4));
        let result = generate(&generator, &mut buffer, Vector3i::new(10, 0, 0), 0);
        assert_eq!(raw(&buffer, ChannelId::Type, 2, 3, 1), 12);
        assert!(buffer.is_uniform(ChannelId::Sdf.index()));
        assert_eq!(generator.used_channels_mask(), 1 << ChannelId::Type.index());
        assert!(!result.max_lod_hint);
    }

    /// A single texture is the index its value rounds to. In Mixel4 the index
    /// sits in the first slot with the whole weight; in Single mode alone.
    /// Where the SDF is air, it is skipped.
    #[test]
    fn a_single_texture_is_the_index_it_rounds_to() {
        use crate::storage::mixel4::{
            make_encoded_indices_for_single_texture, make_encoded_weights_for_single_texture,
        };
        let (indices, weights) = (ChannelId::Indices, ChannelId::Weights);
        let at = |buffer: &VoxelBuffer, x: i32| raw(buffer, indices, x, 3, 1);

        // One value: filled with the index it is cut off to.
        let generator = unclipped(ground_graph(None, Some(NodeKind::Constant(3.0)), &[]));
        let mut buffer = all_channels_block(Vector3i::splat(8));
        generate(&generator, &mut buffer, Vector3i::zero(), 0);
        assert!(buffer.is_uniform(indices.index()) && buffer.is_uniform(weights.index()));
        assert_eq!(
            at(&buffer, 0),
            u64::from(make_encoded_indices_for_single_texture(3))
        );
        assert_eq!(
            raw(&buffer, weights, 0, 0, 0),
            u64::from(make_encoded_weights_for_single_texture())
        );

        // Sampled: rounded, and kept to what a nibble can hold. Negative
        // values and ones past the last layer are cut off at the ends.
        let generator = unclipped(ground_graph(None, Some(NodeKind::InputX), &[]));
        let mut buffer = all_channels_block(Vector3i::splat(8));
        generate(&generator, &mut buffer, Vector3i::new(10, 0, 0), 0);
        assert_eq!(
            at(&buffer, 0),
            u64::from(make_encoded_indices_for_single_texture(10))
        );
        assert_eq!(
            at(&buffer, 5),
            u64::from(make_encoded_indices_for_single_texture(15))
        );
        assert!(
            buffer.is_uniform(weights.index()),
            "the whole weight, everywhere"
        );
        let mut buffer = all_channels_block(Vector3i::splat(8));
        generate(&generator, &mut buffer, Vector3i::new(-4, 0, 0), 0);
        for x in 0..4 {
            assert_eq!(
                at(&buffer, x),
                u64::from(make_encoded_indices_for_single_texture(0))
            );
        }
        assert_eq!(
            at(&buffer, 7),
            u64::from(make_encoded_indices_for_single_texture(3))
        );

        // Air: nothing to give a texture to. A block is air when the
        // clipping fills it so, which the high threshold turns off.
        let clipping = GraphGenerator::new(ground_graph(None, Some(NodeKind::InputX), &[]));
        let mut buffer = all_channels_block(Vector3i::splat(8));
        generate(&clipping, &mut buffer, Vector3i::new(10, 32, 0), 0);
        assert!(buffer.is_uniform(indices.index()));
        assert_eq!(sdf(&buffer, 0, 0, 0), SDF_FAR_OUTSIDE);

        // Single mode: one index of a byte. 300 is more than it holds.
        generator.settings().set_texture_mode(TextureMode::Single);
        let mut buffer = all_channels_block(Vector3i::splat(8));
        generate(&generator, &mut buffer, Vector3i::new(10, 0, 0), 0);
        assert_eq!(at(&buffer, 0), 10);
        assert_eq!(at(&buffer, 7), 17);
        let generator = unclipped(ground_graph(None, Some(NodeKind::Constant(300.0)), &[]));
        generator.settings().set_texture_mode(TextureMode::Single);
        let mut buffer = all_channels_block(Vector3i::splat(8));
        generate(&generator, &mut buffer, Vector3i::zero(), 0);
        assert_eq!(at(&buffer, 0), 255);
    }

    /// Weight outputs fill the four slots of a voxel. With fewer than four,
    /// the slots left take layers nothing writes. In Single mode, a voxel
    /// keeps the layer of its highest weight. Where the SDF is air, the
    /// weights are skipped; where it is matter alone, they are still written.
    #[test]
    fn weight_outputs_fill_the_slots_of_a_voxel() {
        use crate::storage::mixel4::{
            decode_indices_from_packed_u16, decode_weights_from_packed_u16,
        };
        let (indices, weights) = (ChannelId::Indices, ChannelId::Weights);
        let at = |buffer: &VoxelBuffer, channel: ChannelId, x: i32| raw(buffer, channel, x, 3, 1);

        // Layers 3 and 7, the second rising with x.
        fn weights_graph() -> Graph {
            let mut graph = plane_graph(10.0);
            let x = graph.push(NodeKind::InputX);
            let hundredth = graph.push(NodeKind::Constant(0.01));
            let rising = graph.push(NodeKind::Multiply {
                a: Some(GraphPort::new(x)),
                b: Some(GraphPort::new(hundredth)),
            });
            let full = graph.push(NodeKind::Constant(1.0));
            for (layer, source) in [(3, full), (7, rising)] {
                graph.push(NodeKind::OutputWeight {
                    a: Some(GraphPort::new(source)),
                    layer,
                });
            }
            graph
        }
        let generator = unclipped(weights_graph());
        let mut buffer = all_channels_block(Vector3i::splat(16));
        generate(&generator, &mut buffer, Vector3i::zero(), 0);
        // As upstream fills them: the two layers, then the spare ones after
        // as many as there are weight outputs.
        assert_eq!(
            at(&buffer, indices, 0),
            0x4273,
            "3, 7, and the spare layers 2 and 4"
        );
        assert_eq!(at(&buffer, indices, 15), 0x4273);
        assert_eq!(
            at(&buffer, weights, 0),
            0x000f,
            "the whole weight on layer 3"
        );
        // x = 15: a weight of 38, of which the first nibble, 2.
        assert_eq!(at(&buffer, weights, 15), 0x002f);
        assert_eq!(
            (
                decode_indices_from_packed_u16(at(&buffer, indices, 15) as u16),
                decode_weights_from_packed_u16(at(&buffer, weights, 15) as u16),
            ),
            ([3, 7, 2, 4], [240, 32, 0, 0])
        );

        // A block is air, or matter alone, when the clipping fills it so,
        // which the high threshold turns off. Matter alone: the SDF is one
        // value, and the weights are still written.
        let clipping = GraphGenerator::new(weights_graph());
        let mut buffer = all_channels_block(Vector3i::splat(16));
        let result = generate(&clipping, &mut buffer, Vector3i::new(0, -32, 0), 0);
        assert_eq!(sdf(&buffer, 0, 0, 0), SDF_FAR_INSIDE);
        assert!(result.max_lod_hint);
        assert_eq!(at(&buffer, indices, 15), 0x4273);
        assert_eq!(at(&buffer, weights, 15), 0x002f);
        // Air: skipped.
        let mut buffer = all_channels_block(Vector3i::splat(16));
        generate(&clipping, &mut buffer, Vector3i::new(0, 32, 0), 0);
        assert_eq!(sdf(&buffer, 0, 0, 0), SDF_FAR_OUTSIDE);
        assert!(buffer.is_uniform(indices.index()) && buffer.is_uniform(weights.index()));

        // Single mode: the highest weight.
        let single = unclipped(graph_with(None, None, &[(1, 0.2), (4, 0.5), (9, 0.3)]));
        single.settings().set_texture_mode(TextureMode::Single);
        let mut buffer = all_channels_block(Vector3i::splat(8));
        generate(&single, &mut buffer, Vector3i::zero(), 0);
        assert!(buffer.is_uniform(indices.index()));
        assert_eq!(at(&buffer, indices, 0), 4);
        assert!(
            buffer.is_uniform(weights.index()),
            "no weights in Single mode"
        );
        // Of equal weights, the first by layer.
        let tied = unclipped(graph_with(None, None, &[(4, 0.5), (1, 0.5)]));
        tied.settings().set_texture_mode(TextureMode::Single);
        let mut buffer = all_channels_block(Vector3i::splat(8));
        generate(&tied, &mut buffer, Vector3i::zero(), 0);
        assert_eq!(at(&buffer, indices, 0), 1);
    }

    /// With more than four weight outputs, a voxel keeps the first four above
    /// a fifth, and the slots left take layers of ones below it, at no
    /// weight.
    #[test]
    fn more_than_four_weights_keep_the_first_four_above_a_fifth() {
        let generator = unclipped(graph_with(
            None,
            None,
            &[(0, 0.1), (1, 0.6), (2, 0.1), (3, 0.1), (4, 0.05)],
        ));
        let mut buffer = all_channels_block(Vector3i::splat(4));
        generate(&generator, &mut buffer, Vector3i::zero(), 0);
        assert_eq!(
            raw(&buffer, ChannelId::Indices, 0, 0, 0),
            0x3201,
            "1, then 0, 2 and 3"
        );
        // 0.6 of 255 is 153, of which the first nibble, 9.
        assert_eq!(raw(&buffer, ChannelId::Weights, 0, 0, 0), 0x0009);
    }

    /// The texture mode is a setting like the others: one changed after the
    /// generator was built holds from the next block on.
    #[test]
    fn the_texture_mode_set_later_holds_for_the_next_block() {
        let generator = unclipped(ground_graph(None, Some(NodeKind::Constant(3.0)), &[]));
        let mut buffer = all_channels_block(Vector3i::splat(4));
        generate(&generator, &mut buffer, Vector3i::zero(), 0);
        assert_eq!(
            raw(&buffer, ChannelId::Indices, 0, 0, 0),
            0x6543,
            "3, then 15, 0 and 1"
        );
        generator.settings().set_texture_mode(TextureMode::Single);
        let mut buffer = all_channels_block(Vector3i::splat(4));
        generate(&generator, &mut buffer, Vector3i::zero(), 0);
        assert_eq!(raw(&buffer, ChannelId::Indices, 0, 0, 0), 3);
    }

    #[test]
    fn first_sdf_output_finds_the_output_node() {
        let graph = sin_plus_one_graph();
        let generator = GraphGenerator::new(graph);
        assert!(generator.first_sdf_output().is_some());

        let mut empty = Graph::new();
        empty.push(NodeKind::InputX);
        let empty_gen = GraphGenerator::new(empty);
        assert!(empty_gen.first_sdf_output().is_none());
    }

    /// `Send + Sync` is required by `VoxelGenerator` so the graph generator
    /// can live behind `Arc<dyn VoxelGenerator>`.
    #[test]
    fn graph_generator_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<GraphGenerator>();
        assert_send_sync::<GraphGeneratorSettings>();
    }

    #[test]
    fn compiled_path_xz_cache_produces_consistent_output_across_y_slices() {
        // A pure-XZ graph (InputX * InputZ) on a tall block exercises the
        // XZ-prefix cache: the first Y-slice runs the full graph, subsequent
        // slices reuse the cached prefix. The output must be identical on
        // every Y-slice (the graph has no Y-dependence).
        let mut g = crate::generators::graph::Graph::new();
        let x = g.push(NodeKind::InputX);
        let z = g.push(NodeKind::InputZ);
        let mul = g.push(NodeKind::Multiply {
            a: Some(GraphPort::new(x)),
            b: Some(GraphPort::new(z)),
        });
        g.push(NodeKind::OutputSdf {
            a: Some(GraphPort::new(mul)),
        });
        let gen = GraphGenerator::new(g);
        let mut buffer = block(Vector3i::new(2, 4, 2));
        generate(&gen, &mut buffer, Vector3i::new(1, 0, 1), 0);
        // Y=0 and Y=3 slices must match (XZ-only graph).
        let y0 = sdf(&buffer, 0, 0, 0);
        let y3 = sdf(&buffer, 0, 3, 0);
        assert!(
            (y0 - y3).abs() < 1e-5,
            "XZ-only graph should produce identical output on every Y-slice: y0={y0}, y3={y3}"
        );
    }

    #[test]
    fn compiled_path_matches_legacy_for_sin_plus_one() {
        // The sin(x)+1 canary graph through the compiled path must produce the
        // same SDF values as the existing golden test asserts. Uses Bit32 SDF
        // depth (matching the golden test) for full float precision.
        let gen = GraphGenerator::new(sin_plus_one_graph());
        let mut buffer = block(Vector3i::new(4, 2, 4));
        generate(&gen, &mut buffer, Vector3i::new(10, 0, 0), 0);
        let v00 = sdf(&buffer, 0, 0, 0);
        let v21 = sdf(&buffer, 2, 1, 2);
        assert!((v00 - (10.0f32.sin() + 1.0)).abs() < 1e-4, "v00={v00}");
        assert!((v21 - (12.0f32.sin() + 1.0)).abs() < 1e-4, "v21={v21}");
    }

    #[test]
    fn xz_caching_toggle_preserves_output() {
        // `with_xz_caching(false)` must produce the same SDF values as the
        // default (cached) path — it only forces full re-evaluation per
        // Y-slice. Uses a Y-mixed graph (sin(x) + y) so the XZ prefix and the
        // Y-dependent tail are both exercised. Clipping is off: every value
        // of the graph is far in the air.
        fn make_generator(xz_caching: bool) -> GraphGenerator {
            let mut g = Graph::new();
            let x = g.push(NodeKind::InputX);
            let sin = g.push(NodeKind::Sin {
                a: Some(GraphPort::new(x)),
            });
            let y = g.push(NodeKind::InputY);
            let add = g.push(NodeKind::Add {
                a: Some(GraphPort::new(sin)),
                b: Some(GraphPort::new(y)),
            });
            g.push(NodeKind::OutputSdf {
                a: Some(GraphPort::new(add)),
            });
            unclipped(g).with_xz_caching(xz_caching)
        }
        let sample = |xz_caching: bool| {
            let mut buffer = block(Vector3i::new(4, 4, 4));
            generate(
                &make_generator(xz_caching),
                &mut buffer,
                Vector3i::new(10, 20, 30),
                0,
            );
            (0..4).map(|i| sdf(&buffer, i, i, i)).collect::<Vec<_>>()
        };
        let cached = sample(true);
        let uncached = sample(false);
        assert_eq!(cached.len(), uncached.len());
        for (a, b) in cached.iter().zip(uncached.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "xz caching toggle changed output: {a} vs {b}"
            );
        }
        // Sanity: values actually vary along the diagonal.
        assert!(cached.iter().any(|v| (*v - cached[0]).abs() > 1e-4));
    }

    // -----------------------------------------------------------------------
    // Clipping: upstream's `sdf_clip_threshold`, `use_subdivision` and
    // `subdivision_size`.
    // -----------------------------------------------------------------------

    #[test]
    fn the_settings_start_at_upstreams_defaults() {
        let settings = GraphGeneratorSettings::new();
        assert_eq!(settings.sdf_clip_threshold(), 1.5);
        assert!(settings.use_subdivision());
        assert_eq!(settings.subdivision_size(), 16);
        assert!(settings.use_xz_caching());
        assert!(!settings.debug_block_clipping());
        // The generator of a graph starts a set of its own, with the same.
        let generator = GraphGenerator::new(Graph::new());
        assert_eq!(generator.settings().sdf_clip_threshold(), 1.5);
        assert!(generator.settings().use_subdivision());
        // A threshold below zero is zero, and one that is not a number
        // never clips. A size is stored as given.
        settings.set_sdf_clip_threshold(-3.0);
        assert_eq!(settings.sdf_clip_threshold(), 0.0);
        settings.set_sdf_clip_threshold(f32::NAN);
        assert_eq!(settings.sdf_clip_threshold(), f32::INFINITY);
        settings.set_subdivision_size(0);
        assert_eq!(settings.subdivision_size(), 0);
    }

    /// Ground at `y = 10`. A block entirely above it is air and one entirely
    /// below is matter: each one value, without a sample. A block the ground
    /// crosses is sampled.
    #[test]
    fn ground_is_clipped_away_from_its_surface() {
        let generator = GraphGenerator::new(plane_graph(10.0));
        let size = Vector3i::splat(16);

        // Entirely above: every voxel is at least 22 from the ground.
        let mut buffer = block(size);
        let result = generate(&generator, &mut buffer, Vector3i::new(64, 32, -16), 0);
        assert!(buffer.is_uniform(ChannelId::Sdf.index()));
        assert_eq!(sdf(&buffer, 0, 0, 0), SDF_FAR_OUTSIDE);
        assert_eq!(sdf(&buffer, 15, 15, 15), SDF_FAR_OUTSIDE);
        assert!(result.max_lod_hint);

        // Entirely below.
        let mut buffer = block(size);
        let result = generate(&generator, &mut buffer, Vector3i::new(0, -48, 0), 0);
        assert!(buffer.is_uniform(ChannelId::Sdf.index()));
        assert_eq!(sdf(&buffer, 7, 7, 7), SDF_FAR_INSIDE);
        assert!(result.max_lod_hint);

        // The block the ground crosses: `y - 10` at every voxel, and the
        // hint stays off.
        let mut buffer = block(size);
        let result = generate(&generator, &mut buffer, Vector3i::zero(), 0);
        assert!(!buffer.is_uniform(ChannelId::Sdf.index()));
        for y in [0, 9, 10, 15] {
            assert_eq!(sdf(&buffer, 3, y, 5), y as f32 - 10.0);
        }
        assert!(!result.max_lod_hint);
    }

    /// A high threshold turns clipping off: every block holds the SDF the
    /// graph gives, and none comes out final.
    #[test]
    fn a_high_threshold_gives_a_consistent_sdf() {
        let generator = unclipped(plane_graph(10.0));
        let mut buffer = block(Vector3i::splat(16));
        let result = generate(&generator, &mut buffer, Vector3i::new(64, 32, -16), 0);
        assert_eq!(sdf(&buffer, 0, 0, 0), 22.0);
        assert_eq!(sdf(&buffer, 15, 15, 15), 37.0);
        assert!(!result.max_lod_hint);

        let mut buffer = block(Vector3i::splat(16));
        let result = generate(&generator, &mut buffer, Vector3i::new(0, -48, 0), 0);
        assert_eq!(sdf(&buffer, 0, 0, 0), -58.0);
        assert!(!result.max_lod_hint);
    }

    /// The threshold grows with the LOD, since a voxel is wider there: what is
    /// clipped at LOD 0 is sampled at LOD 1 where its nearest voxel is within
    /// three of the ground.
    #[test]
    fn the_threshold_grows_with_the_lod() {
        let generator = GraphGenerator::new(plane_graph(10.0));
        // Voxels at y = 12 and 14: 2 and 4 from the ground.
        let mut buffer = block(Vector3i::splat(4));
        generate(&generator, &mut buffer, Vector3i::new(0, 12, 0), 1);
        assert_eq!(sdf(&buffer, 0, 0, 0), 2.0);
        assert_eq!(sdf(&buffer, 1, 1, 1), 4.0);
        // The same place at LOD 0: 2 is beyond 1.5, so the block is air.
        let mut buffer = block(Vector3i::splat(4));
        generate(&generator, &mut buffer, Vector3i::new(0, 12, 0), 0);
        assert_eq!(sdf(&buffer, 0, 0, 0), SDF_FAR_OUTSIDE);
    }

    /// In a block the ground crosses, the sections away from it are filled
    /// without a sample when the block is subdivided.
    #[test]
    fn subdivision_fills_the_far_sections_of_a_block_the_surface_crosses() {
        let size = Vector3i::splat(16);
        let generator = GraphGenerator::new(plane_graph(10.0));
        generator.settings().set_subdivision_size(4);
        let mut buffer = block(size);
        let result = generate(&generator, &mut buffer, Vector3i::zero(), 0);
        assert!(!result.max_lod_hint);
        for y in [0, 3, 7] {
            // The lower two layers of sections: matter.
            assert_eq!(sdf(&buffer, 2, y, 2), SDF_FAR_INSIDE, "y {y}");
        }
        for y in [12, 15] {
            // The top one: at least 2 from the ground, air.
            assert_eq!(sdf(&buffer, 2, y, 2), SDF_FAR_OUTSIDE, "y {y}");
        }
        // The layer the ground is in (8 to 12) is sampled.
        for y in 8..12 {
            assert_eq!(sdf(&buffer, 13, y, 6), y as f32 - 10.0);
        }

        // Subdivision off: the whole block is sampled.
        let generator = GraphGenerator::new(plane_graph(10.0));
        generator.settings().set_use_subdivision(false);
        let mut buffer = block(size);
        generate(&generator, &mut buffer, Vector3i::zero(), 0);
        for y in [0, 7, 12, 15] {
            assert_eq!(sdf(&buffer, 2, y, 2), y as f32 - 10.0, "y {y}");
        }
    }

    /// A block whose size is not a multiple of the subdivision size is not
    /// subdivided: each section must be the same size.
    #[test]
    fn a_block_that_does_not_divide_is_not_subdivided() {
        // 12 is not a multiple of 16, the default.
        let generator = GraphGenerator::new(plane_graph(10.0));
        assert_eq!(generator.settings().subdivision_size(), 16);
        let mut buffer = block(Vector3i::splat(12));
        generate(&generator, &mut buffer, Vector3i::zero(), 0);
        assert_eq!(sdf(&buffer, 0, 0, 0), -10.0);
        assert_eq!(sdf(&buffer, 0, 11, 0), 1.0);
        // 4 divides 12.
        generator.settings().set_subdivision_size(4);
        let mut buffer = block(Vector3i::splat(12));
        generate(&generator, &mut buffer, Vector3i::zero(), 0);
        assert_eq!(sdf(&buffer, 0, 2, 0), SDF_FAR_INSIDE);
        assert_eq!(sdf(&buffer, 0, 9, 0), -1.0);

        // 5 does not divide 12, and a size below one never subdivides: in
        // upstream a zero would be a division by zero. Each gives the whole
        // block, sampled.
        for size in [5, 0, -4] {
            generator.settings().set_subdivision_size(size);
            let mut buffer = block(Vector3i::splat(12));
            generate(&generator, &mut buffer, Vector3i::zero(), 0);
            assert_eq!(sdf(&buffer, 0, 2, 0), -8.0, "size {size}");
            assert_eq!(sdf(&buffer, 0, 9, 0), -1.0, "size {size}");
        }
    }

    /// A threshold of zero still clips: a section is beyond it when its whole
    /// range is on one side of the surface.
    #[test]
    fn a_zero_threshold_clips_what_is_on_one_side() {
        let generator = GraphGenerator::new(plane_graph(10.0));
        generator.settings().set_sdf_clip_threshold(0.0);
        // A block from the ground to two above it: 0 is not beyond 0, so the
        // block is sampled.
        let mut buffer = block(Vector3i::splat(4));
        let result = generate(&generator, &mut buffer, Vector3i::new(0, 10, 0), 0);
        assert_eq!(sdf(&buffer, 0, 0, 0), 0.0);
        assert_eq!(sdf(&buffer, 0, 3, 0), 3.0);
        assert!(!result.max_lod_hint);
        // One that starts right above.
        let mut buffer = block(Vector3i::splat(4));
        let result = generate(&generator, &mut buffer, Vector3i::new(0, 11, 0), 0);
        assert_eq!(sdf(&buffer, 0, 0, 0), SDF_FAR_OUTSIDE);
        assert!(result.max_lod_hint);
        // One that is not a number never clips.
        generator.settings().set_sdf_clip_threshold(f32::NAN);
        let mut buffer = block(Vector3i::splat(16));
        generate(&generator, &mut buffer, Vector3i::new(0, 32, 0), 0);
        assert_eq!(sdf(&buffer, 0, 0, 0), 22.0);
    }

    /// With `debug_block_clipping` on, a clipped block is filled the other way
    /// round, so that it shows where the clipping is.
    #[test]
    fn debug_block_clipping_fills_the_other_way_round() {
        let generator = GraphGenerator::new(plane_graph(10.0));
        generator.settings().set_debug_block_clipping(true);
        let mut buffer = block(Vector3i::splat(16));
        generate(&generator, &mut buffer, Vector3i::new(0, 32, 0), 0);
        assert_eq!(sdf(&buffer, 0, 0, 0), SDF_FAR_INSIDE);
        let mut buffer = block(Vector3i::splat(16));
        generate(&generator, &mut buffer, Vector3i::new(0, -32, 0), 0);
        assert_eq!(sdf(&buffer, 0, 0, 0), SDF_FAR_OUTSIDE);
    }

    /// A setting changed after the generator was built holds from the next
    /// block on, for every generator sharing it: a terrain keeps the generator
    /// it was given.
    #[test]
    fn a_setting_changed_later_holds_for_the_next_block() {
        let settings = Arc::new(GraphGeneratorSettings::new());
        let terrain_generator =
            GraphGenerator::new(plane_graph(10.0)).with_settings(settings.clone());
        let other_generator =
            GraphGenerator::new(plane_graph(10.0)).with_settings(settings.clone());

        let mut buffer = block(Vector3i::splat(16));
        generate(&terrain_generator, &mut buffer, Vector3i::new(0, 32, 0), 0);
        assert_eq!(sdf(&buffer, 0, 0, 0), SDF_FAR_OUTSIDE);

        settings.set_sdf_clip_threshold(NO_CLIPPING);
        let mut buffer = block(Vector3i::splat(16));
        generate(&terrain_generator, &mut buffer, Vector3i::new(0, 32, 0), 0);
        assert_eq!(sdf(&buffer, 0, 0, 0), 22.0);
        let mut buffer = block(Vector3i::splat(16));
        generate(&other_generator, &mut buffer, Vector3i::new(0, 32, 0), 0);
        assert_eq!(sdf(&buffer, 0, 0, 0), 22.0);

        // A generator of its own is not reached by it.
        let mut buffer = block(Vector3i::splat(16));
        generate(
            &GraphGenerator::new(plane_graph(10.0)),
            &mut buffer,
            Vector3i::new(0, 32, 0),
            0,
        );
        assert_eq!(sdf(&buffer, 0, 0, 0), SDF_FAR_OUTSIDE);
    }

    /// A block filled without sampling is entirely on the side it is filled
    /// as: sampled anyway, none of its voxels is within the threshold of the
    /// surface. And it is filled exactly when it comes out final.
    #[test]
    fn a_clipped_block_is_entirely_air_or_matter() {
        let sphere = |radius: f32| {
            let mut graph = Graph::new();
            let x = graph.push(NodeKind::InputX);
            let y = graph.push(NodeKind::InputY);
            let z = graph.push(NodeKind::InputZ);
            let r = graph.push(NodeKind::Constant(radius));
            let sphere = graph.push(NodeKind::SdfSphere {
                x: Some(GraphPort::new(x)),
                y: Some(GraphPort::new(y)),
                z: Some(GraphPort::new(z)),
                radius: Some(GraphPort::new(r)),
            });
            graph.push(NodeKind::OutputSdf {
                a: Some(GraphPort::new(sphere)),
            });
            graph
        };
        let shapes = [
            sphere(8.0),
            plane_graph(3.0),
            sphere(12.0),
            plane_graph(-7.0),
        ];
        for graph in &shapes {
            for subdivision in [false, true] {
                let clipped = GraphGenerator::new(graph.clone());
                clipped.settings().set_use_subdivision(subdivision);
                clipped.settings().set_subdivision_size(8);
                let sampled = unclipped(graph.clone());
                for lod in [0, 1] {
                    let stride = 1i32 << lod;
                    let reach = 32 >> lod;
                    for x in (-reach..reach).step_by(16) {
                        for y in (-reach..reach).step_by(16) {
                            for z in (-reach..reach).step_by(16) {
                                let origin = Vector3i::new(x, y, z);
                                let mut filled = block(Vector3i::splat(16));
                                let result = generate(&clipped, &mut filled, origin, lod);
                                let mut truth = block(Vector3i::splat(16));
                                generate(&sampled, &mut truth, origin, lod);
                                let uniform = filled.is_uniform(ChannelId::Sdf.index());
                                assert_eq!(
                                    uniform, result.max_lod_hint,
                                    "lod {lod}, subdivision {subdivision}, {origin:?}"
                                );
                                if !uniform {
                                    continue;
                                }
                                let value = sdf(&filled, 0, 0, 0);
                                assert!(
                                    (value - SDF_FAR_OUTSIDE).abs() < 1.0
                                        || (value - SDF_FAR_INSIDE).abs() < 1.0
                                );
                                for bx in 0..16 {
                                    for by in 0..16 {
                                        for bz in 0..16 {
                                            let truth = sdf(&truth, bx, by, bz);
                                            if value > 0.0 {
                                                assert!(
                                                    truth > 1.5 * stride as f32,
                                                    "lod {lod}, subdivision {subdivision}, {origin:?}: air holds {truth}"
                                                );
                                            } else {
                                                assert!(
                                                    truth < -1.5 * stride as f32,
                                                    "lod {lod}, subdivision {subdivision}, {origin:?}: matter holds {truth}"
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
