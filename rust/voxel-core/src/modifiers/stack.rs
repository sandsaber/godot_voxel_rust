//! Voxel modifiers: shapes blended into terrain after generation.
//!
//! Port of the engine-agnostic half of `modifiers/voxel_modifier*.{h,cpp}`.
//! A modifier covers a box of the terrain and blends the signed distance of
//! a shape (a sphere, or a mesh baked with [`MeshSdf`]) into the SDF of the
//! voxels generated there, with a smooth union or subtraction. A
//! [`ModifierStack`] applies them in order, and [`ModifierGenerator`] wraps a
//! generator so that every block it produces comes out modified. Blocks that
//! carry hand edits are not regenerated, so edits override modifiers.

use crate::edition::mesh_sdf::MeshSdf;
use crate::generators::base::{GenResult, VoxelGenerator, VoxelQueryData};
use crate::math::sdf;
use crate::math::vector3::math as v3;
use crate::math::{Transform3f, Vector3f, Vector3i};
use crate::storage::voxel_buffer::SDF_FAR_OUTSIDE;
use crate::storage::{ChannelId, VoxelBuffer};
use std::sync::{Arc, RwLock};

/// Per-voxel context passed to [`VoxelModifier::apply`].
pub struct ModifierContext<'a> {
    pub sdf: &'a mut [f32],
    pub positions: &'a [Vector3f],
}

/// SDF blend operation. Matches C++ `VoxelModifierSdf::Operation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdfOperation {
    /// Smooth union: `min(a, b)` with optional smoothing.
    Add,
    /// Smooth subtract: `max(a, -b)` with optional smoothing.
    Subtract,
}

/// A shape blended into generated terrain. Positions are in voxels.
pub trait VoxelModifier: Send + Sync {
    /// Opposite corners of the box the modifier can change.
    fn aabb(&self) -> (Vector3f, Vector3f);

    /// Blend the shape into the SDF values at `ctx.positions`.
    fn apply(&self, ctx: &mut ModifierContext<'_>);
}

/// A sphere. Its center is the position of the modifier node, in voxels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphereModifier {
    pub center: Vector3f,
    pub radius: f32,
    pub operation: SdfOperation,
    pub smoothness: f32,
}

impl VoxelModifier for SphereModifier {
    fn aabb(&self) -> (Vector3f, Vector3f) {
        // A quarter more than the radius, and the whole smoothing range:
        // a smooth blend reaches further than the shape.
        let extent = self.radius * 1.25 + self.smoothness;
        (
            self.center - Vector3f::splat(extent),
            self.center + Vector3f::splat(extent),
        )
    }

    fn apply(&self, ctx: &mut ModifierContext<'_>) {
        for (value, position) in ctx.sdf.iter_mut().zip(ctx.positions) {
            let shape = sdf::sdf_sphere(*position, self.center, self.radius);
            *value = sdf_blend(*value, shape, self.operation, self.smoothness);
        }
    }
}

/// A mesh baked into a signed distance field and placed in the terrain.
/// Port of `VoxelModifierMesh`.
#[derive(Debug, Clone)]
pub struct MeshModifier {
    pub mesh_sdf: Arc<MeshSdf>,
    /// Mesh space to voxels.
    pub model_to_world: Transform3f,
    world_to_model: Transform3f,
    /// The brush surface is where the mesh's distance equals this. A
    /// positive value makes the shape thicker.
    pub isolevel: f32,
    /// Largest scale of `model_to_world`: a bigger model has bigger
    /// distances.
    size_scale: f32,
    pub operation: SdfOperation,
    pub smoothness: f32,
}

impl MeshModifier {
    /// `model_to_world` must be invertible for the mesh to be found; a
    /// singular one places it nowhere.
    pub fn new(
        mesh_sdf: Arc<MeshSdf>,
        model_to_world: Transform3f,
        isolevel: f32,
        operation: SdfOperation,
        smoothness: f32,
    ) -> Self {
        let world_to_model = model_to_world.inverse().unwrap_or_else(|| Transform3f {
            // Nowhere maps to the mesh: every position samples outside.
            origin: Vector3f::splat(f32::NAN),
            ..Transform3f::identity()
        });
        let scale = model_to_world.basis.get_scale_abs();
        Self {
            mesh_sdf,
            model_to_world,
            world_to_model,
            isolevel,
            size_scale: scale.x.max(scale.y).max(scale.z),
            operation,
            smoothness,
        }
    }

    /// Signed distance of the placed mesh at `pos`, cut at the isolevel.
    /// Past the bake area the shape is far away.
    pub fn shape(&self, pos: Vector3f) -> f32 {
        match self.mesh_sdf.sample_inside(self.world_to_model.xform(pos)) {
            Some(distance) => distance * self.size_scale - self.isolevel,
            None => SDF_FAR_OUTSIDE,
        }
    }
}

impl MeshModifier {
    #[cfg(test)]
    fn apply_to_block_for_test(&self, voxels: &mut VoxelBuffer, origin: Vector3i) {
        let stack = ModifierStack {
            modifiers: vec![Arc::new(self.clone())],
        };
        stack.apply_to_block(voxels, origin, 0);
    }
}

impl VoxelModifier for MeshModifier {
    fn aabb(&self) -> (Vector3f, Vector3f) {
        let (min, max) = self.mesh_sdf.aabb();
        let mut lo = self.model_to_world.xform(min);
        let mut hi = lo;
        for x in [min.x, max.x] {
            for y in [min.y, max.y] {
                for z in [min.z, max.z] {
                    let corner = self.model_to_world.xform(Vector3f::new(x, y, z));
                    lo = v3::min(lo, corner);
                    hi = v3::max(hi, corner);
                }
            }
        }
        (lo, hi)
    }

    fn apply(&self, ctx: &mut ModifierContext<'_>) {
        for (value, position) in ctx.sdf.iter_mut().zip(ctx.positions) {
            let shape = self.shape(*position);
            *value = sdf_blend(*value, shape, self.operation, self.smoothness);
        }
    }
}

/// An ordered list of modifiers, applied in sequence.
#[derive(Default)]
pub struct ModifierStack {
    modifiers: Vec<Arc<dyn VoxelModifier>>,
}

impl ModifierStack {
    pub fn new() -> Self {
        Self::default()
    }

    /// Voxel indices of the block along each axis whose positions
    /// `origin + index * stride` fall inside `min..max`, as exclusive ranges.
    /// `None` when no voxel does.
    fn voxel_range(
        min: Vector3f,
        max: Vector3f,
        origin: Vector3i,
        stride: f32,
        size: Vector3i,
    ) -> Option<[std::ops::Range<i32>; 3]> {
        // The first position at or after the low corner, and one past the
        // last one at or before the high corner.
        let axis = |low: f32, high: f32, origin: i32, points: i32| -> std::ops::Range<i32> {
            let first = ((low - origin as f32) / stride).floor() as i32;
            let end = ((high - origin as f32) / stride).ceil() as i32;
            first.max(0)..end.min(points)
        };
        let ranges = [
            axis(min.x, max.x, origin.x, size.x),
            axis(min.y, max.y, origin.y, size.y),
            axis(min.z, max.z, origin.z, size.z),
        ];
        (!ranges.iter().any(|range| range.is_empty())).then_some(ranges)
    }

    pub fn add(&mut self, modifier: Box<dyn VoxelModifier>) {
        self.modifiers.push(modifier.into());
    }

    /// A stack holding `modifiers`, applied in that order.
    pub fn with_modifiers(modifiers: Vec<Arc<dyn VoxelModifier>>) -> Self {
        Self { modifiers }
    }

    pub fn len(&self) -> usize {
        self.modifiers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modifiers.is_empty()
    }

    /// Apply all modifiers in sequence to the given SDF slice + positions.
    pub fn apply(&self, sdf: &mut [f32], positions: &[Vector3f]) {
        for modifier in &self.modifiers {
            modifier.apply(&mut ModifierContext { sdf, positions });
        }
    }

    /// Blend every modifier into the SDF channel of `voxels`, a block whose
    /// first voxel is at `origin_in_voxels` and whose voxels are
    /// `1 << lod` voxels wide. Only the voxels inside a modifier's box are
    /// touched, so the rest keeps its exact encoding. Returns how many
    /// voxels changed.
    pub fn apply_to_block(
        &self,
        voxels: &mut VoxelBuffer,
        origin_in_voxels: Vector3i,
        lod: u32,
    ) -> usize {
        if self.modifiers.is_empty() {
            return 0;
        }
        let channel = ChannelId::Sdf.index();
        let size = voxels.size();
        // Voxel positions grow as powers of two; a larger `lod` has none left in range.
        let stride = (1i32 << lod.min(30)) as f32;
        let origin = [
            origin_in_voxels.x as f32,
            origin_in_voxels.y as f32,
            origin_in_voxels.z as f32,
        ];
        let mut area_sdf: Vec<f32> = Vec::new();
        let mut area_positions: Vec<Vector3f> = Vec::new();
        let mut written = 0;
        for modifier in &self.modifiers {
            let (min, max) = modifier.aabb();
            let Some([rx, ry, rz]) = Self::voxel_range(min, max, origin_in_voxels, stride, size)
            else {
                continue;
            };
            let was_uniform = voxels.is_uniform(channel);
            area_sdf.clear();
            area_positions.clear();
            for z in rz.clone() {
                for y in ry.clone() {
                    for x in rx.clone() {
                        area_sdf.push(voxels.get_voxel_f(x, y, z, channel));
                        area_positions.push(Vector3f::new(
                            origin[0] + x as f32 * stride,
                            origin[1] + y as f32 * stride,
                            origin[2] + z as f32 * stride,
                        ));
                    }
                }
            }
            modifier.apply(&mut ModifierContext {
                sdf: &mut area_sdf,
                positions: &area_positions,
            });
            // A modifier that changes nothing must not even decompress the
            // channel: only differing values go back.
            let mut value = area_sdf.iter();
            let mut changed = false;
            for z in rz {
                for y in ry.clone() {
                    for x in rx.clone() {
                        let Some(&after) = value.next() else {
                            break;
                        };
                        let before = voxels.get_voxel_f(x, y, z, channel);
                        if after.is_finite() && after != before {
                            voxels.set_voxel_f(after, x, y, z, channel);
                            changed = true;
                            written += 1;
                        }
                    }
                }
            }
            if changed && was_uniform {
                voxels.compress_uniform_channels();
            }
        }
        written
    }
}

/// Modifiers shared between the threads that generate blocks and the thread
/// that changes them.
#[derive(Clone, Default)]
pub struct SharedModifierStack {
    stack: Arc<RwLock<ModifierStack>>,
}

impl SharedModifierStack {
    pub fn new() -> Self {
        Self::default()
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, ModifierStack> {
        self.stack
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, ModifierStack> {
        self.stack
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Add `modifier` after the existing ones.
    pub fn push(&self, modifier: Arc<dyn VoxelModifier>) {
        self.write().modifiers.push(modifier);
    }

    /// Replace the stack entry that is `previous` (the same allocation) with
    /// `replacement`. Returns whether it was there.
    pub fn replace(
        &self,
        previous: &Arc<dyn VoxelModifier>,
        replacement: Arc<dyn VoxelModifier>,
    ) -> bool {
        let mut stack = self.write();
        let Some(index) = stack
            .modifiers
            .iter()
            .position(|entry| Arc::ptr_eq(entry, previous))
        else {
            return false;
        };
        stack.modifiers[index] = replacement;
        true
    }

    /// Remove the stack entry that is `modifier` (the same allocation).
    /// Returns whether it was there.
    pub fn remove(&self, modifier: &Arc<dyn VoxelModifier>) -> bool {
        let mut stack = self.write();
        let Some(index) = stack
            .modifiers
            .iter()
            .position(|entry| Arc::ptr_eq(entry, modifier))
        else {
            return false;
        };
        stack.modifiers.remove(index);
        true
    }

    pub fn len(&self) -> usize {
        self.read().len()
    }

    pub fn is_empty(&self) -> bool {
        self.read().is_empty()
    }

    /// The box of every modifier (voxels, exclusive end), in stack order.
    pub fn aabbs(&self) -> Vec<(Vector3f, Vector3f)> {
        self.read().modifiers.iter().map(|m| m.aabb()).collect()
    }

    /// Boxes of every modifier that intersects `area` (voxels, exclusive
    /// end), as a caller needs to know which blocks to regenerate.
    pub fn intersecting_aabbs(&self, area: (Vector3f, Vector3f)) -> Vec<(Vector3f, Vector3f)> {
        self.read()
            .modifiers
            .iter()
            .map(|modifier| modifier.aabb())
            .filter(|&(min, max)| {
                min.x < area.1.x
                    && max.x > area.0.x
                    && min.y < area.1.y
                    && max.y > area.0.y
                    && min.z < area.1.z
                    && max.z > area.0.z
            })
            .collect()
    }

    /// [`ModifierStack::apply_to_block`] with the modifiers present now.
    /// Returns how many voxels changed.
    pub fn apply_to_block(
        &self,
        voxels: &mut VoxelBuffer,
        origin_in_voxels: Vector3i,
        lod: u32,
    ) -> usize {
        // A snapshot: the modifiers are not locked while they run.
        let modifiers = self.read().modifiers.clone();
        ModifierStack { modifiers }.apply_to_block(voxels, origin_in_voxels, lod)
    }
}

/// A generator whose blocks come out with the modifiers of a stack applied.
pub struct ModifierGenerator {
    generator: Arc<dyn VoxelGenerator>,
    modifiers: SharedModifierStack,
}

impl ModifierGenerator {
    pub fn new(generator: Arc<dyn VoxelGenerator>, modifiers: SharedModifierStack) -> Self {
        Self {
            generator,
            modifiers,
        }
    }
}

impl VoxelGenerator for ModifierGenerator {
    fn generate_block(&self, input: VoxelQueryData<'_>) -> GenResult {
        let VoxelQueryData {
            buffer,
            origin_in_voxels,
            lod,
        } = input;
        let result = self.generator.generate_block(VoxelQueryData {
            buffer: &mut *buffer,
            origin_in_voxels,
            lod,
        });
        self.modifiers.apply_to_block(buffer, origin_in_voxels, lod);
        result
    }

    fn used_channels_mask(&self) -> u32 {
        self.generator.used_channels_mask()
    }
}

/// Smooth SDF blending. Matches `util/math/sdf.h` smooth_union / smooth_subtract.
/// Public so binding layers blend with the exact same math as the core
/// modifier stack instead of re-implementing it.
pub fn sdf_blend(existing: f32, shape: f32, op: SdfOperation, smoothness: f32) -> f32 {
    if smoothness <= 0.0 {
        // Hard blend (no smoothing).
        return match op {
            SdfOperation::Add => existing.min(shape),
            SdfOperation::Subtract => existing.max(-shape),
        };
    }
    match op {
        SdfOperation::Add => sdf::sdf_smooth_union(existing, shape, smoothness),
        SdfOperation::Subtract => sdf::sdf_smooth_subtract(existing, shape, smoothness),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edition::mesh_sdf::{bake_mesh_sdf, MeshGeometry, MeshSdfBakeSettings};
    use crate::storage::ChannelDepth;

    fn block(size: i32, value: f32) -> VoxelBuffer {
        let mut voxels = VoxelBuffer::with_size(Vector3i::splat(size));
        let channel = ChannelId::Sdf.index();
        voxels.set_channel_depth(channel, ChannelDepth::Bit32);
        voxels.clear_channel_f(channel, value);
        voxels
    }

    fn sdf_at(voxels: &VoxelBuffer, x: i32, y: i32, z: i32) -> f32 {
        voxels.get_voxel_f(x, y, z, ChannelId::Sdf.index())
    }

    fn sphere(center: Vector3f, radius: f32, operation: SdfOperation) -> SphereModifier {
        SphereModifier {
            center,
            radius,
            operation,
            smoothness: 0.0,
        }
    }

    fn apply_sphere(
        voxels: &mut VoxelBuffer,
        origin: Vector3i,
        lod: u32,
        modifier: SphereModifier,
    ) {
        let stack = ModifierStack {
            modifiers: vec![Arc::new(modifier)],
        };
        stack.apply_to_block(voxels, origin, lod);
    }

    #[test]
    fn sphere_modifier_add_creates_solid() {
        let modifier = sphere(Vector3f::new(5.0, 5.0, 5.0), 3.0, SdfOperation::Add);
        // Start fully outside (air).
        let mut sdf = [100.0f32; 3];
        let positions = [
            Vector3f::new(5.0, 5.0, 5.0),    // center: inside sphere
            Vector3f::new(10.0, 10.0, 10.0), // far outside
            Vector3f::new(6.0, 5.0, 5.0),    // just inside
        ];
        modifier.apply(&mut ModifierContext {
            sdf: &mut sdf,
            positions: &positions,
        });
        assert!(sdf[0] < 0.0, "center should be solid: {}", sdf[0]);
        // Far point should remain air.
        assert!(sdf[1] > 0.0, "far point should be air: {}", sdf[1]);
        assert!(sdf[2] < 0.0, "just inside should be solid: {}", sdf[2]);
    }

    #[test]
    fn sphere_modifier_subtract_carves_hole() {
        let modifier = sphere(Vector3f::zero(), 5.0, SdfOperation::Subtract);
        // Start fully inside (solid).
        let mut sdf = [-100.0f32; 1];
        let positions = [Vector3f::zero()];
        modifier.apply(&mut ModifierContext {
            sdf: &mut sdf,
            positions: &positions,
        });
        assert!(sdf[0] > 0.0, "center should be carved: {}", sdf[0]);
    }

    #[test]
    fn modifier_stack_applies_in_order() {
        let mut stack = ModifierStack::new();
        stack.add(Box::new(sphere(Vector3f::zero(), 10.0, SdfOperation::Add)));
        stack.add(Box::new(sphere(
            Vector3f::zero(),
            3.0,
            SdfOperation::Subtract,
        )));
        let mut sdf = [100.0];
        let positions = [Vector3f::zero()];
        stack.apply(&mut sdf, &positions);
        // First add makes it solid, then subtract carves the center.
        assert!(
            sdf[0] > 0.0,
            "should be carved after add+subtract: {}",
            sdf[0]
        );
        assert_eq!(stack.len(), 2);
        assert!(!stack.is_empty());
    }

    #[test]
    fn smooth_union_matches_hard_at_zero_smoothness() {
        let a = -2.0;
        let b = 3.0;
        assert_eq!(sdf_blend(a, b, SdfOperation::Add, 0.0), a.min(b));
        assert_eq!(sdf_blend(a, b, SdfOperation::Subtract, 0.0), a.max(-b));
    }

    #[test]
    fn sphere_modifier_box_includes_the_smoothing_range() {
        let mut modifier = sphere(Vector3f::new(1.0, 2.0, 3.0), 4.0, SdfOperation::Add);
        modifier.smoothness = 2.0;
        let (min, max) = modifier.aabb();
        // A quarter more than the radius, and the whole smoothing range.
        assert_eq!(min, Vector3f::new(-6.0, -5.0, -4.0));
        assert_eq!(max, Vector3f::new(8.0, 9.0, 10.0));
    }

    #[test]
    fn block_application_touches_only_the_modifier_box() {
        let mut voxels = block(16, 100.0);
        let before = voxels.copy_to_owned();
        apply_sphere(
            &mut voxels,
            Vector3i::zero(),
            0,
            sphere(Vector3f::splat(8.0), 2.0, SdfOperation::Add),
        );
        assert!(
            (sdf_at(&voxels, 8, 8, 8) + 2.0).abs() < 1e-5,
            "center is inside"
        );
        assert!(
            (sdf_at(&voxels, 10, 8, 8)).abs() < 1e-4,
            "rim is the surface"
        );
        // Outside the modifier's box nothing differs, not by rounding.
        for z in 0..16 {
            for y in 0..16 {
                for x in 0..16 {
                    let inside_box =
                        (4..=12).contains(&x) && (4..=12).contains(&y) && (4..=12).contains(&z);
                    if !inside_box {
                        assert_eq!(
                            voxels.get_voxel(x, y, z, ChannelId::Sdf.index()),
                            before.get_voxel(x, y, z, ChannelId::Sdf.index()),
                            "voxel ({x}, {y}, {z}) is outside the modifier box"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn block_application_scales_positions_with_lod() {
        // At LOD 1 every voxel is two wide: index 8 is at world 16 - 16 = 0.
        let mut voxels = block(16, 100.0);
        apply_sphere(
            &mut voxels,
            Vector3i::new(-16, 0, 0),
            1,
            sphere(Vector3f::new(0.0, 16.0, 16.0), 2.0, SdfOperation::Add),
        );
        assert!(
            (sdf_at(&voxels, 8, 8, 8) + 2.0).abs() < 1e-5,
            "LOD 1 position"
        );
        assert_eq!(sdf_at(&voxels, 0, 0, 0), 100.0, "outside the sphere");
        // The same index at LOD 0 is another world position: not carved.
        let mut voxels = block(16, 100.0);
        apply_sphere(
            &mut voxels,
            Vector3i::new(-16, 0, 0),
            0,
            sphere(Vector3f::new(0.0, 16.0, 16.0), 2.0, SdfOperation::Add),
        );
        assert_eq!(sdf_at(&voxels, 8, 8, 8), 100.0);
    }

    #[test]
    fn a_modifier_that_changes_nothing_leaves_the_block_compressed() {
        // Adding a sphere to solid ground changes no value.
        let mut voxels = block(16, -100.0);
        assert!(voxels.is_uniform(ChannelId::Sdf.index()));
        apply_sphere(
            &mut voxels,
            Vector3i::zero(),
            0,
            sphere(Vector3f::splat(8.0), 3.0, SdfOperation::Add),
        );
        assert!(voxels.is_uniform(ChannelId::Sdf.index()), "still uniform");
        assert_eq!(sdf_at(&voxels, 8, 8, 8), -100.0);
        // One that changes a value decompresses, and compresses again if the
        // result is constant.
        apply_sphere(
            &mut voxels,
            Vector3i::zero(),
            0,
            sphere(Vector3f::splat(8.0), 3.0, SdfOperation::Add),
        );
        assert_eq!(sdf_at(&voxels, 0, 0, 0), -100.0);
    }

    /// Tetrahedron of "radius" `r` around `center`, wound like a Godot mesh.
    fn tetrahedron(center: Vector3f, r: f32) -> MeshGeometry {
        let offsets = [
            Vector3f::new(r, 0.0, 0.0),
            Vector3f::new(0.0, r, 0.0),
            Vector3f::new(0.0, 0.0, r),
            Vector3f::new(-r, -r, -r),
        ];
        let vertices: Vec<Vector3f> = offsets.iter().map(|offset| center + *offset).collect();
        let mut indices = Vec::new();
        for [a, b, c] in [[0usize, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]] {
            // Godot's front-face normal, like the bake uses.
            let normal = v3::cross(vertices[a] - vertices[c], vertices[a] - vertices[b]);
            let facing = v3::dot(
                normal,
                (vertices[a] + vertices[b] + vertices[c]) / 3.0 - center,
            );
            if facing >= 0.0 {
                indices.extend_from_slice(&[a, b, c]);
            } else {
                indices.extend_from_slice(&[a, c, b]);
            }
        }
        MeshGeometry {
            vertices,
            indices: indices.iter().map(|&index| index as u32).collect(),
        }
    }

    fn baked_tetrahedron(r: f32) -> Arc<MeshSdf> {
        Arc::new(
            bake_mesh_sdf(
                &tetrahedron(Vector3f::zero(), r),
                MeshSdfBakeSettings {
                    cell_count: 16,
                    margin_ratio: 0.5,
                    boundary_sign_fix_enabled: false,
                    ..MeshSdfBakeSettings::default()
                },
            )
            .expect("tetrahedron bakes"),
        )
    }

    #[test]
    fn mesh_modifier_blends_the_placed_baked_shape() {
        let baked = baked_tetrahedron(2.0);
        // A solid block around the origin, with the mesh carved out of it.
        let mut voxels = block(16, -100.0);
        let carve = MeshModifier::new(
            Arc::clone(&baked),
            Transform3f::identity(),
            0.0,
            SdfOperation::Subtract,
            0.0,
        );
        carve.apply_to_block_for_test(&mut voxels, Vector3i::splat(-8));
        assert!(sdf_at(&voxels, 8, 8, 8) > 0.5, "center is carved");
        assert_eq!(
            sdf_at(&voxels, 1, 1, 1),
            -100.0,
            "past the bake area nothing changes"
        );

        // Placed by a transform: moved, and twice as large.
        let mut placed = MeshModifier::new(
            Arc::clone(&baked),
            Transform3f::new(
                crate::math::Basis3f::identity(),
                Vector3f::new(4.0, 0.0, 0.0),
            ),
            0.0,
            SdfOperation::Subtract,
            0.0,
        );
        let mut voxels = block(16, -100.0);
        placed.apply_to_block_for_test(&mut voxels, Vector3i::splat(-8));
        assert!(
            sdf_at(&voxels, 12, 8, 8) > 0.5,
            "carved where the transform puts it"
        );
        assert!(
            sdf_at(&voxels, 8, 8, 8) < 0.0,
            "not carved at the old place"
        );

        let (min, max) = placed.aabb();
        assert!(
            min.x >= 0.0 && max.x <= 12.0,
            "box follows the transform: {min:?}..{max:?}"
        );
        // The isolevel thickens the shape: the center goes deeper.
        placed.isolevel = 1.0;
        let mut thick = block(16, -100.0);
        placed.apply_to_block_for_test(&mut thick, Vector3i::splat(-8));
        assert!(sdf_at(&thick, 12, 8, 8) > sdf_at(&voxels, 12, 8, 8));
    }

    #[test]
    fn modifier_generator_applies_the_stack_after_generation() {
        struct Solid;
        impl VoxelGenerator for Solid {
            fn generate_block(&self, input: VoxelQueryData<'_>) -> GenResult {
                input.buffer.clear_channel_f(ChannelId::Sdf.index(), -100.0);
                GenResult::default()
            }
        }
        let stack = SharedModifierStack::new();
        let modifier: Arc<dyn VoxelModifier> =
            Arc::new(sphere(Vector3f::zero(), 3.0, SdfOperation::Subtract));
        stack.push(Arc::clone(&modifier));
        let generator = ModifierGenerator::new(Arc::new(Solid), stack.clone());
        let mut voxels = VoxelBuffer::with_size(Vector3i::splat(16));
        voxels.set_channel_depth(ChannelId::Sdf.index(), ChannelDepth::Bit32);
        generator.generate_block(VoxelQueryData {
            buffer: &mut voxels,
            origin_in_voxels: Vector3i::splat(-8),
            lod: 0,
        });
        assert!(sdf_at(&voxels, 8, 8, 8) > 0.0, "carved by the modifier");
        assert_eq!(sdf_at(&voxels, 0, 0, 0), -100.0);
        assert_eq!(generator.used_channels_mask(), 1 << ChannelId::Sdf.index());
        // Single queries see the modifier too.
        let carved = generator.generate_single(Vector3i::zero(), ChannelId::Sdf.index());
        assert!(carved.as_real() > 0.0);
        // Removing it restores the plain generator.
        assert!(stack.remove(&modifier) && stack.is_empty());
        generator.generate_block(VoxelQueryData {
            buffer: &mut voxels,
            origin_in_voxels: Vector3i::splat(-8),
            lod: 0,
        });
        assert_eq!(sdf_at(&voxels, 8, 8, 8), -100.0);
    }

    #[test]
    fn shared_stack_edits_by_identity() {
        let stack = SharedModifierStack::new();
        let first: Arc<dyn VoxelModifier> =
            Arc::new(sphere(Vector3f::zero(), 1.0, SdfOperation::Add));
        let second: Arc<dyn VoxelModifier> =
            Arc::new(sphere(Vector3f::zero(), 2.0, SdfOperation::Add));
        let third: Arc<dyn VoxelModifier> =
            Arc::new(sphere(Vector3f::zero(), 3.0, SdfOperation::Add));
        stack.push(Arc::clone(&first));
        stack.push(Arc::clone(&second));
        assert_eq!(stack.len(), 2);
        assert!(!stack.replace(&third, Arc::clone(&third)));
        assert!(stack.replace(&first, Arc::clone(&third)));
        assert!(!stack.remove(&first));
        assert!(stack.remove(&third));
        assert_eq!(stack.len(), 1);
        assert!(!stack.remove(&third));
        assert!(stack.remove(&second));
        assert!(stack.is_empty());
    }
}
