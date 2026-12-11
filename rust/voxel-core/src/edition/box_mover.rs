//! Box-shaped character movement against voxels.
//!
//! Ports `terrain/fixed_lod/voxel_box_mover.cpp` (upstream 44ef4bf1): simple
//! move-and-slide logic that knows only axis-aligned voxel boxes, as in
//! Minecraft-style physics. [`BoxMover::get_motion`] answers "how far can this
//! box move" by sliding it against the collision boxes of the voxels around
//! it, one axis at a time, and by climbing small steps when asked to.
//!
//! This only works where a voxel has a box: blocky models (which can be
//! shorter than a voxel or have custom boxes) and cubes (a full unit box per
//! non-empty voxel). An SDF terrain has none to give.

use super::voxel_tool::VoxelToolAccess;
use crate::math::vector2::math as v2;
use crate::math::vector3::math as v3;
use crate::math::{Basis3f, Box2f, Transform3f, Vector2f, Vector3f, Vector3i};
use crate::meshers::blocky::Aabb;
use crate::storage::ChannelId;

/// What stands in the way of the moved box.
#[derive(Clone, Copy)]
pub enum CollisionSource<'a> {
    /// Blocky models: the collision boxes of each voxel's model, kept when
    /// the model's `box_collision_mask` shares a bit with the mover's.
    Blocky(&'a crate::meshers::blocky::BakedLibrary),
    /// Every voxel whose `channel` is not zero is a full unit cube.
    FullCubes { channel: usize },
}

/// Why a query could not run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoxMoverError {
    /// A position, size, motion or height is not finite.
    NonFiniteInput,
    /// The box, its motion and the step height reach over more voxels than
    /// one query may read.
    QueryTooLarge,
    /// The terrain's transform cannot be inverted.
    SingularTransform,
}

/// Most voxels one query reads. A character with its motion and step height
/// covers a few dozen; this leaves room for large vehicles while keeping a
/// runaway motion from reading the whole world.
pub const MAX_QUERY_VOXELS: i64 = 32 * 32 * 32;

/// Gap the mover keeps between the box and what it rests on, so the two never
/// interpenetrate by floating-point error.
const MARGIN: f32 = 0.001;

/// Slides a box through voxel collision boxes. Create one per character and
/// keep it between frames: it remembers the settings and whether the last
/// move climbed a step.
#[derive(Debug, Clone)]
pub struct BoxMover {
    collision_mask: u32,
    max_step_height: f32,
    step_climbing_enabled: bool,
    has_stepped_up: bool,
}

impl Default for BoxMover {
    fn default() -> Self {
        Self {
            collision_mask: u32::MAX,
            max_step_height: 0.5,
            step_climbing_enabled: false,
            has_stepped_up: false,
        }
    }
}

impl BoxMover {
    /// A mover that collides with everything and does not climb steps.
    pub fn new() -> Self {
        Self::default()
    }

    /// Bits a model's `box_collision_mask` must share with this one for the
    /// model to block the box.
    pub fn collision_mask(&self) -> u32 {
        self.collision_mask
    }

    pub fn set_collision_mask(&mut self, mask: u32) {
        self.collision_mask = mask;
    }

    /// Highest step the box climbs when step climbing is enabled.
    pub fn max_step_height(&self) -> f32 {
        self.max_step_height
    }

    pub fn set_max_step_height(&mut self, height: f32) {
        // A negative height has no meaning: there is no step to climb down.
        self.max_step_height = height.max(0.0);
    }

    /// Whether the box climbs steps up to [`Self::max_step_height`].
    pub fn is_step_climbing_enabled(&self) -> bool {
        self.step_climbing_enabled
    }

    pub fn set_step_climbing_enabled(&mut self, enabled: bool) {
        self.step_climbing_enabled = enabled;
    }

    /// Forget that the last move climbed, for a caller whose query could
    /// not run at all.
    pub fn forget_step(&mut self) {
        self.has_stepped_up = false;
    }

    /// Whether the last [`Self::get_motion`] climbed a step. The motion then
    /// points up too, so the box lands on top of the step.
    pub fn has_stepped_up(&self) -> bool {
        self.has_stepped_up
    }

    /// How far the world-space box `aabb` can move along `motion` before it
    /// hits terrain. The result is the part of `motion` that is free: the box
    /// slides along what blocks it. Both are in world space; `to_world` is the
    /// terrain's transform. A query that cannot run returns the reason.
    pub fn get_motion(
        &mut self,
        aabb: Aabb,
        motion: Vector3f,
        access: &mut dyn VoxelToolAccess,
        source: CollisionSource<'_>,
        to_world: &Transform3f,
    ) -> Result<Vector3f, BoxMoverError> {
        self.has_stepped_up = false;
        let local = to_local(to_world)?;
        let input_motion = local.basis.xform(motion);
        let box_start = transform_aabb(&local, aabb);
        if !is_finite(box_start)
            || !is_finite_vector(input_motion)
            || !self.max_step_height.is_finite()
        {
            return Err(BoxMoverError::NonFiniteInput);
        }

        // Gather a little higher than the motion reaches: climbing a step
        // must find the ceiling above it.
        let query = {
            let mut expanded = expand_with_vector(box_start, input_motion);
            if self.step_climbing_enabled {
                expanded.max.y += self.max_step_height.max(0.0);
            }
            expanded
        };
        let boxes = collect_boxes(access, source, query, self.collision_mask)?;

        let slided1 = slide(box_start, input_motion, &boxes);
        let mut final_motion = slided1;

        // A move that lost some of its horizontal motion may have met a step.
        // Try again from higher up, and keep that move when it gets the box
        // further.
        const EPSILON: f32 = 0.0001;
        const MOTION_DIFF_EPSILON: f32 = 0.005;
        let wanted_horizontal = Vector2f::new(input_motion.x, input_motion.z);
        let got_horizontal = Vector2f::new(slided1.x, slided1.z);
        if self.step_climbing_enabled
            && slided1.y.abs() < 0.001
            && v2::length_squared(wanted_horizontal) > 0.0001
            && v2::distance_squared(wanted_horizontal, got_horizontal)
                > MOTION_DIFF_EPSILON * MOTION_DIFF_EPSILON
        {
            let mut raised = box_start;
            {
                // As high as the step height and the ceiling allow.
                let top = box_start.max.y;
                let ceiling = rect_cast_up(
                    &boxes,
                    footprint(box_start),
                    top,
                    top + self.max_step_height,
                );
                let step = ceiling - top;
                raised = raised.translated(Vector3f::new(0.0, step, 0.0));
            }
            // Gravity the first attempt cancelled would bias the step height:
            // the box is supposed to be on the ground already.
            let retry_motion = Vector3f::new(input_motion.x, slided1.y, input_motion.z);
            let mut slided2 = slide(raised, retry_motion, &boxes);
            {
                // Come back down as far as it went up, or until it touches
                // ground.
                let step_height = raised.min.y - box_start.min.y;
                let slided_position = Vector3f::new(
                    raised.min.x + slided2.x,
                    raised.min.y + slided2.y,
                    raised.min.z + slided2.z,
                );
                let ground = rect_cast_down(
                    &boxes,
                    footprint(Aabb::new(
                        slided_position,
                        slided_position + (box_start.max - box_start.min),
                    )),
                    slided_position.y + EPSILON,
                    slided_position.y - step_height,
                );
                let effective_step = (ground + EPSILON - box_start.min.y).max(0.0);
                slided2.y += effective_step;
            }
            if v3::length_squared(slided2) > v3::length_squared(slided1) + EPSILON {
                final_motion = slided2;
                self.has_stepped_up = true;
            }
        }

        Ok(to_world.basis.xform(final_motion))
    }

    /// Whether the world-space box `aabb` overlaps any voxel collision box.
    /// Boxes that merely touch do not overlap. `to_world` is the terrain's
    /// transform.
    pub fn intersects(
        &self,
        aabb: Aabb,
        access: &mut dyn VoxelToolAccess,
        source: CollisionSource<'_>,
        to_world: &Transform3f,
    ) -> Result<bool, BoxMoverError> {
        let local = to_local(to_world)?;
        let box_start = transform_aabb(&local, aabb);
        if !is_finite(box_start) {
            return Err(BoxMoverError::NonFiniteInput);
        }
        let boxes = collect_boxes(access, source, box_start, self.collision_mask)?;
        Ok(boxes.iter().any(|other| box_start.intersects(other)))
    }
}

fn to_local(to_world: &Transform3f) -> Result<Transform3f, BoxMoverError> {
    to_world
        .inverse()
        .filter(|local| basis_is_finite(&local.basis) && is_finite_vector(local.origin))
        .ok_or(BoxMoverError::SingularTransform)
}

/// The smallest box holding the eight corners of `aabb` under `transform`.
fn transform_aabb(transform: &Transform3f, aabb: Aabb) -> Aabb {
    let mut out = Aabb::new(transform.xform(aabb.min), transform.xform(aabb.min));
    for corner in [
        Vector3f::new(aabb.max.x, aabb.min.y, aabb.min.z),
        Vector3f::new(aabb.min.x, aabb.max.y, aabb.min.z),
        Vector3f::new(aabb.min.x, aabb.min.y, aabb.max.z),
        Vector3f::new(aabb.min.x, aabb.max.y, aabb.max.z),
        Vector3f::new(aabb.max.x, aabb.min.y, aabb.max.z),
        Vector3f::new(aabb.max.x, aabb.max.y, aabb.min.z),
        aabb.max,
    ] {
        out = out.merged_with_point(transform.xform(corner));
    }
    out
}

fn is_finite_vector(v: Vector3f) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

fn is_finite(aabb: Aabb) -> bool {
    is_finite_vector(aabb.min) && is_finite_vector(aabb.max)
}

fn basis_is_finite(basis: &Basis3f) -> bool {
    basis.rows.iter().all(|row| is_finite_vector(*row))
}

/// The box's projection on the ground.
fn footprint(aabb: Aabb) -> Box2f {
    Box2f::from_min_max(
        Vector2f::new(aabb.min.x, aabb.min.z),
        Vector2f::new(aabb.max.x, aabb.max.z),
    )
}

/// The smallest box holding `aabb` and its position after `motion`.
fn expand_with_vector(mut aabb: Aabb, motion: Vector3f) -> Aabb {
    if motion.x > 0.0 {
        aabb.max.x += motion.x;
    } else if motion.x < 0.0 {
        aabb.min.x += motion.x;
    }
    if motion.y > 0.0 {
        aabb.max.y += motion.y;
    } else if motion.y < 0.0 {
        aabb.min.y += motion.y;
    }
    if motion.z > 0.0 {
        aabb.max.z += motion.z;
    } else if motion.z < 0.0 {
        aabb.min.z += motion.z;
    }
    aabb
}

fn corner(v: Vector3f, axis: usize) -> f32 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

/// How far the box can move along axis `axis` with `obstacle` in the way.
/// `j` and `k` name the other two axes: the obstacle only counts when the
/// two overlap on both, which keeps a box resting beside a wall free to move
/// along it.
fn axis_offset(
    obstacle: &Aabb,
    aabb: Aabb,
    mut motion: f32,
    axis: usize,
    j: usize,
    k: usize,
) -> f32 {
    if corner(obstacle.max, k) <= corner(aabb.min, k)
        || corner(obstacle.min, k) >= corner(aabb.max, k)
    {
        return motion;
    }
    if corner(obstacle.max, j) <= corner(aabb.min, j)
        || corner(obstacle.min, j) >= corner(aabb.max, j)
    {
        return motion;
    }
    // Moving towards the obstacle: stop a margin short of it.
    if motion > 0.0 && corner(aabb.max, axis) <= corner(obstacle.min, axis) {
        let offset = corner(obstacle.min, axis) - corner(aabb.max, axis) - MARGIN;
        if offset < motion {
            motion = offset;
        }
    }
    if motion < 0.0 && corner(aabb.min, axis) >= corner(obstacle.max, axis) {
        let offset = corner(obstacle.max, axis) - corner(aabb.min, axis) + MARGIN;
        if offset > motion {
            motion = offset;
        }
    }
    motion
}

/// Slide `aabb` along `motion` against `boxes`: vertically, then along X,
/// then along Z, each axis stopping at the first obstacle it would cross.
/// Moving one axis at a time cannot tunnel through what it meets, except for
/// very fast diagonal moves that jump past a thin obstacle.
fn slide(mut aabb: Aabb, mut motion: Vector3f, boxes: &[Aabb]) -> Vector3f {
    let query = expand_with_vector(aabb, motion);
    let colliding: Vec<Aabb> = boxes
        .iter()
        .filter(|other| query.intersects(other))
        .copied()
        .collect();
    if colliding.is_empty() {
        return motion;
    }
    for obstacle in &colliding {
        motion.y = axis_offset(obstacle, aabb, motion.y, 1, 0, 2);
    }
    aabb = aabb.translated(Vector3f::new(0.0, motion.y, 0.0));
    for obstacle in &colliding {
        motion.x = axis_offset(obstacle, aabb, motion.x, 0, 1, 2);
    }
    aabb = aabb.translated(Vector3f::new(motion.x, 0.0, 0.0));
    for obstacle in &colliding {
        motion.z = axis_offset(obstacle, aabb, motion.z, 2, 1, 0);
    }
    motion
}

/// The top of the highest box a rectangle falling from `from_y` would land
/// on, or `min_y` when it falls further than that.
fn rect_cast_down(boxes: &[Aabb], rect: Box2f, from_y: f32, min_y: f32) -> f32 {
    let mut hit_y = min_y;
    for aabb in boxes {
        if aabb.min.y > from_y || aabb.max.y > from_y || aabb.max.y + MARGIN < min_y {
            // Above the start, overlapping it, or too far below.
            continue;
        }
        if !rect.intersects(&footprint(*aabb)) {
            continue;
        }
        hit_y = hit_y.max(aabb.max.y + MARGIN);
    }
    hit_y
}

/// The bottom of the lowest box a rectangle rising from `from_y` would hit,
/// or `max_y` when nothing is that close.
fn rect_cast_up(boxes: &[Aabb], rect: Box2f, from_y: f32, max_y: f32) -> f32 {
    let mut hit_y = max_y;
    for aabb in boxes {
        if aabb.max.y < from_y || aabb.min.y < from_y || aabb.min.y - MARGIN > max_y {
            // Below the start, overlapping it, or too far above.
            continue;
        }
        if !rect.intersects(&footprint(*aabb)) {
            continue;
        }
        hit_y = hit_y.min(aabb.min.y - MARGIN);
    }
    hit_y
}

/// Every collision box a voxel under `query` carries, in voxel units.
fn collect_boxes(
    access: &mut dyn VoxelToolAccess,
    source: CollisionSource<'_>,
    query: Aabb,
    collision_mask: u32,
) -> Result<Vec<Aabb>, BoxMoverError> {
    if !is_finite(query) {
        return Err(BoxMoverError::NonFiniteInput);
    }
    let min = floor_to_int(query.min).ok_or(BoxMoverError::QueryTooLarge)?;
    let max = ceil_to_int(query.max).ok_or(BoxMoverError::QueryTooLarge)?;
    let extent = max - min;
    let volume = i64::from(extent.x.max(0))
        * i64::from(extent.y.max(0)).saturating_mul(i64::from(extent.z.max(0)));
    if volume > MAX_QUERY_VOXELS {
        return Err(BoxMoverError::QueryTooLarge);
    }

    let channel = match source {
        CollisionSource::Blocky(_) => ChannelId::Type.index(),
        CollisionSource::FullCubes { channel } => channel,
    };
    let mut boxes = Vec::new();
    for z in min.z..max.z {
        for y in min.y..max.y {
            for x in min.x..max.x {
                let value = access
                    .get_voxel(Vector3i::new(x, y, z), channel)
                    .unwrap_or(0);
                match source {
                    CollisionSource::Blocky(library) => {
                        let Some(model) = u32::try_from(value)
                            .ok()
                            .and_then(|value| library.models.get(value as usize))
                        else {
                            continue;
                        };
                        if model.box_collision_mask & collision_mask == 0 {
                            continue;
                        }
                        let offset = Vector3f::new(x as f32, y as f32, z as f32);
                        boxes.extend(
                            model
                                .box_collision_aabbs
                                .iter()
                                .map(|aabb| aabb.translated(offset)),
                        );
                    }
                    CollisionSource::FullCubes { .. } => {
                        if value != 0 {
                            let low = Vector3f::new(x as f32, y as f32, z as f32);
                            boxes.push(Aabb::new(low, low + Vector3f::splat(1.0)));
                        }
                    }
                }
            }
        }
    }
    Ok(boxes)
}

fn floor_to_int(v: Vector3f) -> Option<Vector3i> {
    Some(Vector3i::new(
        i32::try_from(v.x.floor() as i64).ok()?,
        i32::try_from(v.y.floor() as i64).ok()?,
        i32::try_from(v.z.floor() as i64).ok()?,
    ))
}

fn ceil_to_int(v: Vector3f) -> Option<Vector3i> {
    Some(Vector3i::new(
        i32::try_from(v.x.ceil() as i64).ok()?,
        i32::try_from(v.y.ceil() as i64).ok()?,
        i32::try_from(v.z.ceil() as i64).ok()?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edition::voxel_tool::BufferToolAccess;
    use crate::math::Box3i;
    use crate::meshers::blocky::{make_cube_model, BakedLibrary, BakedModel};
    use crate::storage::{ChannelDepth, ChannelId, VoxelBuffer};

    const TYPE: usize = 0;

    /// A 32³ buffer whose voxels of value `1` fill `solid`.
    fn ground(solid: Box3i) -> VoxelBuffer {
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(32));
        buffer.set_channel_depth(ChannelId::Type.index(), ChannelDepth::Bit16);
        buffer.clear_channel_f(TYPE, 0.0);
        for z in solid.position.z..solid.position.z + solid.size.z {
            for y in solid.position.y..solid.position.y + solid.size.y {
                for x in solid.position.x..solid.position.x + solid.size.x {
                    buffer.set_voxel(1, x, y, z, TYPE);
                }
            }
        }
        buffer
    }

    /// A library of one full cube (model 1) and one half-height cube
    /// (model 2), both colliding with mask bit 1.
    fn library() -> BakedLibrary {
        let mut library = BakedLibrary::default();
        let mut full = make_cube_model(crate::math::Color::WHITE, &[(0, 0); 6], (1, 1), 1.0);
        full.box_collision_mask = 1;
        full.box_collision_aabbs = vec![Aabb::new(Vector3f::zero(), Vector3f::splat(1.0))];
        let mut half = make_cube_model(crate::math::Color::WHITE, &[(0, 0); 6], (1, 1), 0.5);
        half.box_collision_mask = 1;
        half.box_collision_aabbs = vec![Aabb::new(Vector3f::zero(), Vector3f::new(1.0, 0.5, 1.0))];
        let blocked = BakedModel {
            box_collision_mask: 2,
            box_collision_aabbs: vec![Aabb::new(Vector3f::zero(), Vector3f::splat(1.0))],
            ..BakedModel::default()
        };
        library.models = vec![BakedModel::default(), full, half, blocked];
        library
    }

    fn run(
        buffer: &mut VoxelBuffer,
        aabb: Aabb,
        motion: Vector3f,
    ) -> Result<Vector3f, BoxMoverError> {
        let mut access = BufferToolAccess::new(buffer);
        BoxMover::new().get_motion(
            aabb,
            motion,
            &mut access,
            CollisionSource::Blocky(&library()),
            &Transform3f::identity(),
        )
    }

    fn box_at(x: f32, y: f32, z: f32) -> Aabb {
        // A character one voxel wide and two tall.
        Aabb::new(
            Vector3f::new(x, y, z),
            Vector3f::new(x + 1.0, y + 2.0, z + 1.0),
        )
    }

    fn close(actual: Vector3f, expected: Vector3f) -> bool {
        (actual.x - expected.x).abs() < 1e-4
            && (actual.y - expected.y).abs() < 1e-4
            && (actual.z - expected.z).abs() < 1e-4
    }

    #[test]
    fn a_free_move_is_returned_unchanged() {
        let mut buffer = ground(Box3i::new(Vector3i::splat(16), Vector3i::splat(4)));
        let motion = run(
            &mut buffer,
            box_at(2.0, 2.0, 2.0),
            Vector3f::new(0.3, -0.5, 0.1),
        )
        .unwrap();
        assert_eq!(motion, Vector3f::new(0.3, -0.5, 0.1));
    }

    #[test]
    fn falling_stops_a_margin_above_the_ground() {
        // Ground fills y < 8; the box hangs with its bottom at y = 8.3.
        let mut buffer = ground(Box3i::new(Vector3i::zero(), Vector3i::new(32, 8, 32)));
        let motion = run(
            &mut buffer,
            box_at(2.0, 8.3, 2.0),
            Vector3f::new(0.0, -1.0, 0.0),
        )
        .unwrap();
        assert!(
            close(motion, Vector3f::new(0.0, MARGIN - 0.3, 0.0)),
            "{motion:?}"
        );
    }

    #[test]
    fn a_wall_stops_the_box_and_lets_it_slide_along() {
        // A wall one voxel thick ahead, on flat ground.
        let mut buffer = ground(Box3i::new(Vector3i::zero(), Vector3i::new(32, 8, 32)));
        for z in 0..32 {
            for y in 8..12 {
                buffer.set_voxel(1, 5, y, z, TYPE);
            }
        }
        // The box stands on the ground and walks into the wall while moving sideways.
        let motion = run(
            &mut buffer,
            box_at(3.5, 8.0 + MARGIN, 2.0),
            Vector3f::new(1.0, -0.2, 0.4),
        )
        .unwrap();
        // X stops a margin short of the wall (x = 5): 5 - 4.5 - 0.001.
        assert!(
            close(motion, Vector3f::new(0.5 - MARGIN, 0.0, 0.4)),
            "{motion:?}"
        );
    }

    #[test]
    fn a_shorter_cube_leaves_the_upper_half_free() {
        // Half-height cubes (model 2) fill y = 8.
        let mut buffer = ground(Box3i::new(Vector3i::new(0, 8, 0), Vector3i::new(32, 1, 32)));
        for z in 0..32 {
            for x in 0..32 {
                buffer.set_voxel(2, x, 8, z, TYPE);
            }
        }
        // Falling onto them stops at their top, y = 8.5.
        let motion = run(
            &mut buffer,
            box_at(2.0, 9.2, 2.0),
            Vector3f::new(0.0, -1.0, 0.0),
        )
        .unwrap();
        assert!(
            close(motion, Vector3f::new(0.0, MARGIN - 0.7, 0.0)),
            "{motion:?}"
        );
    }

    #[test]
    fn a_model_outside_the_collision_mask_is_not_an_obstacle() {
        // Model 3 has a box but only matches mask bit 2.
        let mut buffer = ground(Box3i::new(Vector3i::new(0, 8, 0), Vector3i::new(32, 2, 32)));
        for z in 0..32 {
            for y in 8..10 {
                for x in 0..32 {
                    buffer.set_voxel(3, x, y, z, TYPE);
                }
            }
        }
        let mut access = BufferToolAccess::new(&mut buffer);
        // The default mask has every bit, so the box is stopped.
        let stopped = BoxMover::new()
            .get_motion(
                box_at(2.0, 10.5, 2.0),
                Vector3f::new(0.0, -1.0, 0.0),
                &mut access,
                CollisionSource::Blocky(&library()),
                &Transform3f::identity(),
            )
            .unwrap();
        assert!(stopped.y > -0.5, "{stopped:?}");
        let mut access = BufferToolAccess::new(&mut buffer);
        let mut mover = BoxMover::new();
        mover.set_collision_mask(1);
        let through = mover
            .get_motion(
                box_at(2.0, 10.5, 2.0),
                Vector3f::new(0.0, -1.0, 0.0),
                &mut access,
                CollisionSource::Blocky(&library()),
                &Transform3f::identity(),
            )
            .unwrap();
        assert_eq!(through, Vector3f::new(0.0, -1.0, 0.0));
    }

    #[test]
    fn full_cubes_use_the_channel_value() {
        // Cubes read their own channel: every non-zero voxel is a unit box.
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(32));
        let color = ChannelId::Color.index();
        buffer.set_channel_depth(color, ChannelDepth::Bit16);
        for z in 0..32 {
            for x in 0..32 {
                buffer.set_voxel(0x1234, x, 7, z, color);
            }
        }
        let mut access = BufferToolAccess::new(&mut buffer);
        let motion = BoxMover::new()
            .get_motion(
                box_at(2.0, 8.25, 2.0),
                Vector3f::new(0.0, -1.0, 0.0),
                &mut access,
                CollisionSource::FullCubes { channel: color },
                &Transform3f::identity(),
            )
            .unwrap();
        assert!(
            close(motion, Vector3f::new(0.0, MARGIN - 0.25, 0.0)),
            "{motion:?}"
        );
    }

    #[test]
    fn step_climbing_mounts_a_one_voxel_step() {
        // Flat ground with a one-voxel step ahead.
        let mut buffer = ground(Box3i::new(Vector3i::zero(), Vector3i::new(32, 8, 32)));
        for z in 0..32 {
            for x in 5..32 {
                buffer.set_voxel(1, x, 8, z, TYPE);
            }
        }
        let mut mover = BoxMover::new();
        mover.set_step_climbing_enabled(true);
        mover.set_max_step_height(1.0);
        let mut access = BufferToolAccess::new(&mut buffer);
        let motion = mover
            .get_motion(
                box_at(3.5, 8.0 + MARGIN, 2.0),
                Vector3f::new(1.0, 0.0, 0.0),
                &mut access,
                CollisionSource::Blocky(&library()),
                &Transform3f::identity(),
            )
            .unwrap();
        // Without climbing the box would stop at x = 5; it goes past it and up.
        assert!(motion.x > 0.6, "{motion:?}");
        assert!((motion.y - 1.0).abs() < 1e-3, "{motion:?}");
        assert!(mover.has_stepped_up());
    }

    #[test]
    fn step_climbing_is_off_by_default() {
        let mut buffer = ground(Box3i::new(Vector3i::zero(), Vector3i::new(32, 8, 32)));
        for z in 0..32 {
            for x in 5..32 {
                buffer.set_voxel(1, x, 8, z, TYPE);
            }
        }
        let mut access = BufferToolAccess::new(&mut buffer);
        let mut mover = BoxMover::new();
        let motion = mover
            .get_motion(
                box_at(3.5, 8.0 + MARGIN, 2.0),
                Vector3f::new(1.0, 0.0, 0.0),
                &mut access,
                CollisionSource::Blocky(&library()),
                &Transform3f::identity(),
            )
            .unwrap();
        assert!(
            close(motion, Vector3f::new(0.5 - MARGIN, 0.0, 0.0)),
            "{motion:?}"
        );
        assert!(!mover.has_stepped_up());
    }

    #[test]
    fn a_query_too_large_to_read_is_refused() {
        let mut buffer = ground(Box3i::new(Vector3i::zero(), Vector3i::new(4, 4, 4)));
        // Far and tall: more than one query may read.
        let error = run(
            &mut buffer,
            box_at(2.0, 2.0, 2.0),
            Vector3f::new(1000.0, 40.0, 40.0),
        );
        assert_eq!(error, Err(BoxMoverError::QueryTooLarge));
    }

    #[test]
    fn non_finite_motion_is_refused() {
        let mut buffer = ground(Box3i::new(Vector3i::zero(), Vector3i::new(4, 4, 4)));
        let error = run(
            &mut buffer,
            box_at(2.0, 2.0, 2.0),
            Vector3f::new(f32::NAN, 0.0, 0.0),
        );
        assert_eq!(error, Err(BoxMoverError::NonFiniteInput));
    }

    #[test]
    fn the_terrain_transform_places_the_query() {
        // Terrain shifted 100 units up: the same ground answers the same way.
        let mut buffer = ground(Box3i::new(Vector3i::zero(), Vector3i::new(32, 8, 32)));
        let to_world = Transform3f::new(Basis3f::identity(), Vector3f::new(0.0, 100.0, 0.0));
        let mut access = BufferToolAccess::new(&mut buffer);
        let motion = BoxMover::new()
            .get_motion(
                box_at(2.0, 108.3, 2.0),
                Vector3f::new(0.0, -1.0, 0.0),
                &mut access,
                CollisionSource::Blocky(&library()),
                &to_world,
            )
            .unwrap();
        assert!(
            close(motion, Vector3f::new(0.0, MARGIN - 0.3, 0.0)),
            "{motion:?}"
        );
    }

    #[test]
    fn intersects_reports_overlap_and_not_mere_contact() {
        let mut buffer = ground(Box3i::new(Vector3i::zero(), Vector3i::new(32, 8, 32)));
        let query = |aabb: Aabb, buffer: &mut VoxelBuffer| {
            let mut access = BufferToolAccess::new(buffer);
            BoxMover::new()
                .intersects(
                    aabb,
                    &mut access,
                    CollisionSource::Blocky(&library()),
                    &Transform3f::identity(),
                )
                .unwrap()
        };
        assert!(query(
            Aabb::new(Vector3f::new(1.0, 7.5, 1.0), Vector3f::splat(2.0)),
            &mut buffer
        ));
        // Resting exactly on the ground is not an overlap.
        assert!(!query(box_at(1.0, 8.0, 1.0), &mut buffer));
        assert!(!query(box_at(1.0, 20.0, 1.0), &mut buffer));
    }

    #[test]
    fn a_singular_transform_is_refused() {
        let mut buffer = ground(Box3i::new(Vector3i::zero(), Vector3i::new(4, 4, 4)));
        let flat = Transform3f::new(Basis3f::default().scaled(0.0), Vector3f::zero());
        let mut access = BufferToolAccess::new(&mut buffer);
        let error = BoxMover::new().get_motion(
            box_at(2.0, 2.0, 2.0),
            Vector3f::new(0.0, -1.0, 0.0),
            &mut access,
            CollisionSource::Blocky(&library()),
            &flat,
        );
        assert_eq!(error, Err(BoxMoverError::SingularTransform));
    }

    #[test]
    fn segment_intersection_matches_godot() {
        // Every case here was run against Godot 4.7's `AABB.intersects_segment`.
        let unit = Aabb::new(Vector3f::zero(), Vector3f::splat(1.0));
        let v = |x: f32, y: f32, z: f32| Vector3f::new(x, y, z);
        let (point, normal) = unit
            .intersects_segment(v(0.5, 3.0, 0.5), v(0.5, -1.0, 0.5))
            .unwrap();
        assert!(close(point, v(0.5, 1.0, 0.5)), "{point:?}");
        assert_eq!(normal, v(0.0, 1.0, 0.0));
        let (point, normal) = unit
            .intersects_segment(v(4.0, 0.25, 0.25), v(-4.0, 0.25, 0.25))
            .unwrap();
        assert!(close(point, v(1.0, 0.25, 0.25)), "{point:?}");
        assert_eq!(normal, v(1.0, 0.0, 0.0));
        let (point, _) = unit
            .intersects_segment(v(2.0, 2.0, 0.5), v(0.25, 0.25, 0.5))
            .unwrap();
        assert!(close(point, v(1.0, 1.0, 0.5)), "{point:?}");

        // Parallel to a pair of faces: between them (edges included) the
        // segment grazes the box, outside them it misses.
        assert!(unit
            .intersects_segment(v(-2.0, 0.5, 2.0), v(2.0, 0.5, 2.0))
            .is_none());
        assert!(unit
            .intersects_segment(v(-2.0, -0.0000001, 0.5), v(2.0, -0.0000001, 0.5))
            .is_none());
        assert!(unit
            .intersects_segment(v(-2.0, 1.0, 0.5), v(2.0, 1.0, 0.5))
            .is_some_and(|(point, _)| close(point, v(0.0, 1.0, 0.5))));
        assert!(unit
            .intersects_segment(v(-2.0, 0.0, 0.5), v(2.0, 0.0, 0.5))
            .is_some_and(|(point, _)| close(point, v(0.0, 0.0, 0.5))));

        // Starting inside reports the start; touching the box from outside
        // counts, stopping short of it does not.
        assert!(unit
            .intersects_segment(v(0.5, 0.5, 0.5), v(4.0, 0.5, 0.5))
            .is_some_and(|(point, _)| close(point, v(0.5, 0.5, 0.5))));
        assert!(unit
            .intersects_segment(v(2.0, 0.5, 0.5), v(1.0, 0.5, 0.5))
            .is_some_and(|(point, _)| close(point, v(1.0, 0.5, 0.5))));
        assert!(unit
            .intersects_segment(v(2.0, 0.5, 0.5), v(1.0000001, 0.5, 0.5))
            .is_none());
    }
}
