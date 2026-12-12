//! Which blocks get colliders when their item limits them to a distance from
//! a viewer. Ports the decisions of `VoxelInstancer::process_collision_distances`;
//! the nodes are the binding's.
//!
//! An item gives its instances colliders at every distance with a negative
//! `collision_distance`, and with a positive one only near a viewer, so a
//! forest can be seen far away and collided with only where it matters. The
//! distance is judged from a block's box, not instance by instance: colliders
//! come and go per block.

use crate::math::Vector3f;

/// How much further than an item's collision distance a block keeps the
/// colliders it got, so one at the threshold does not flip them every frame.
pub const COLLISION_DISTANCE_HYSTERESIS: f32 = 1.05;

/// Whether the colliders of a block should be on. `distance_squared` is the
/// squared distance from the nearest viewer to the box of the block, and
/// `active` whether its colliders are on already.
pub fn colliders_wanted(distance_squared: f32, collision_distance: f32, active: bool) -> bool {
    if collision_distance < 0.0 {
        // No limit.
        return true;
    }
    if collision_distance == 0.0 {
        // Neither "always" nor near: none.
        return false;
    }
    let limit = if active {
        collision_distance * COLLISION_DISTANCE_HYSTERESIS
    } else {
        collision_distance
    };
    distance_squared < limit * limit
}

/// The squared distance from `point` to the closest point of the block at
/// `origin`, `size` voxels a side. Zero from inside.
pub fn distance_squared_to_block(origin: Vector3f, size: f32, point: Vector3f) -> f32 {
    let mut total = 0.0;
    for (start, value) in [
        (origin.x, point.x),
        (origin.y, point.y),
        (origin.z, point.z),
    ] {
        let end = start + size;
        let gap = if value < start {
            start - value
        } else if value > end {
            value - end
        } else {
            0.0
        };
        total += gap * gap;
    }
    total
}

/// An item's collider policy, from its `collision_distance`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ColliderRange {
    /// At every distance (a negative one).
    Always,
    /// Never (zero: neither "always" nor near).
    Never,
    /// Within this distance of a viewer.
    Within(f32),
}

/// What an item's collision distance asks of its colliders. A distance that
/// is not finite gets none.
pub fn collider_range(collision_distance: f32) -> ColliderRange {
    if !collision_distance.is_finite() {
        ColliderRange::Never
    } else if collision_distance < 0.0 {
        ColliderRange::Always
    } else if collision_distance == 0.0 {
        ColliderRange::Never
    } else {
        ColliderRange::Within(collision_distance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_negative_distance_gets_colliders_everywhere_and_zero_none() {
        for (distance, active) in [(-1.0, false), (-1.0, true), (-1e9, false)] {
            assert!(colliders_wanted(1e30, distance, active));
        }
        for (distance, active) in [(0.0, false), (0.0, true)] {
            assert!(!colliders_wanted(0.0, distance, active));
        }
    }

    #[test]
    fn colliders_come_at_the_distance_and_go_a_little_beyond() {
        let distance = 100.0;
        // Far: none.
        assert!(!colliders_wanted(150.0_f32.powi(2), distance, false));
        // Just beyond: none.
        assert!(!colliders_wanted(100.01_f32.powi(2), distance, false));
        // At the distance: on.
        assert!(colliders_wanted(99.99_f32.powi(2), distance, false));
        assert!(colliders_wanted(0.0, distance, false));
        // On already: they stay to 5% beyond, so the threshold is not crossed
        // back and forth.
        assert!(colliders_wanted(100.01_f32.powi(2), distance, true));
        assert!(colliders_wanted(104.99_f32.powi(2), distance, true));
        assert!(!colliders_wanted(105.01_f32.powi(2), distance, true));
        // Coming back in takes the full way to the distance.
        assert!(!colliders_wanted(102.0_f32.powi(2), distance, false));
    }

    #[test]
    fn a_non_finite_distance_gets_no_colliders() {
        // NaN compares false either way: not "everywhere", but none.
        assert!(!colliders_wanted(0.0, f32::NAN, false));
        assert_eq!(collider_range(f32::NAN), ColliderRange::Never);
        assert_eq!(collider_range(f32::INFINITY), ColliderRange::Never);
        assert_eq!(collider_range(-1.0), ColliderRange::Always);
        assert_eq!(collider_range(0.0), ColliderRange::Never);
        assert_eq!(collider_range(40.0), ColliderRange::Within(40.0));
    }

    #[test]
    fn the_distance_is_to_the_box_of_the_block() {
        let origin = Vector3f::new(16.0, 0.0, -32.0);
        // From inside: zero.
        assert_eq!(
            distance_squared_to_block(origin, 16.0, Vector3f::new(20.0, 7.0, -30.0)),
            0.0
        );
        // From over a corner: 9, 9 and 8 away.
        assert_eq!(
            distance_squared_to_block(origin, 16.0, Vector3f::new(7.0, 25.0, -40.0)),
            226.0
        );
        // From beside a face: only the one axis counts.
        assert_eq!(
            distance_squared_to_block(origin, 16.0, Vector3f::new(20.0, -4.0, -30.0)),
            16.0
        );
        assert_eq!(
            distance_squared_to_block(origin, 16.0, Vector3f::new(20.0, 0.0, 0.0)),
            256.0
        );
    }
}
