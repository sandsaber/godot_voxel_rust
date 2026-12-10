//! Encode, decode and blend voxel materials using 4 indices and 4 weights.
//!
//! Port of `storage/mixel4.h`. Each voxel stores four 4-bit material indices
//! packed in one `u16` channel and four 4-bit weights packed in another. The
//! weights are normalized to sum to 255 before lossy encoding.

use crate::math::funcs;

/// Number of material slots per voxel.
pub const MIXEL4_SIZE: usize = 4;

/// Decode packed weights. Each output is in `0..=240`; the low nibble of a
/// full 8-bit weight is not preserved. Matches `decode_weights_from_packed_u16`.
#[inline]
pub fn decode_weights_from_packed_u16(packed_weights: u16) -> [u8; MIXEL4_SIZE] {
    [
        ((packed_weights & 0x0f) << 4) as u8,
        (packed_weights & 0xf0) as u8,
        ((packed_weights >> 4) & 0xf0) as u8,
        ((packed_weights >> 8) & 0xf0) as u8,
    ]
}

/// Decode packed material indices. Matches `decode_indices_from_packed_u16`.
#[inline]
pub fn decode_indices_from_packed_u16(packed_indices: u16) -> [u8; MIXEL4_SIZE] {
    [
        (packed_indices & 0x0f) as u8,
        ((packed_indices >> 4) & 0x0f) as u8,
        ((packed_indices >> 8) & 0x0f) as u8,
        ((packed_indices >> 12) & 0x0f) as u8,
    ]
}

/// Pack four material indices. Matches `encode_indices_to_packed_u16`.
#[inline]
pub const fn encode_indices_to_packed_u16(a: u8, b: u8, c: u8, d: u8) -> u16 {
    ((a & 0xf) as u16)
        | (((b & 0xf) as u16) << 4)
        | (((c & 0xf) as u16) << 8)
        | (((d & 0xf) as u16) << 12)
}

/// Pack four `0..=255` weights into `0..=15` values. The low nibble of each
/// input is dropped. Matches `encode_weights_to_packed_u16_lossy`.
#[inline]
pub const fn encode_weights_to_packed_u16_lossy(a: u8, b: u8, c: u8, d: u8) -> u16 {
    ((a >> 4) as u16)
        | (((b >> 4) as u16) << 4)
        | (((c >> 4) as u16) << 8)
        | (((d >> 4) as u16) << 12)
}

fn normalize_weights_preserving(weights: &mut [f32; MIXEL4_SIZE], preserved_index: usize) {
    let others = match preserved_index {
        0 => [1, 2, 3],
        1 => [0, 2, 3],
        2 => [1, 0, 3],
        _ => [1, 2, 0],
    };
    let part_sum = weights[others[0]] + weights[others[1]] + weights[others[2]];
    // The preserved weight is assumed to be already clamped to [0, 1].
    let expected_part_sum = 1.0 - weights[preserved_index];
    if part_sum < 0.0001 {
        let share = expected_part_sum / 3.0;
        for index in others {
            weights[index] = share;
        }
    } else {
        let scale = expected_part_sum / part_sum;
        for index in others {
            weights[index] *= scale;
        }
    }
}

/// Blend one material into a voxel's packed indices and weights.
///
/// If `texture_index` is not already one of the four slots, it replaces the
/// slot with the lowest weight. Weights are only changed when the target weight
/// exceeds the current one, or when the slot was replaced. Matches
/// `blend_texture_packed_u16`. `target_weight` must be in `0.0..=1.0`.
pub fn blend_texture_packed_u16(
    texture_index: u8,
    target_weight: f32,
    encoded_indices: &mut u16,
    encoded_weights: &mut u16,
) {
    debug_assert!((0.0..=1.0).contains(&target_weight));
    debug_assert!(texture_index <= 0x0f);

    let mut indices = decode_indices_from_packed_u16(*encoded_indices);
    let weights = decode_weights_from_packed_u16(*encoded_weights);

    // Search if our texture index is already present
    let mut component_index = indices.iter().position(|index| *index == texture_index);

    let mut index_was_changed = false;
    if component_index.is_none() {
        // Our texture index is not present, we'll replace the lowest weight
        // Default to 0 in the hypothetic case where all weights are maxed
        let mut lowest_weight = u8::MAX;
        let mut lowest_index = 0;
        for (i, weight) in weights.iter().enumerate() {
            if *weight < lowest_weight {
                lowest_weight = *weight;
                lowest_index = i;
            }
        }
        component_index = Some(lowest_index);
        indices[lowest_index] = texture_index;
        index_was_changed = true;
    }
    let component_index = component_index.unwrap_or(0);

    let mut weights_f = [0.0f32; MIXEL4_SIZE];
    for i in 0..MIXEL4_SIZE {
        weights_f[i] = f32::from(weights[i]) / 255.0;
    }

    if weights_f[component_index] < target_weight || index_was_changed {
        weights_f[component_index] = target_weight;
        normalize_weights_preserving(&mut weights_f, component_index);
        let mut encoded = [0u8; MIXEL4_SIZE];
        for i in 0..MIXEL4_SIZE {
            encoded[i] = funcs::clamp(weights_f[i] * 255.0, 0.0, 255.0) as u8;
        }
        *encoded_indices =
            encode_indices_to_packed_u16(indices[0], indices[1], indices[2], indices[3]);
        *encoded_weights =
            encode_weights_to_packed_u16_lossy(encoded[0], encoded[1], encoded[2], encoded[3]);
    }
}

/// Packed weights giving full weight to the first slot.
/// Matches `make_encoded_weights_for_single_texture`.
#[inline]
pub const fn make_encoded_weights_for_single_texture() -> u16 {
    encode_weights_to_packed_u16_lossy(255, 0, 0, 0)
}

/// Packed indices exposing `index` in the first slot. The other slots get
/// distinct indices so their (zero) weights cannot override the first slot.
/// Matches `make_encoded_indices_for_single_texture`.
#[inline]
pub const fn make_encoded_indices_for_single_texture(index: u8) -> u16 {
    let index1 = (index.wrapping_add(1)) & 0xf;
    let index2 = (index.wrapping_add(2)) & 0xf;
    let index3 = (index.wrapping_add(3)) & 0xf;
    encode_indices_to_packed_u16(index, index1, index2, index3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indices_round_trip() {
        let packed = encode_indices_to_packed_u16(0, 1, 2, 3);
        assert_eq!(packed, 0x3210);
        assert_eq!(decode_indices_from_packed_u16(packed), [0, 1, 2, 3]);

        let packed = encode_indices_to_packed_u16(15, 9, 6, 2);
        assert_eq!(decode_indices_from_packed_u16(packed), [15, 9, 6, 2]);
    }

    #[test]
    fn weights_round_trip_lossy() {
        let packed = encode_weights_to_packed_u16_lossy(255, 0, 0, 0);
        assert_eq!(packed, 0x000f);
        assert_eq!(decode_weights_from_packed_u16(packed), [240, 0, 0, 0]);

        // The low nibble of each weight is dropped.
        let packed = encode_weights_to_packed_u16_lossy(0x12, 0x34, 0x56, 0x78);
        assert_eq!(
            decode_weights_from_packed_u16(packed),
            [0x10, 0x30, 0x50, 0x70]
        );
    }

    #[test]
    fn blend_replaces_lowest_weight_slot() {
        // Default indices 0,1,2,3 with full weight on slot 0.
        let mut indices = super::super::voxel_buffer::MIXEL4_DEFAULT_INDICES as u16;
        let mut weights = super::super::voxel_buffer::MIXEL4_DEFAULT_WEIGHTS as u16;

        // Texture 5 is absent: it takes the slot with the lowest weight.
        // Slots 1..3 all have weight 0, so the first of them (slot 1) is replaced.
        blend_texture_packed_u16(5, 0.5, &mut indices, &mut weights);

        assert_eq!(decode_indices_from_packed_u16(indices), [0, 5, 2, 3]);
        let decoded = decode_weights_from_packed_u16(weights);
        // Target weight is preserved, the remainder keeps its original
        // distribution (all of it was on slot 0).
        assert_eq!(decoded, [0x70, 0x70, 0, 0]);
    }

    #[test]
    fn blend_raises_existing_slot_weight() {
        let mut indices = encode_indices_to_packed_u16(1, 2, 3, 4);
        let mut weights = encode_weights_to_packed_u16_lossy(64, 64, 64, 64);

        blend_texture_packed_u16(3, 1.0, &mut indices, &mut weights);

        assert_eq!(decode_indices_from_packed_u16(indices), [1, 2, 3, 4]);
        assert_eq!(decode_weights_from_packed_u16(weights), [0, 0, 240, 0]);
    }

    #[test]
    fn blend_ignores_lower_target_weight() {
        let mut indices = encode_indices_to_packed_u16(1, 2, 3, 4);
        let mut weights = make_encoded_weights_for_single_texture();

        blend_texture_packed_u16(1, 0.25, &mut indices, &mut weights);

        assert_eq!(indices, encode_indices_to_packed_u16(1, 2, 3, 4));
        assert_eq!(weights, make_encoded_weights_for_single_texture());
    }

    #[test]
    fn single_texture_helpers_expose_index_in_first_slot() {
        assert_eq!(make_encoded_weights_for_single_texture(), 0x000f);
        assert_eq!(
            decode_indices_from_packed_u16(make_encoded_indices_for_single_texture(14)),
            [14, 15, 0, 1]
        );
    }
}
