//! Voxel-to-image conversions for engine texture and debug bridges.
//!
//! Ports the pixel layout of `storage/voxel_buffer_gd.cpp`'
//! `sdf_to_3d_texture_data_zxy` and `debug_print_sdf_y_slice`. The core only
//! produces raw pixel bytes; a host engine wraps them in its image type.

use super::depth::ChannelDepth;
use super::voxel_buffer::{ChannelId, Compression, VoxelBuffer};
use crate::math::{funcs, Vector3i};

/// Error text of an unsupported conversion, as upstream reports it.
pub const UNSUPPORTED_CHANNEL_DEPTH: &str = "Channel depth not supported.";

/// SDF channel as one 8-bit unsigned slice per Z level, in ZXY layout: slice
/// `z` has width `size.y` and height `size.x`, and pixel `(y, x)` holds
/// `(s16 + 32768) >> 8`. Sampling it in a shader needs
/// `(texel * 2.0 - 1.0) * scale`.
///
/// Only 16-bit channels are supported, like upstream. Returns
/// [`UNSUPPORTED_CHANNEL_DEPTH`] otherwise.
pub fn sdf_to_unorm8_slices_zxy(buffer: &VoxelBuffer) -> Result<Vec<Vec<u8>>, &'static str> {
    let channel = ChannelId::Sdf.index();
    if buffer.channel_depth(channel) != ChannelDepth::Bit16 {
        return Err(UNSUPPORTED_CHANNEL_DEPTH);
    }
    let size = buffer.size();
    let (width, height) = (size.y as usize, size.x as usize);
    let area = width * height;
    let depth = size.z as usize;
    let s16_to_u8 = |value: i16| ((i32::from(value) + 32768) >> 8) as u8;

    if buffer.channel_compression(channel) == Compression::Uniform {
        let raw = buffer.get_voxel(0, 0, 0, channel) as u16 as i16;
        let fill = s16_to_u8(raw);
        return Ok(vec![vec![fill; area]; depth]);
    }

    let data: &[i16] = bytemuck::cast_slice(buffer.channel_bytes(channel));
    debug_assert_eq!(data.len(), area * depth);
    let mut slices = Vec::with_capacity(depth);
    for z in 0..depth {
        let slice = &data[z * area..z * area + area];
        slices.push(slice.iter().map(|&value| s16_to_u8(value)).collect());
    }
    Ok(slices)
}

/// One RGB8 debug image of the SDF channel at height `y`: width `size.x`,
/// height `size.z`. Negative values shade towards blue, positive ones
/// towards orange, in proportion to `scale * sdf` clipped to `0.0..=1.0`.
/// Returns an empty vector when `y` is out of range.
pub fn sdf_y_slice_rgb8(buffer: &VoxelBuffer, scale: f32, y: i32) -> Vec<u8> {
    let size = buffer.size();
    if y < 0 || y >= size.y {
        return Vec::new();
    }
    let channel = ChannelId::Sdf.index();
    let negative = [0.5f32, 0.5, 1.0];
    let positive = [1.0f32, 0.6, 0.1];
    let mut pixels = Vec::with_capacity((size.x * size.z * 3).max(0) as usize);
    for z in 0..size.z {
        for x in 0..size.x {
            let sd = scale * buffer.get_voxel_f(x, y, z, channel);
            let (nega, posi) = (funcs::clamp(-sd, 0.0, 1.0), funcs::clamp(sd, 0.0, 1.0));
            for axis in 0..3 {
                let value = negative[axis] * nega + positive[axis] * posi;
                pixels.push((funcs::clamp(value, 0.0, 1.0) * 255.0 + 0.5) as u8);
            }
        }
    }
    pixels
}

/// Dimensions `(width, height)` of the image [`sdf_y_slice_rgb8`] builds for
/// `buffer`.
pub fn sdf_y_slice_size(buffer: &VoxelBuffer) -> Vector3i {
    let size = buffer.size();
    Vector3i::new(size.x, size.z, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sdf16(size: i32) -> VoxelBuffer {
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(size));
        buffer.set_channel_depth(ChannelId::Sdf.index(), ChannelDepth::Bit16);
        buffer
    }

    #[test]
    fn uniform_channel_fills_every_slice_with_one_value() {
        // 16-bit SDF values are snorm: 0 is the midpoint.
        let mut buffer = sdf16(4);
        buffer.clear_channel_f(ChannelId::Sdf.index(), 0.0);
        let slices = sdf_to_unorm8_slices_zxy(&buffer).unwrap();
        assert_eq!(slices.len(), 4);
        assert!(slices.iter().all(|slice| slice.len() == 16));
        // YX layout of a 4³ buffer: width = size.y, height = size.x.
        let expected = ((i32::from(buffer.get_voxel(0, 0, 0, ChannelId::Sdf.index()) as u16 as i16)
            + 32768)
            >> 8) as u8;
        assert!(slices
            .iter()
            .all(|slice| slice.iter().all(|&p| p == expected)));
    }

    #[test]
    fn non_uniform_slices_follow_the_zxy_layout() {
        // size = (2, 3, 2): x in 0..2, y in 0..3, z in 0..2.
        let mut buffer = VoxelBuffer::with_size(Vector3i::new(2, 3, 2));
        let channel = ChannelId::Sdf.index();
        buffer.set_channel_depth(channel, ChannelDepth::Bit16);
        // Give each voxel a distinct, exactly representable value.
        for z in 0..2 {
            for x in 0..2 {
                for y in 0..3 {
                    buffer.set_voxel_f(0.5 * (x + 2 * y + 6 * z) as f32, x, y, z, channel);
                }
            }
        }
        let slices = sdf_to_unorm8_slices_zxy(&buffer).unwrap();
        assert_eq!(slices.len(), 2);
        for z in 0..2 {
            let slice = &slices[z as usize];
            assert_eq!(slice.len(), 6);
            for x in 0..2 {
                for y in 0..3 {
                    let raw = buffer.get_voxel(x, y, z, channel) as u16 as i16;
                    let expected = ((i32::from(raw) + 32768) >> 8) as u8;
                    // Pixel (y, x): row-major with y as the horizontal axis.
                    assert_eq!(slice[(x * 3 + y) as usize], expected);
                }
            }
        }
    }

    #[test]
    fn other_depths_are_refused_like_upstream() {
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(2));
        buffer.set_channel_depth(ChannelId::Sdf.index(), ChannelDepth::Bit32);
        assert_eq!(
            sdf_to_unorm8_slices_zxy(&buffer),
            Err(UNSUPPORTED_CHANNEL_DEPTH)
        );
        buffer.set_channel_depth(ChannelId::Sdf.index(), ChannelDepth::Bit8);
        assert_eq!(
            sdf_to_unorm8_slices_zxy(&buffer),
            Err(UNSUPPORTED_CHANNEL_DEPTH)
        );
    }

    #[test]
    fn y_slice_shades_negative_and_positive_values() {
        let channel = ChannelId::Sdf.index();
        let mut buffer = VoxelBuffer::with_size(Vector3i::new(2, 1, 1));
        buffer.set_channel_depth(channel, ChannelDepth::Bit32);
        buffer.set_voxel_f(-1.0, 0, 0, 0, channel);
        buffer.set_voxel_f(1.0, 1, 0, 0, channel);
        let pixels = sdf_y_slice_rgb8(&buffer, 1.0, 0);
        assert_eq!(pixels.len(), 6);
        // Negative: (0.5, 0.5, 1.0) scaled by 1.0, quantized to 8 bits.
        assert_eq!(&pixels[..3], &[128, 128, 255]);
        // Positive: (1.0, 0.6, 0.1).
        assert_eq!(&pixels[3..], &[255, 153, 26]);
        // The scale multiplies the SDF before shading (half the negative
        // distance gives a quarter of the blue tint); out-of-range rows are empty.
        assert_eq!(sdf_y_slice_rgb8(&buffer, 0.5, 0)[0], 64);
        assert_eq!(sdf_y_slice_rgb8(&buffer, 0.5, -1), Vec::<u8>::new());
        assert_eq!(sdf_y_slice_rgb8(&buffer, 0.5, 1), Vec::<u8>::new());
        assert_eq!(sdf_y_slice_size(&buffer), Vector3i::new(2, 1, 0));
    }
}
