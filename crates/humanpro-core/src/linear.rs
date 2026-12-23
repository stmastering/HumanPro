//! Scene-linear RGB image storage for HDR-capable processing.
//!
//! Values are finite f32 samples and are deliberately not clamped to
//! [0, 1]. Clipping happens only when explicitly converting to 8-bit sRGB
//! for display or export; this type itself does not apply a tone curve.

/// A scene-linear RGB image. Pixels are stored in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearRgbImage {
    width: u32,
    height: u32,
    pixels: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearImageError {
    ZeroDimensions,
    SizeOverflow,
    PixelCountMismatch { expected: usize, actual: usize },
    NonFinitePixel { index: usize, channel: usize },
}

impl LinearRgbImage {
    /// Construct a linear image without clipping negative or HDR-range values.
    pub fn new(width: u32, height: u32, pixels: Vec<[f32; 3]>) -> Result<Self, LinearImageError> {
        let expected = pixel_count(width, height)?;
        if pixels.len() != expected {
            return Err(LinearImageError::PixelCountMismatch {
                expected,
                actual: pixels.len(),
            });
        }
        for (index, pixel) in pixels.iter().enumerate() {
            for (channel, value) in pixel.iter().enumerate() {
                if !value.is_finite() {
                    return Err(LinearImageError::NonFinitePixel { index, channel });
                }
            }
        }
        Ok(Self { width, height, pixels })
    }

    /// Decode interleaved RGB8 sRGB samples into scene-linear RGB.
    pub fn from_srgb8(width: u32, height: u32, pixels: &[[u8; 3]]) -> Result<Self, LinearImageError> {
        let expected = pixel_count(width, height)?;
        if pixels.len() != expected {
            return Err(LinearImageError::PixelCountMismatch {
                expected,
                actual: pixels.len(),
            });
        }
        let linear = pixels
            .iter()
            .map(|pixel| {
                [
                    srgb_to_linear(f32::from(pixel[0]) / 255.0),
                    srgb_to_linear(f32::from(pixel[1]) / 255.0),
                    srgb_to_linear(f32::from(pixel[2]) / 255.0),
                ]
            })
            .collect();
        Self::new(width, height, linear)
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn pixels(&self) -> &[[f32; 3]] {
        &self.pixels
    }

    pub fn pixel(&self, x: u32, y: u32) -> Option<&[f32; 3]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        self.pixels.get(y as usize * self.width as usize + x as usize)
    }

    /// Encode to display-referred 8-bit sRGB.
    ///
    /// This is an explicit lossy boundary: values below 0 or above 1 are
    /// clipped because an 8-bit sRGB channel cannot represent HDR headroom.
    /// No tone mapping is performed.
    pub fn to_srgb8_clipped(&self) -> Vec<[u8; 3]> {
        self.pixels
            .iter()
            .map(|pixel| {
                [
                    linear_to_srgb8(pixel[0]),
                    linear_to_srgb8(pixel[1]),
                    linear_to_srgb8(pixel[2]),
                ]
            })
            .collect()
    }
}

fn pixel_count(width: u32, height: u32) -> Result<usize, LinearImageError> {
    if width == 0 || height == 0 {
        return Err(LinearImageError::ZeroDimensions);
    }
    let width = usize::try_from(width).map_err(|_| LinearImageError::SizeOverflow)?;
    let height = usize::try_from(height).map_err(|_| LinearImageError::SizeOverflow)?;
    width.checked_mul(height).ok_or(LinearImageError::SizeOverflow)
}

fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb8(value: f32) -> u8 {
    let value = value.clamp(0.0, 1.0);
    let encoded = if value <= 0.003_130_8 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    };
    (encoded * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructor_preserves_hdr_and_negative_values() {
        let image = LinearRgbImage::new(2, 1, vec![[1.5, 4.0, 0.25], [-0.1, 0.0, 1.0]])
            .expect("finite samples");
        assert_eq!(image.pixel(0, 0), Some(&[1.5, 4.0, 0.25]));
        assert_eq!(image.pixel(1, 0), Some(&[-0.1, 0.0, 1.0]));
        assert_eq!(image.pixel(2, 0), None);
    }

    #[test]
    fn srgb_decode_uses_linear_light_values() {
        let image = LinearRgbImage::from_srgb8(1, 1, &[[128, 128, 128]])
            .expect("valid dimensions");
        let value = image.pixel(0, 0).expect("pixel")[0];
        assert!((value - 0.215_860_5).abs() < 0.000_01);
    }

    #[test]
    fn srgb_round_trip_preserves_8_bit_samples() {
        let source = [[0, 12, 64], [128, 200, 255]];
        let image = LinearRgbImage::from_srgb8(2, 1, &source).expect("valid image");
        assert_eq!(image.to_srgb8_clipped(), source);
    }

    #[test]
    fn clipping_occurs_only_at_explicit_srgb8_conversion() {
        let image = LinearRgbImage::new(2, 1, vec![[-0.5, 0.0, 1.0], [1.5, 2.0, 8.0]])
            .expect("finite HDR samples");
        assert_eq!(image.pixels()[1], [1.5, 2.0, 8.0]);
        assert_eq!(image.to_srgb8_clipped(), vec![[0, 0, 255], [255, 255, 255]]);
    }

    #[test]
    fn rejects_wrong_pixel_count_and_non_finite_values() {
        assert_eq!(
            LinearRgbImage::new(2, 1, vec![[0.0, 0.0, 0.0]]).unwrap_err(),
            LinearImageError::PixelCountMismatch { expected: 2, actual: 1 }
        );
        assert_eq!(
            LinearRgbImage::new(1, 1, vec![[f32::NAN, 0.0, 0.0]]).unwrap_err(),
            LinearImageError::NonFinitePixel { index: 0, channel: 0 }
        );
    }

    #[test]
    fn rejects_zero_dimensions() {
        assert_eq!(
            LinearRgbImage::new(0, 1, Vec::new()).unwrap_err(),
            LinearImageError::ZeroDimensions
        );
    }
}
