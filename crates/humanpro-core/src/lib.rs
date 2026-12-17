//! Deterministic, non-destructive raster processing primitives for HumanPro.
//!
//! The source image is never modified. Each render is derived from the original
//! pixels and a versionable settings value.

use image::RgbaImage;
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EditSettings {
    /// Exposure compensation in EV.
    pub exposure_ev: f32,
    /// Contrast adjustment in stops around middle gray.
    pub contrast: f32,
    /// Saturation multiplier offset; 0 is neutral.
    pub saturation: f32,
}

/// Render an RGBA8 image from immutable source pixels.
///
/// Calculations are performed in linear-light RGB. Alpha is copied unchanged.
/// The function is deterministic and safe to call repeatedly for previews/exports.
pub fn process_rgba8(source: &RgbaImage, settings: EditSettings) -> RgbaImage {
    let exposure = finite_or(settings.exposure_ev, 0.0).clamp(-8.0, 8.0);
    let contrast = finite_or(settings.contrast, 0.0).clamp(-2.0, 2.0);
    let saturation = finite_or(settings.saturation, 0.0).clamp(-1.0, 2.0);
    let exposure_gain = 2.0_f32.powf(exposure);
    let contrast_gain = 2.0_f32.powf(contrast);
    let saturation_gain = 1.0 + saturation;

    let mut output = source.clone();
    output
        .as_mut()
        .par_chunks_mut(4)
        .zip(source.as_raw().par_chunks(4))
        .for_each(|(dst, src)| {
            let mut rgb = [
                srgb_to_linear(src[0] as f32 / 255.0) * exposure_gain,
                srgb_to_linear(src[1] as f32 / 255.0) * exposure_gain,
                srgb_to_linear(src[2] as f32 / 255.0) * exposure_gain,
            ];

            for channel in &mut rgb {
                *channel = ((*channel - 0.18) * contrast_gain + 0.18).max(0.0);
            }

            let luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
            for channel in &mut rgb {
                *channel = (luminance + (*channel - luminance) * saturation_gain)
                    .clamp(0.0, 1.0);
            }

            dst[0] = (linear_to_srgb(rgb[0]) * 255.0).round() as u8;
            dst[1] = (linear_to_srgb(rgb[1]) * 255.0).round() as u8;
            dst[2] = (linear_to_srgb(rgb[2]) * 255.0).round() as u8;
            dst[3] = src[3];
        });

    output
}

fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        fallback
    }
}

fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(value: f32) -> f32 {
    let encoded = if value <= 0.0031308 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    };
    encoded.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_settings_are_pixel_exact() {
        let source = RgbaImage::from_fn(8, 4, |x, y| {
            image::Rgba([x as u8 * 21, y as u8 * 47, 127, (x + y) as u8 * 16])
        });
        assert_eq!(process_rgba8(&source, EditSettings::default()), source);
    }

    #[test]
    fn exposure_increases_mid_tone_values() {
        let source = RgbaImage::from_pixel(2, 2, image::Rgba([96, 96, 96, 255]));
        let result = process_rgba8(
            &source,
            EditSettings {
                exposure_ev: 1.0,
                ..Default::default()
            },
        );
        assert!(result.get_pixel(0, 0)[0] > source.get_pixel(0, 0)[0]);
    }

    #[test]
    fn alpha_channel_is_preserved() {
        let source = RgbaImage::from_pixel(2, 2, image::Rgba([100, 120, 140, 73]));
        let result = process_rgba8(
            &source,
            EditSettings {
                exposure_ev: 0.5,
                ..Default::default()
            },
        );
        assert!(result.pixels().all(|pixel| pixel[3] == 73));
    }

    #[test]
    fn dimensions_are_preserved() {
        let source = RgbaImage::new(37, 19);
        let result = process_rgba8(
            &source,
            EditSettings {
                contrast: 0.3,
                ..Default::default()
            },
        );
        assert_eq!(result.dimensions(), (37, 19));
    }

    #[test]
    fn non_finite_parameters_fall_back_to_neutral() {
        let source = RgbaImage::from_pixel(1, 1, image::Rgba([80, 110, 150, 255]));
        let result = process_rgba8(
            &source,
            EditSettings {
                exposure_ev: f32::NAN,
                contrast: f32::INFINITY,
                saturation: f32::NEG_INFINITY,
            },
        );
        assert_eq!(result, source);
    }
}
