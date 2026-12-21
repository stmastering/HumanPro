//! Deterministic, non-destructive raster processing primitives for HumanPro.
//!
//! The source image is never modified. Each render is derived from the original
//! pixels and a versionable settings value.

use image::{GrayImage, RgbImage, RgbaImage};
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
                *channel = (luminance + (*channel - luminance) * saturation_gain).clamp(0.0, 1.0);
            }

            dst[0] = (linear_to_srgb(rgb[0]) * 255.0).round() as u8;
            dst[1] = (linear_to_srgb(rgb[1]) * 255.0).round() as u8;
            dst[2] = (linear_to_srgb(rgb[2]) * 255.0).round() as u8;
            dst[3] = src[3];
        });

    output
}

/// Square crop geometry used by the legacy face-retouch pipeline.
///
/// Landmark coordinates are normalized to the original image dimensions.
/// The returned rectangle may extend beyond the image; use `clipped` to
/// obtain the source intersection and the replicate-padding amounts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaceCropGeometry {
    pub x: i32,
    pub y: i32,
    pub side: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClippedFaceCrop {
    pub source_x: u32,
    pub source_y: u32,
    pub source_width: u32,
    pub source_height: u32,
    pub pad_left: u32,
    pub pad_top: u32,
    pub pad_right: u32,
    pub pad_bottom: u32,
}

impl FaceCropGeometry {
    /// Match the control implementation's 1.42×/1.58× square face crop
    /// and its downward 0.16× face-height center offset.
    pub fn from_normalized_landmarks(
        points: &[(f32, f32)],
        image_width: u32,
        image_height: u32,
    ) -> Option<Self> {
        if points.is_empty() || image_width == 0 || image_height == 0 {
            return None;
        }
        if points.iter().any(|(x, y)| !x.is_finite() || !y.is_finite()) {
            return None;
        }
        let mut left = f64::INFINITY;
        let mut top = f64::INFINITY;
        let mut right = f64::NEG_INFINITY;
        let mut bottom = f64::NEG_INFINITY;
        for &(x, y) in points {
            left = left.min(f64::from(x) * f64::from(image_width));
            right = right.max(f64::from(x) * f64::from(image_width));
            top = top.min(f64::from(y) * f64::from(image_height));
            bottom = bottom.max(f64::from(y) * f64::from(image_height));
        }
        let face_width = (right - left).max(2.0);
        let face_height = (bottom - top).max(2.0);
        let side = (face_width * 1.42)
            .max(face_height * 1.58)
            .round_ties_even()
            .max(2.0) as u32;
        let center_x = (left + right) * 0.5;
        let center_y = (top + bottom) * 0.5 + face_height * 0.16;
        let x = (center_x - f64::from(side) * 0.5).round_ties_even() as i32;
        let y = (center_y - f64::from(side) * 0.5).round_ties_even() as i32;
        Some(Self { x, y, side })
    }

    /// Intersect this square with the image and report edge-replication padding.
    pub fn clipped(self, image_width: u32, image_height: u32) -> Option<ClippedFaceCrop> {
        if image_width == 0 || image_height == 0 || self.side == 0 {
            return None;
        }
        let x0 = i64::from(self.x);
        let y0 = i64::from(self.y);
        let x1 = x0 + i64::from(self.side);
        let y1 = y0 + i64::from(self.side);
        let sx0 = x0.max(0).min(i64::from(image_width));
        let sy0 = y0.max(0).min(i64::from(image_height));
        let sx1 = x1.max(0).min(i64::from(image_width));
        let sy1 = y1.max(0).min(i64::from(image_height));
        if sx1 <= sx0 || sy1 <= sy0 {
            return None;
        }
        Some(ClippedFaceCrop {
            source_x: sx0 as u32,
            source_y: sy0 as u32,
            source_width: (sx1 - sx0) as u32,
            source_height: (sy1 - sy0) as u32,
            pad_left: (sx0 - x0).max(0) as u32,
            pad_top: (sy0 - y0).max(0) as u32,
            pad_right: (x1 - sx1).max(0) as u32,
            pad_bottom: (y1 - sy1).max(0) as u32,
        })
    }
}

/// ABPN inference crop geometry. Kept separate from the BiSeNet parsing crop:
/// the control implementation uses different scale and vertical-offset factors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbpnCropGeometry {
    pub x: i32,
    pub y: i32,
    pub side: u32,
}

impl AbpnCropGeometry {
    /// Match ABPNRetouchEngine._square_box: 1.55× width, 1.72× height,
    /// and a downward center offset of 0.12× face height.
    pub fn from_face_box(face_box: (f32, f32, f32, f32)) -> Option<Self> {
        let (left, top, right, bottom) = face_box;
        if ![left, top, right, bottom]
            .iter()
            .all(|value| value.is_finite())
            || right < left
            || bottom < top
        {
            return None;
        }
        let face_width = (f64::from(right) - f64::from(left)).max(2.0);
        let face_height = (f64::from(bottom) - f64::from(top)).max(2.0);
        let side = (face_width * 1.55)
            .max(face_height * 1.72)
            .round_ties_even()
            .max(8.0) as u32;
        let center_x = (f64::from(left) + f64::from(right)) * 0.5;
        let center_y = (f64::from(top) + f64::from(bottom)) * 0.5 + face_height * 0.12;
        let x = (center_x - f64::from(side) * 0.5).round_ties_even() as i32;
        let y = (center_y - f64::from(side) * 0.5).round_ties_even() as i32;
        Some(Self { x, y, side })
    }
}

/// Extract a square RGBA crop with OpenCV BORDER_REPLICATE edge semantics.
pub fn extract_face_crop_replicate(
    source: &RgbaImage,
    x: i32,
    y: i32,
    side: u32,
) -> Option<RgbaImage> {
    if source.width() == 0 || source.height() == 0 || side == 0 {
        return None;
    }
    let max_x = i64::from(source.width()) - 1;
    let max_y = i64::from(source.height()) - 1;
    Some(RgbaImage::from_fn(side, side, |crop_x, crop_y| {
        let source_x = (i64::from(x) + i64::from(crop_x)).clamp(0, max_x) as u32;
        let source_y = (i64::from(y) + i64::from(crop_y)).clamp(0, max_y) as u32;
        *source.get_pixel(source_x, source_y)
    }))
}


/// Apply the legacy ABPN quadratic blend to a crop-sized RGB source and
/// a normalized (0..1) model output. Resizing the model input/output remains
/// the runtime adapter's responsibility so interpolation can match OpenCV.
pub fn abpn_quadratic_blend(
    source: &RgbImage,
    smooth_layer: &[[f32; 3]],
    strength: f32,
) -> Option<RgbImage> {
    let pixel_count = (source.width() as usize).checked_mul(source.height() as usize)?;
    if source.width() == 0 || source.height() == 0 || smooth_layer.len() != pixel_count {
        return None;
    }
    let degree = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut output = RgbImage::new(source.width(), source.height());
    for (index, (src, dst)) in source.pixels().zip(output.pixels_mut()).enumerate() {
        for channel in 0..3 {
            let original = f32::from(src[channel]) / 255.0;
            let model = smooth_layer[index][channel];
            if !model.is_finite() {
                return None;
            }
            let mg = ((model - 0.5) * degree + 0.5).clamp(0.0, 1.0);
            let value = ((1.0 - 2.0 * mg) * original * original
                + 2.0 * mg * original)
                .clamp(0.0, 1.0);
            dst[channel] = (f64::from(value) * 255.0).round_ties_even() as u8;
        }
    }
    Some(output)
}

/// Composite an already-generated RGB face crop through a grayscale skin mask.
/// Alpha from the original RGBA image is preserved exactly. Mask feathering and
/// semantic protection are intentionally performed upstream, as in the control
/// pipeline; this function does not invent or widen the mask.
pub fn composite_masked_rgb(
    source: &RgbaImage,
    generated: &RgbImage,
    mask: &GrayImage,
    strength: f32,
) -> Option<RgbaImage> {
    if source.dimensions() != generated.dimensions() || source.dimensions() != mask.dimensions() {
        return None;
    }
    let amount = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut output = source.clone();
    for (((dst, original), retouched), coverage) in output
        .pixels_mut()
        .zip(source.pixels())
        .zip(generated.pixels())
        .zip(mask.pixels())
    {
        let alpha = f32::from(coverage[0]) / 255.0 * amount;
        for channel in 0..3 {
            dst[channel] = (f32::from(original[channel]) * (1.0 - alpha)
                + f32::from(retouched[channel]) * alpha)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
        dst[3] = original[3];
    }
    Some(output)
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
    fn face_crop_geometry_matches_control_scaling_and_offset() {
        let crop =
            FaceCropGeometry::from_normalized_landmarks(&[(0.25, 0.20), (0.75, 0.80)], 1000, 1000)
                .expect("valid landmarks");
        assert_eq!(crop.side, 948);
        assert_eq!(crop.x, 26);
        assert_eq!(crop.y, 122);
    }

    #[test]
    fn face_crop_reports_replicate_padding_at_image_edges() {
        let crop = FaceCropGeometry {
            x: -12,
            y: 8,
            side: 40,
        };
        let clipped = crop.clipped(100, 100).expect("intersects image");
        assert_eq!(clipped.source_x, 0);
        assert_eq!(clipped.source_y, 8);
        assert_eq!(clipped.source_width, 28);
        assert_eq!(clipped.source_height, 40);
        assert_eq!(clipped.pad_left, 12);
        assert_eq!(clipped.pad_top, 0);
        assert_eq!(clipped.pad_right, 0);
        assert_eq!(clipped.pad_bottom, 0);
    }

    #[test]
    fn abpn_crop_geometry_matches_legacy_distinct_scaling() {
        let crop =
            AbpnCropGeometry::from_face_box((100.0, 100.0, 300.0, 400.0)).expect("valid face box");
        assert_eq!(crop.side, 516);
        assert_eq!(crop.x, -58);
        assert_eq!(crop.y, 28);
    }

    #[test]
    fn face_crop_extraction_replicates_all_four_edges() {
        let source = RgbaImage::from_fn(2, 2, |x, y| {
            image::Rgba([x as u8 * 100, y as u8 * 100, 0, 255])
        });
        let crop = extract_face_crop_replicate(&source, -1, -1, 4).expect("non-empty source");
        assert_eq!(*crop.get_pixel(0, 0), image::Rgba([0, 0, 0, 255]));
        assert_eq!(*crop.get_pixel(3, 0), image::Rgba([100, 0, 0, 255]));
        assert_eq!(*crop.get_pixel(0, 3), image::Rgba([0, 100, 0, 255]));
        assert_eq!(*crop.get_pixel(3, 3), image::Rgba([100, 100, 0, 255]));
    }


    #[test]
    fn abpn_quadratic_blend_matches_strength_one_endpoints() {
        let source = RgbImage::from_pixel(1, 1, image::Rgb([128, 64, 32]));
        let neutral = abpn_quadratic_blend(&source, &[[0.5, 0.5, 0.5]], 1.0)
            .expect("valid model output");
        assert_eq!(*neutral.get_pixel(0, 0), image::Rgb([128, 64, 32]));
        let high = abpn_quadratic_blend(&source, &[[1.0, 1.0, 1.0]], 1.0)
            .expect("valid model output");
        assert_eq!(*high.get_pixel(0, 0), image::Rgb([192, 112, 60]));
        let low = abpn_quadratic_blend(&source, &[[0.0, 0.0, 0.0]], 1.0)
            .expect("valid model output");
        assert_eq!(*low.get_pixel(0, 0), image::Rgb([64, 16, 4]));
    }

    #[test]
    fn abpn_quadratic_blend_rejects_non_finite_model_values() {
        let source = RgbImage::from_pixel(1, 1, image::Rgb([100, 100, 100]));
        assert!(abpn_quadratic_blend(&source, &[[f32::NAN, 0.5, 0.5]], 1.0).is_none());
    }

    #[test]
    fn masked_compositing_preserves_unmasked_pixels_and_alpha() {
        let source = RgbaImage::from_pixel(2, 1, image::Rgba([20, 40, 60, 73]));
        let generated = RgbImage::from_pixel(2, 1, image::Rgb([220, 200, 180]));
        let mut mask = GrayImage::new(2, 1);
        mask.put_pixel(0, 0, image::Luma([0]));
        mask.put_pixel(1, 0, image::Luma([255]));
        let output =
            composite_masked_rgb(&source, &generated, &mask, 1.0).expect("matching dimensions");
        assert_eq!(*output.get_pixel(0, 0), image::Rgba([20, 40, 60, 73]));
        assert_eq!(*output.get_pixel(1, 0), image::Rgba([220, 200, 180, 73]));
    }

    #[test]
    fn mismatched_composite_dimensions_are_rejected() {
        let source = RgbaImage::new(2, 2);
        let generated = RgbImage::new(1, 2);
        let mask = GrayImage::new(2, 2);
        assert!(composite_masked_rgb(&source, &generated, &mask, 1.0).is_none());
    }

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
