//! Image-to-tensor preparation for vision adapters.

use anyhow::{Result, bail};
use image::{DynamicImage, GrayImage, RgbImage, imageops::FilterType};

pub(super) fn validate_image(image: &DynamicImage) -> Result<()> {
    let (width, height) = (image.width(), image.height());
    if width == 0 || height == 0 || u64::from(width) * u64::from(height) > 40_000_000 {
        bail!("image must contain between 1 and 40000000 pixels");
    }
    Ok(())
}

pub(super) fn center_crop(image: &DynamicImage, size: u32) -> Result<RgbImage> {
    validate_image(image)?;
    let side = image.width().min(image.height());
    let crop = image.crop_imm(
        (image.width() - side) / 2,
        (image.height() - side) / 2,
        side,
        side,
    );
    Ok(resize_rgb(&crop, size, size, FilterType::CatmullRom))
}

/// Resize an image to RGB8 using the supplied filter.
pub fn resize_rgb(image: &DynamicImage, width: u32, height: u32, filter: FilterType) -> RgbImage {
    match image {
        DynamicImage::ImageLuma8(luma) => {
            // RGB conversion replicates each luma value. Resizing first applies
            // the same filter without expanding the input to three channels.
            let resized = if matches!(filter, FilterType::Triangle) {
                resize_gray_triangle(luma, width, height)
            } else {
                image::imageops::resize(luma, width, height, filter)
            };
            DynamicImage::ImageLuma8(resized).into_rgb8()
        }
        _ => image::imageops::resize(&image.to_rgb8(), width, height, filter),
    }
}

struct TriangleSpan {
    first: usize,
    weights: Vec<f32>,
}

fn triangle_spans(source: usize, target: usize) -> impl Iterator<Item = TriangleSpan> {
    let ratio = source as f32 / target as f32;
    let support = ratio.max(1.0);
    (0..target).map(move |index| {
        let center = (index as f32 + 0.5) * ratio;
        let first = ((center - support).floor() as usize).min(source - 1);
        let end = ((center + support).ceil() as usize).clamp(first + 1, source);
        let pixel_center = center - 0.5;
        let mut weights = (first..end)
            .map(|input| (1.0 - ((input as f32 - pixel_center) / support).abs()).max(0.0))
            .collect::<Vec<_>>();
        let total: f32 = weights.iter().sum();
        for weight in &mut weights {
            *weight /= total;
        }
        TriangleSpan { first, weights }
    })
}

pub(crate) fn resize_gray_triangle(image: &GrayImage, width: u32, height: u32) -> GrayImage {
    if width == 0
        || height == 0
        || image.width() == 0
        || image.height() == 0
        || image.dimensions() == (width, height)
    {
        return image::imageops::resize(image, width, height, FilterType::Triangle);
    }
    // Preserve the triangle filter's vertical-then-horizontal accumulation and
    // final rounding. Store one intermediate row instead of a float RGBA image.
    let source_width = image.width() as usize;
    let target_width = width as usize;
    let columns = triangle_spans(source_width, target_width).collect::<Vec<_>>();
    let rows = triangle_spans(image.height() as usize, height as usize);
    let source = image.as_raw();
    let mut output = GrayImage::new(width, height);
    let color = image.color_space();
    output.set_rgb_primaries(color.primaries);
    output.set_transfer_function(color.transfer);
    let mut vertical = vec![0.0; source_width];
    for (row, destination) in rows.zip(
        output
            .as_flat_samples_mut()
            .samples
            .chunks_exact_mut(target_width),
    ) {
        vertical.fill(0.0);
        for (index, weight) in row.weights.into_iter().enumerate() {
            let start = (row.first + index) * source_width;
            let source_row = &source[start..start + source_width];
            for (sum, &pixel) in vertical.iter_mut().zip(source_row) {
                *sum += f32::from(pixel) * weight;
            }
        }
        for (pixel, column) in destination.iter_mut().zip(&columns) {
            let samples = &vertical[column.first..column.first + column.weights.len()];
            let value: f32 = samples
                .iter()
                .zip(&column.weights)
                .map(|(&sample, &weight)| sample * weight)
                .sum();
            *pixel = value.clamp(0.0, 255.0).round() as u8;
        }
    }
    output
}

pub(crate) fn inverted_padded_gray(image: &GrayImage, width: usize, height: usize) -> Vec<f32> {
    let source_width = image.width() as usize;
    assert!(width >= source_width && height >= image.height() as usize);
    let mut data = vec![0.0; width * height];
    if source_width == 0 {
        return data;
    }
    for (source, destination) in image
        .as_raw()
        .chunks_exact(source_width)
        .zip(data.chunks_exact_mut(width))
    {
        for (&pixel, value) in source.iter().zip(destination) {
            *value = 1.0 - f32::from(pixel) / 255.0;
        }
    }
    data
}

pub(super) fn normalized_chw(image: &RgbImage, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let plane = image.width() as usize * image.height() as usize;
    let mut data = vec![0.0; plane * 3];
    for (index, pixel) in image.pixels().enumerate() {
        for channel in 0..3 {
            data[channel * plane + index] =
                (f32::from(pixel[channel]) / 255.0 - mean[channel]) / std[channel];
        }
    }
    data
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn grayscale_plane_matches_pixel_formula_and_keeps_padding_zero() {
        let image = GrayImage::from_raw(32, 8, (0..=u8::MAX).collect()).unwrap();
        let plane = inverted_padded_gray(&image, 37, 11);
        for (index, value) in plane.into_iter().enumerate() {
            let (x, y) = (index % 37, index / 37);
            let expected = if x < 32 && y < 8 {
                1.0 - f32::from(image.get_pixel(x as u32, y as u32)[0]) / 255.0
            } else {
                0.0_f32
            };
            assert_eq!(value.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn crop_preserves_center_and_chw_channel_order() {
        let mut rgb = RgbImage::from_pixel(4, 2, Rgb([255, 0, 0]));
        for x in 1..3 {
            for y in 0..2 {
                rgb.put_pixel(x, y, Rgb([0, 255, 0]));
            }
        }
        let cropped = center_crop(&DynamicImage::ImageRgb8(rgb), 2).unwrap();
        assert_eq!(cropped.get_pixel(0, 0), &Rgb([0, 255, 0]));
        let chw = normalized_chw(&cropped, [0.0; 3], [1.0; 3]);
        assert_eq!(&chw[..4], &[0.0; 4]);
        assert_eq!(&chw[4..8], &[1.0; 4]);
    }

    #[test]
    fn thin_images_do_not_expand_the_long_axis_before_cropping() {
        // Resizing the short edge first would allocate a 224 x 224,000 strip.
        // Only the square central pixel contributes to this input.
        let mut image = RgbImage::from_pixel(1000, 1, Rgb([255, 0, 0]));
        image.put_pixel(499, 0, Rgb([0, 255, 0]));
        let cropped = center_crop(&DynamicImage::ImageRgb8(image), 224).unwrap();
        assert_eq!(cropped.dimensions(), (224, 224));
        assert!(cropped.pixels().all(|pixel| *pixel == Rgb([0, 255, 0])));
    }

    #[test]
    fn rejects_empty_images() {
        assert!(center_crop(&DynamicImage::new_rgb8(0, 0), 224).is_err());
    }

    #[test]
    fn grayscale_resize_matches_rgb_conversion_before_resize() {
        let mut luma = GrayImage::from_fn(13, 9, |x, y| {
            image::Luma([((x * 67 + y * 139) % 256) as u8])
        });
        luma.set_transfer_function(image::metadata::CicpTransferCharacteristics::Linear);
        let image = DynamicImage::ImageLuma8(luma);
        let rgb = image.to_rgb8();
        for filter in [
            FilterType::Nearest,
            FilterType::Triangle,
            FilterType::CatmullRom,
            FilterType::Gaussian,
            FilterType::Lanczos3,
        ] {
            for (width, height) in [(3, 5), (26, 18), (11, 15), (13, 9), (1, 1), (0, 4)] {
                let result = resize_rgb(&image, width, height, filter);
                let reference = image::imageops::resize(&rgb, width, height, filter);
                assert_eq!(result, reference);
                assert_eq!(result.color_space(), reference.color_space());
            }
        }
    }
}
