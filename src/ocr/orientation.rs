//! Indra page orientation classifier and quarter-turn correction.

use std::borrow::Cow;

use crate::adapters::pixels::{inverted_padded_gray, resize_gray_triangle};
use crate::execution::Graph as Session;
use anyhow::{Context, Result};
use image::GrayImage;
use ort::{inputs, value::Tensor};

const SIDE: usize = 768;
const TURN_THRESHOLD: f32 = 0.95;

pub struct UprightPage<'a> {
    pub image: Cow<'a, GrayImage>,
    pub rotation: u16,
    pub vertical: bool,
}

pub fn orient<'a>(session: Option<&mut Session>, image: &'a GrayImage) -> Result<UprightPage<'a>> {
    let Some(session) = session else {
        return Ok(UprightPage {
            image: Cow::Borrowed(image),
            rotation: 0,
            vertical: false,
        });
    };
    let scale = SIDE as f32 / image.width().max(image.height()) as f32;
    let width = ((image.width() as f32 * scale).round() as u32).max(1);
    let height = ((image.height() as f32 * scale).round() as u32).max(1);
    let resized = resize_gray_triangle(image, width, height);
    let data = inverted_padded_gray(&resized, SIDE, SIDE);
    let input = Tensor::from_array(([1, 1, SIDE, SIDE], data))?;
    let outputs = session.run(inputs!["x" => input])?;
    let (_, probabilities) = outputs["p"].try_extract_tensor::<f32>()?;
    let (class, probability) = probabilities
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .context("orientation model returned no classes")?;
    let class = if *probability >= TURN_THRESHOLD {
        class
    } else {
        0
    };
    let (image, rotation, vertical) = match class {
        1 => (Cow::Owned(image::imageops::rotate90(image)), 90, false),
        2 => (Cow::Owned(image::imageops::rotate180(image)), 180, false),
        3 => (Cow::Owned(image::imageops::rotate270(image)), 270, false),
        4 => (Cow::Owned(image::imageops::rotate270(image)), 0, true),
        _ => (Cow::Borrowed(image), 0, false),
    };
    Ok(UprightPage {
        image,
        rotation,
        vertical,
    })
}
