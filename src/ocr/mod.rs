//! Native Indra model execution and document assembly.

mod detection;
pub mod document;
mod layout;
mod math;
mod orientation;
#[cfg(all(feature = "coreml", target_os = "macos"))]
mod prepare;
mod recognition;

use std::path::Path;

use crate::execution::Graph as Session;
use anyhow::{Context, Result, bail};
use image::GrayImage;
use serde::Serialize;

use crate::execution::SessionOptions;

use self::detection::detect_lines;
use self::layout::{Block, assemble};
use self::orientation::orient;
use self::recognition::Recognizers;

const MODEL: &str = "datalab-to/indra-ocr@bd02167fdf2005a19962cc15188f8496a2c87d3b";

#[derive(Debug, Clone, Serialize)]
pub struct Line {
    pub text: String,
    pub bbox: [f32; 4],
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct Page {
    pub page_index: usize,
    pub rotation: u16,
    pub vertical: bool,
    pub text: String,
    pub markdown: String,
    pub source: &'static str,
    pub lines: Vec<Line>,
    pub blocks: Vec<Block>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Document {
    pub model: &'static str,
    /// 1-based inclusive document bounds of `pages`, so chunked callers can
    /// reassemble a response next to its neighbors.
    pub page_from: usize,
    pub page_to: usize,
    pub pages: Vec<Page>,
}

pub struct Engine {
    detector: Session,
    recognizers: Recognizers,
    order: Option<Session>,
    orientation: Option<Session>,
    det_long_side: usize,
    math: Option<math::MathReader>,
}

impl Engine {
    pub fn load(model_dir: &Path) -> Result<Self> {
        Self::load_with_options(model_dir, 4, false)
    }

    /// Load the pinned Indra pipeline with a bounded CPU thread count.
    ///
    /// Math additionally loads the classifier and cached LaTeX decoder graphs.
    pub fn load_with_options(model_dir: &Path, threads: usize, math: bool) -> Result<Self> {
        Self::load_with_execution(model_dir, &SessionOptions::cpu(threads), math)
    }

    /// Load every Indra graph with the same explicit execution policy.
    pub fn load_with_execution(
        model_dir: &Path,
        options: &SessionOptions,
        math: bool,
    ) -> Result<Self> {
        options.validate()?;
        let metadata: serde_json::Value = serde_json::from_slice(
            &std::fs::read(model_dir.join("meta.json")).context("read Indra meta.json")?,
        )?;
        let det_long_side = metadata["det_long_side"]
            .as_u64()
            .context("Indra det_long_side missing")? as usize;
        let math = math
            .then(|| {
                let height = metadata["rec_height"]
                    .as_u64()
                    .context("Indra rec_height missing")? as usize;
                math::MathReader::load_with_execution(
                    model_dir,
                    &SessionOptions {
                        device: crate::execution::Device::Cpu,
                        ..options.clone()
                    },
                    height,
                )
            })
            .transpose()?;
        let cpu_options = SessionOptions {
            device: crate::execution::Device::Cpu,
            ..options.clone()
        };
        let detector = cpu_session(&cpu_options, &model_dir.join("det.onnx"))?;
        let recognizers = Recognizers::load(model_dir, &metadata, options)?;
        let order = model_dir.join("order.onnx");
        let order = order
            .is_file()
            .then(|| cpu_session(&cpu_options, &order))
            .transpose()?;
        let orientation = model_dir.join("orient.onnx");
        let orientation = orientation
            .is_file()
            .then(|| cpu_session(&cpu_options, &orientation))
            .transpose()?;
        Ok(Self {
            detector,
            recognizers,
            order,
            orientation,
            det_long_side,
            math,
        })
    }

    pub fn recognize_image(&mut self, image: &GrayImage, page_index: usize) -> Result<Page> {
        self.recognize_image_with_options(image, page_index, false)
    }

    /// Recognize one image, retaining structural headers/footers in JSON while
    /// independently controlling their inclusion in Markdown.
    pub fn recognize_image_with_options(
        &mut self,
        image: &GrayImage,
        page_index: usize,
        keep_furniture: bool,
    ) -> Result<Page> {
        if image.width() == 0 || image.height() == 0 {
            bail!("document page is empty");
        }
        let upright = orient(self.orientation.as_mut(), image)?;
        let image = &upright.image;
        let boxes = detect_lines(&mut self.detector, image, self.det_long_side)?;
        let mut lines = self.recognizers.recognize_lines(image, &boxes)?;
        if let Some(math) = self.math.as_mut() {
            math.recognize(image, &mut lines)?;
        }
        let layout = assemble(self.order.as_mut(), lines, image.width(), image.height())?;
        let lines = layout.lines;
        let text = lines
            .iter()
            .map(|line| line.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        Ok(Page {
            page_index,
            rotation: upright.rotation,
            vertical: upright.vertical,
            markdown: if keep_furniture {
                layout::markdown(&layout.blocks, true)
            } else {
                layout.markdown
            },
            text,
            source: "ocr",
            lines,
            blocks: layout.blocks,
        })
    }

    pub fn recognize_document(
        &mut self,
        pages: impl IntoIterator<Item = Result<GrayImage>>,
    ) -> Result<Document> {
        let pages = pages
            .into_iter()
            .enumerate()
            .map(|(index, image)| self.recognize_image(&image?, index))
            .collect::<Result<Vec<_>>>()?;
        let page_to = pages.len();
        Ok(Document {
            model: MODEL,
            page_from: 1,
            page_to,
            pages,
        })
    }
}

pub fn validate_load_options(threads: usize, _math: bool) -> Result<()> {
    if !(1..=256).contains(&threads) {
        bail!("Indra threads must be between 1 and 256");
    }
    Ok(())
}

fn cpu_session(options: &SessionOptions, path: &Path) -> Result<Session> {
    let options = SessionOptions {
        device: crate::execution::Device::Cpu,
        ..options.clone()
    };
    options.load_with_options(
        path,
        crate::execution::GraphOptions {
            memory_pattern: false,
            ..Default::default()
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_options_fail_before_reading_assets() {
        let absent = Path::new("/not-an-indra-model");
        assert!(
            Engine::load_with_options(absent, 0, false)
                .err()
                .expect("invalid threads")
                .to_string()
                .contains("threads")
        );
        assert!(validate_load_options(4, true).is_ok());
        assert!(validate_load_options(256, false).is_ok());
        assert!(validate_load_options(257, false).is_err());
    }

    #[test]
    #[ignore = "requires Indra v1.1.0 model assets"]
    fn indra_sample_runs_through_native_ort() {
        let model_dir = std::env::var("ONNX_OCR_MODEL_DIR").expect("ONNX_OCR_MODEL_DIR");
        let mut engine = Engine::load(Path::new(&model_dir)).expect("load ONNX sessions");
        let image = image::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/scan.png"
        ))
        .expect("open sample")
        .into_luma8();
        let page = engine.recognize_image(&image, 0).expect("recognize sample");
        assert_eq!(page.lines.len(), 35, "native line detection changed");
        assert_eq!(page.blocks.len(), 8, "native layout grouping changed");
        let heading = [
            "대한성공회 서울교구",
            "교구장 이경호 주교",
            "04519 서울특별시 중구 세종대로 21길 15",
            "전화 (02)735-6157 / 팩스 (02)723-2640",
            "DIOCESE OF SEOUL",
            "THE ANGLICAN CHURCH OF KOREA",
        ];
        assert_eq!(
            page.lines
                .iter()
                .take(6)
                .map(|line| line.text.as_str())
                .collect::<Vec<_>>(),
            heading
        );
        assert!(page.text.contains("온라인 전례 실황"), "body text missing");
        assert!(page.markdown.contains("대한성공회 서울교구"));
    }

    #[cfg(all(feature = "coreml", target_os = "macos"))]
    #[test]
    #[ignore = "requires ONNX_OCR_MODEL_DIR and Core ML hardware; placement is checked separately by benchmark_indra.py"]
    fn indra_ane_preserves_fixture_content_across_repeated_requests() {
        let directory = std::env::var("ONNX_OCR_MODEL_DIR").expect("ONNX_OCR_MODEL_DIR");
        let image = image::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/scan.png"
        ))
        .unwrap()
        .into_luma8();
        let mut cpu = Engine::load(Path::new(&directory)).unwrap();
        let baseline = cpu.recognize_image(&image, 0).unwrap();
        assert_eq!(baseline.lines.len(), 35);
        assert_eq!(baseline.blocks.len(), 8);
        let mut ane = Engine::load_with_execution(
            Path::new(&directory),
            &SessionOptions {
                device: crate::execution::Device::Ane,
                ..SessionOptions::cpu(4)
            },
            false,
        )
        .unwrap();
        for _ in 0..2 {
            let candidate = ane.recognize_image(&image, 0).unwrap();
            assert_eq!(candidate.text, baseline.text);
            assert_eq!(candidate.markdown, baseline.markdown);
            assert_eq!(candidate.rotation, baseline.rotation);
            assert_eq!(candidate.vertical, baseline.vertical);
            assert_eq!(
                candidate
                    .lines
                    .iter()
                    .map(|line| &line.text)
                    .collect::<Vec<_>>(),
                baseline
                    .lines
                    .iter()
                    .map(|line| &line.text)
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                candidate
                    .blocks
                    .iter()
                    .map(|block| block.label)
                    .collect::<Vec<_>>(),
                baseline
                    .blocks
                    .iter()
                    .map(|block| block.label)
                    .collect::<Vec<_>>()
            );
            assert!(
                candidate
                    .lines
                    .iter()
                    .all(|line| line.confidence.is_finite()
                        && line.bbox.iter().all(|v| v.is_finite()))
            );
        }
    }
}
