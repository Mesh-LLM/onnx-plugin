//! Cross-device task checks on several deterministic transformations of public fixtures.

use anyhow::Result;
use clap::Parser;
use image::{
    GrayImage,
    imageops::{self, FilterType},
};
use mesh_onnx::{
    execution::{Device, SessionOptions},
    ocr::{Engine, Page},
};
use serde_json::json;
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 8)]
    cpu_threads: usize,
    #[arg(long, default_value_t = 4)]
    ane_threads: usize,
}

fn content(page: &Page) -> serde_json::Value {
    json!({"text":page.text,"markdown":page.markdown,"lines":page.lines.iter().map(|line| &line.text).collect::<Vec<_>>(),"blocks":page.blocks.iter().map(|block| block.label).collect::<Vec<_>>(),"rotation":page.rotation,"vertical":page.vertical})
}

fn finite(page: &Page) -> bool {
    page.lines
        .iter()
        .all(|line| line.confidence.is_finite() && line.bbox.iter().all(|value| value.is_finite()))
}

fn resized(image: &GrayImage, numerator: u32, denominator: u32) -> GrayImage {
    imageops::resize(
        image,
        image.width() * numerator / denominator,
        image.height() * numerator / denominator,
        FilterType::Triangle,
    )
}

fn main() -> Result<()> {
    let args = Args::parse();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let scan = image::open(root.join("scan.png"))?.into_luma8();
    let cases = vec![
        ("scan", scan.clone()),
        ("scan-75pct", resized(&scan, 3, 4)),
        ("scan-125pct", resized(&scan, 5, 4)),
        ("scan-90deg", imageops::rotate90(&scan)),
        ("scan-180deg", imageops::rotate180(&scan)),
        (
            "math-plain-ocr",
            image::open(root.join("math.png"))?.into_luma8(),
        ),
    ];
    let mut cpu = Engine::load_with_options(&args.model_dir, args.cpu_threads, false)?;
    let mut ane = Engine::load_with_execution(
        &args.model_dir,
        &SessionOptions {
            device: Device::Ane,
            ..SessionOptions::cpu(args.ane_threads)
        },
        false,
    )?;
    let mut rows = Vec::new();
    for (name, image) in cases {
        let start = Instant::now();
        let baseline = cpu.recognize_image(&image, 0)?;
        let cpu_ms = start.elapsed().as_secs_f64() * 1000.0;
        let mut samples = Vec::new();
        let mut candidates = Vec::new();
        let expected = content(&baseline);
        let mut exact = finite(&baseline);
        for _ in 0..2 {
            let start = Instant::now();
            let candidate = ane.recognize_image(&image, 0)?;
            samples.push(start.elapsed().as_secs_f64() * 1000.0);
            let actual = content(&candidate);
            exact &= actual == expected && finite(&candidate);
            candidates.push(actual);
        }
        eprintln!("{name}: exact={exact}; CPU {cpu_ms:.1} ms; ANE {samples:?}");
        rows.push(json!({"case":name,"width":image.width(),"height":image.height(),"exact":exact,"cpu_ms":cpu_ms,"ane_ms":samples,"reference":expected,"candidates":candidates}));
    }
    let report = json!({"cpu_threads":args.cpu_threads,"ane_threads":args.ane_threads,"quality_exact":rows.iter().all(|row| row["exact"]==true),"limits":"Six transformations of two public fixtures, not an OCR accuracy corpus. Timings are diagnostic and include unseen-shape compilation.","cases":rows});
    std::fs::write(args.output, serde_json::to_vec_pretty(&report)?)?;
    anyhow::ensure!(
        report["quality_exact"] == true,
        "fixture content differs; all candidate timings were retained in the report"
    );
    Ok(())
}
