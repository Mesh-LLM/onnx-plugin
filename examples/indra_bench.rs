//! Native pipeline timer. Use scripts/benchmark_indra.py for interleaved rounds.

use std::{path::PathBuf, time::Instant};

use anyhow::{Context, Result, ensure};
use clap::Parser;
use mesh_onnx::{
    execution::{Device, SessionOptions},
    ocr::Engine,
};
use serde_json::json;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long, default_value = "tests/fixtures/scan.png")]
    image: PathBuf,
    #[arg(long, value_enum, default_value = "cpu")]
    device: Device,
    #[arg(long = "cpu-threads", alias = "threads", default_value_t = 4)]
    threads: usize,
    #[arg(long, default_value_t = 2)]
    warmups: usize,
    #[arg(long, default_value_t = 5)]
    iterations: usize,
    /// Enables profiling; never use this run for latency comparisons.
    #[arg(long)]
    diagnostics: Option<PathBuf>,
    #[arg(long)]
    output: PathBuf,
    /// Notify a profiler after warmup, before any measured iterations.
    #[arg(long)]
    ready_file: Option<PathBuf>,
    /// Wait for this file after notifying a profiler (diagnostic captures only).
    #[arg(long, requires = "ready_file")]
    start_file: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.iterations > 0, "iterations must be positive");
    tracing_subscriber::fmt()
        .with_env_filter(if args.diagnostics.is_some() {
            "info"
        } else {
            "warn"
        })
        .with_ansi(false)
        .with_writer(std::io::stderr)
        .init();
    let image = image::open(&args.image)
        .context("read benchmark image")?
        .into_luma8();
    let options = SessionOptions {
        cpu_threads: args.threads,
        device: args.device,
        diagnostics: args.diagnostics.clone(),
    };
    if let Some(directory) = &args.diagnostics {
        std::fs::create_dir(directory).context("diagnostics requires a fresh directory")?;
    }
    let start = Instant::now();
    let mut engine = Engine::load_with_execution(&args.model_dir, &options, false)?;
    let load_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut samples = Vec::new();
    let mut warmup_ms = Vec::new();
    let mut reference = None;
    let mut repeat_content_exact = true;
    let mut finite_outputs = true;
    for index in 0..args.warmups + args.iterations {
        if index == args.warmups {
            if let Some(path) = &args.ready_file {
                std::fs::write(path, std::process::id().to_string())?;
            }
            if let Some(path) = &args.start_file {
                let waiting = Instant::now();
                while !path.exists() {
                    ensure!(
                        waiting.elapsed().as_secs() < 120,
                        "profiler start handshake timed out"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
            }
        }
        let start = Instant::now();
        let page = engine.recognize_image(&image, 0)?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        finite_outputs &= page
            .lines
            .iter()
            .all(|line| line.confidence.is_finite() && line.bbox.iter().all(|v| v.is_finite()));
        let content = json!({
            "text": page.text, "markdown": page.markdown,
            "lines": page.lines.iter().map(|line| &line.text).collect::<Vec<_>>(),
            "block_kinds": page.blocks.iter().map(|block| block.label).collect::<Vec<_>>(),
            "rotation": page.rotation, "vertical": page.vertical,
        });
        if let Some(reference) = &reference {
            repeat_content_exact &= *reference == content;
        } else {
            reference = Some(content);
        }
        if index >= args.warmups {
            samples.push(elapsed);
        } else {
            warmup_ms.push(elapsed);
        }
    }
    let report = json!({
        "device": args.device, "threads": args.threads,
        "timer": "engine-timed; grayscale pixels to complete OCR page; image decode and load excluded",
        "diagnostic": args.diagnostics.is_some(), "load_ms": load_ms,
        "runtime": ort::info(),
        "warmups": args.warmups, "samples_ms": samples, "content": reference,
        "warmup_ms": warmup_ms,
        "repeat_content_exact": repeat_content_exact,
        "finite_outputs": finite_outputs,
    });
    std::fs::write(&args.output, serde_json::to_vec_pretty(&report)?)?;
    eprintln!(
        "{:?}: load {load_ms:.1} ms, samples {samples:?}",
        args.device
    );
    Ok(())
}
