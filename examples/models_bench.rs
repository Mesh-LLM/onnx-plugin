//! Complete native task timers. File reads, image decoding and JSON snapshots are excluded.
//! Whisper WAV decoding and feature extraction are included.

use std::{
    io::{self, BufRead, Write},
    path::PathBuf,
    sync::atomic::AtomicBool,
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use image::DynamicImage;
use mesh_onnx::{
    adapters::{self, DepthMap, LabelScore, ModelKind, OutputResolution, Transcription, Variant},
    execution::{Device, SessionOptions},
    ocr::{self, Page},
};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Task {
    Indra,
    Clip,
    Whisper,
    Depth,
}

#[derive(Parser)]
struct Args {
    #[arg(long, value_enum)]
    task: Task,
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long, default_value = "tests/fixtures/scan.png")]
    image: PathBuf,
    #[arg(long, default_value = "tests/fixtures/speech.wav")]
    audio: PathBuf,
    #[arg(long, value_enum, default_value = "cpu")]
    device: Device,
    #[arg(long, default_value_t = 4)]
    cpu_threads: usize,
    #[arg(long, default_value_t = 2)]
    warmups: usize,
    #[arg(long, default_value_t = 5)]
    iterations: usize,
    #[arg(long, required_unless_present = "whisper_stdio")]
    output: Option<PathBuf>,
    /// Keep a Whisper adapter resident for interleaved comparisons. Read one
    /// JSON request per line and write one completed response per line.
    #[arg(long, conflicts_with_all = ["output", "ready_file", "diagnostics"])]
    whisper_stdio: bool,
    /// Profiling only: these timings are excluded from comparisons.
    #[arg(long)]
    diagnostics: Option<PathBuf>,
    #[arg(long)]
    ready_file: Option<PathBuf>,
    #[arg(long, requires = "ready_file")]
    start_file: Option<PathBuf>,
}

#[derive(Deserialize)]
struct WhisperRequest {
    audio: PathBuf,
    language: String,
    max_output_tokens: usize,
}

fn whisper_stdio(engine: &mut adapters::Engine, load_ms: f64) -> Result<()> {
    let mut output = io::stdout().lock();
    serde_json::to_writer(&mut output, &json!({"load_ms": load_ms}))?;
    writeln!(output)?;
    output.flush()?;
    let cancel = AtomicBool::new(false);
    for line in io::stdin().lock().lines() {
        let request: WhisperRequest = serde_json::from_str(&line?)?;
        let audio = std::fs::read(&request.audio)?;
        let start = Instant::now();
        let content = engine.transcribe_wav(
            &audio,
            &request.language,
            request.max_output_tokens,
            &cancel,
        )?;
        let milliseconds = start.elapsed().as_secs_f64() * 1000.0;
        serde_json::to_writer(
            &mut output,
            &json!({"milliseconds": milliseconds, "content": content}),
        )?;
        writeln!(output)?;
        output.flush()?;
    }
    Ok(())
}

enum Engine {
    Ocr(Box<ocr::Engine>),
    Other(adapters::Engine),
}

enum Output {
    Ocr(Page),
    Clip(Vec<LabelScore>),
    Whisper(Transcription),
    Depth(DepthMap),
}

impl Output {
    fn snapshot(&self) -> Value {
        match self {
            Self::Ocr(page) => json!({
                "text":page.text,"markdown":page.markdown,
                "lines":page.lines.iter().map(|line| &line.text).collect::<Vec<_>>(),
                "block_kinds":page.blocks.iter().map(|block|block.label).collect::<Vec<_>>(),
                "rotation":page.rotation,"vertical":page.vertical,
                "page":page,
            }),
            Self::Clip(scores) => json!({"scores":scores}),
            Self::Whisper(result) => json!(result),
            Self::Depth(map) => json!(map),
        }
    }

    fn finite(&self) -> bool {
        match self {
            Self::Ocr(page) => {
                page.lines.iter().all(|line| {
                    line.confidence.is_finite() && line.bbox.iter().all(|value| value.is_finite())
                }) && page
                    .blocks
                    .iter()
                    .all(|block| block.bbox.iter().all(|value| value.is_finite()))
            }
            Self::Clip(scores) => scores.iter().all(|score| score.score.is_finite()),
            Self::Whisper(_) => true,
            Self::Depth(map) => map.values.iter().all(|value| value.is_finite()),
        }
    }

    fn generated_tokens(&self) -> Option<usize> {
        match self {
            Self::Whisper(result) => Some(result.generated_tokens),
            _ => None,
        }
    }
}

fn peak_rss_bytes() -> Option<u64> {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: getrusage initializes the correctly sized output on success;
        // the allocation stays live and exclusively borrowed during the call.
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
            return None;
        }
        // SAFETY: the successful call above initialized every rusage field.
        let rss = u64::try_from(unsafe { usage.assume_init() }.ru_maxrss).ok()?;
        #[cfg(target_vendor = "apple")]
        {
            Some(rss)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            rss.checked_mul(1024)
        }
    }
    #[cfg(not(unix))]
    None
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.iterations > 0, "iterations must be positive");
    ensure!(
        !args.whisper_stdio || matches!(args.task, Task::Whisper),
        "whisper-stdio requires task whisper"
    );
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                if args.diagnostics.is_some() {
                    "info"
                } else {
                    "warn"
                }
                .into()
            }),
        )
        .with_ansi(false)
        .with_writer(std::io::stderr)
        .init();
    let image: DynamicImage = image::open(&args.image).context("read benchmark image")?;
    let grayscale = image.to_luma8();
    let audio = if matches!(args.task, Task::Whisper) && !args.whisper_stdio {
        std::fs::read(&args.audio).context("read benchmark audio")?
    } else {
        Vec::new()
    };
    let options = SessionOptions {
        cpu_threads: args.cpu_threads,
        device: args.device,
        diagnostics: args.diagnostics.clone(),
    };
    options.validate()?;
    #[cfg(feature = "coreml-cpu-control")]
    let coreml_policy = options.coreml_control_info()?;
    #[cfg(not(feature = "coreml-cpu-control"))]
    let coreml_policy = json!({"coreml_cpu_only_control":false,"feature_enabled":false,
        "frontend_device":args.device,"resolved_policy_device":args.device,
        "compute_units":if args.device == Device::Ane {Some("CPUAndNeuralEngine")} else {None},
        "cache_namespace":"default","gpu_enabled":false,"scope":"Configured policy only; actual provider coverage and ANE placement require independent evidence"});
    if let Some(directory) = &args.diagnostics {
        std::fs::create_dir(directory).context("diagnostics requires a fresh directory")?;
    }
    let start = Instant::now();
    let mut engine = match args.task {
        Task::Indra => Engine::Ocr(Box::new(ocr::Engine::load_with_execution(
            &args.model_dir,
            &options,
            false,
        )?)),
        task => Engine::Other(adapters::Engine::load_with_execution(
            match task {
                Task::Clip => ModelKind::Clip,
                Task::Whisper => ModelKind::Whisper,
                Task::Depth => ModelKind::Depth,
                Task::Indra => unreachable!(),
            },
            &args.model_dir,
            &options,
            Variant::Fp32,
        )?),
    };
    let load_ms = start.elapsed().as_secs_f64() * 1000.0;
    if args.whisper_stdio
        && let Engine::Other(engine) = &mut engine
    {
        return whisper_stdio(engine, load_ms);
    }
    let cancel = AtomicBool::new(false);
    let labels = [
        "a scanned document",
        "a photograph of a dog",
        "a landscape",
        "a mathematical equation",
    ]
    .map(String::from)
    .to_vec();
    let mut warmup_ms = Vec::new();
    let mut samples_ms = Vec::new();
    let mut reference = None;
    let mut finite_outputs = true;
    let mut repeat_content_exact = true;
    let mut generated_tokens = Vec::new();
    let mut changed_outputs = Vec::new();
    for index in 0..args.warmups + args.iterations {
        if index == args.warmups {
            if let Some(path) = &args.ready_file {
                std::fs::write(path, std::process::id().to_string())?;
            }
            if let Some(path) = &args.start_file {
                let waiting = Instant::now();
                while !path.exists() {
                    ensure!(
                        waiting.elapsed().as_secs() < 180,
                        "profiler handshake timed out"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
            }
        }
        let start = Instant::now();
        let result = match &mut engine {
            Engine::Ocr(engine) => Output::Ocr(engine.recognize_image(&grayscale, 0)?),
            Engine::Other(engine) => match args.task {
                Task::Clip => {
                    Output::Clip(engine.clip_rank(&image, &labels, labels.len(), false, &cancel)?)
                }
                Task::Whisper => {
                    Output::Whisper(engine.transcribe_wav(&audio, "en", 128, &cancel)?)
                }
                Task::Depth => Output::Depth(engine.depth(&image, OutputResolution::Native)?),
                Task::Indra => unreachable!(),
            },
        };
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        finite_outputs &= result.finite();
        let content = result.snapshot();
        if let Some(expected) = &reference {
            if *expected != content {
                repeat_content_exact = false;
                changed_outputs.push(json!({"iteration":index,"content":content}));
            }
        } else {
            reference = Some(content);
        }
        if index >= args.warmups {
            samples_ms.push(elapsed);
            generated_tokens.push(result.generated_tokens());
        } else {
            warmup_ms.push(elapsed);
        }
    }
    let task = format!("{:?}", args.task).to_lowercase();
    let report = json!({
        "task":task,"device":args.device,"cpu_threads":args.cpu_threads,
        "coreml_cpu_only_control":coreml_policy["coreml_cpu_only_control"],
        "engine_policy":if coreml_policy["coreml_cpu_only_control"] == true {"generic_prepared_coreml_cpu_only_control"} else if args.device == Device::Ane && matches!(args.task, Task::Whisper) {"default_ane_sequence_with_original_graph_fallback"} else if args.device == Device::Ane {"ordinary_public_coreml"} else {"original_ort_cpu"},
        "coreml_policy":coreml_policy,
        "diagnostic":args.diagnostics.is_some(),"load_ms":load_ms,
        "warmup_ms":warmup_ms,"samples_ms":samples_ms,"content":reference,
        "changed_outputs":changed_outputs,"repeat_content_exact":repeat_content_exact,
        "finite_outputs":finite_outputs,"generated_tokens":generated_tokens,
        "peak_rss_bytes":peak_rss_bytes(),
        "memory_limits":"Process high-water RSS includes model, runtime, input and benchmark snapshot allocations; unavailable on unsupported platforms.",
        "runtime":ort::info(),
        "inputs":{"image":args.image,"audio":args.audio,"model_dir":args.model_dir},
        "timer":"engine-timed complete native task; file reads, image decoding, session loading and JSON snapshots excluded; Whisper WAV decoding and feature extraction included",
        "workload":match args.task {
            Task::Indra=>"one decoded image OCR page, math disabled",
            Task::Clip=>"one decoded image embedding plus four text labels and complete cosine ranking; no embedding/result reuse",
            Task::Whisper=>"complete English WAV transcription; request-local KV cache; max_output_tokens=128",
            Task::Depth=>"one decoded image native-resolution relative depth map",
        },
    });
    std::fs::write(
        args.output.context("missing benchmark output path")?,
        serde_json::to_vec_pretty(&report)?,
    )?;
    eprintln!("{task} {:?}: load {load_ms:.1} ms", args.device);
    Ok(())
}
