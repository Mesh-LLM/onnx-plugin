//! Complete native task timings for the frozen MobileNet and MiniLM cases.
//! File reads, image decoding, loading, validation and JSON snapshots are excluded.
//! Image preprocessing / tokenization, all graph outputs and task postprocessing
//! are included. Task logic here does not change the shared backend policy.

use std::{
    collections::BTreeSet,
    path::PathBuf,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, ValueEnum};
use image::{DynamicImage, imageops::FilterType};
use mesh_onnx::adapters::resize_rgb;
use mesh_onnx::execution::{Device, Graph, SessionOptions};
use ort::value::{DynValue, Tensor, TensorElementType, ValueType};
use serde::Serialize;
use serde_json::{Value, json};
use tokenizers::{PaddingDirection, PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

const SENTENCES: [&str; 4] = [
    "The quick brown fox jumps over the lazy dog.",
    "A fox leaps over a sleeping dog.",
    "Mesh routes inference to the node serving the model.",
    "The weather forecast predicts rain tomorrow.",
];

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Task {
    Mobilenet,
    Minilm,
}

#[derive(Parser)]
struct Args {
    #[arg(long, value_enum)]
    task: Task,
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long, default_value = "tests/fixtures/scan.png")]
    image: PathBuf,
    #[arg(long, default_value_t = 1)]
    batch: usize,
    #[arg(long, default_value_t = 32)]
    sequence_length: usize,
    #[arg(long, value_enum, default_value = "cpu")]
    device: Device,
    #[arg(long, default_value_t = 4)]
    cpu_threads: usize,
    #[arg(long, default_value_t = 2)]
    warmups: usize,
    #[arg(long, default_value_t = 5)]
    iterations: usize,
    #[arg(long)]
    output: PathBuf,
    /// ORT profiling only; never use these samples for a speed comparison.
    #[arg(long)]
    diagnostics: Option<PathBuf>,
    #[arg(long)]
    ready_file: Option<PathBuf>,
    #[arg(long, requires = "ready_file")]
    start_file: Option<PathBuf>,
}

#[derive(Serialize)]
struct NamedTensor {
    name: String,
    shape: Vec<i64>,
    #[serde(flatten)]
    tensor: TensorData,
}

#[derive(Serialize)]
#[serde(tag = "dtype", rename_all = "lowercase")]
enum TensorData {
    Float32 { data: Vec<f32>, bits: Vec<u32> },
    Int64 { data: Vec<i64> },
}

impl NamedTensor {
    fn materialize(name: &str, value: &DynValue) -> Result<Self> {
        let (shape, tensor) = match value.dtype() {
            ValueType::Tensor {
                ty: TensorElementType::Float32,
                ..
            } => {
                let (shape, data) = value.try_extract_tensor::<f32>()?;
                (
                    shape.to_vec(),
                    TensorData::Float32 {
                        data: data.to_vec(),
                        bits: Vec::new(),
                    },
                )
            }
            ValueType::Tensor {
                ty: TensorElementType::Int64,
                ..
            } => {
                let (shape, data) = value.try_extract_tensor::<i64>()?;
                (
                    shape.to_vec(),
                    TensorData::Int64 {
                        data: data.to_vec(),
                    },
                )
            }
            unsupported => bail!("tensor {name} has unsupported dtype/container: {unsupported:?}"),
        };
        Ok(Self {
            name: name.into(),
            shape,
            tensor,
        })
    }

    fn capture_bits(&mut self) {
        if let TensorData::Float32 { data, bits } = &mut self.tensor {
            *bits = data.iter().map(|value| value.to_bits()).collect();
        }
    }

    fn floats(&self) -> Option<&[f32]> {
        match &self.tensor {
            TensorData::Float32 { data, .. } => Some(data),
            _ => None,
        }
    }

    fn finite(&self) -> bool {
        self.floats()
            .is_none_or(|data| data.iter().all(|value| value.is_finite()))
    }
}

#[derive(Serialize)]
#[serde(tag = "task", rename_all = "lowercase")]
enum Derived {
    Mobilenet {
        score_output: String,
        ranking: Vec<usize>,
    },
    Minilm {
        token_output: String,
        pooled_embeddings: Vec<Vec<f32>>,
        cosine_similarities: Vec<Vec<f32>>,
        ordered_neighbors: Vec<Vec<usize>>,
    },
    Invalid {
        error: String,
    },
}

impl Derived {
    fn finite(&self) -> bool {
        match self {
            Self::Minilm {
                pooled_embeddings,
                cosine_similarities,
                ..
            } => pooled_embeddings
                .iter()
                .chain(cosine_similarities)
                .flatten()
                .all(|value| value.is_finite()),
            _ => true,
        }
    }
}

struct RequestOutput {
    inputs: Vec<(String, DynValue)>,
    raw_outputs: Vec<NamedTensor>,
    derived: Derived,
}

fn run_graph(graph: &mut Graph, inputs: &[(String, DynValue)]) -> Result<Vec<NamedTensor>> {
    let values = inputs
        .iter()
        .map(|(name, value)| (name.as_str(), value))
        .collect::<Vec<_>>();
    let outputs = graph.run(values)?;
    outputs
        .iter()
        .map(|(name, value)| NamedTensor::materialize(name, &value))
        .collect()
}

fn mobile_request(
    graph: &mut Graph,
    input_name: &str,
    image: &DynamicImage,
) -> Result<RequestOutput> {
    // Matches the prospectively registered input recipe and Rust fixture preparer.
    let pixels = resize_rgb(image, 224, 224, FilterType::Triangle);
    let mut data = vec![0.0_f32; 3 * 224 * 224];
    let mean = [0.485_f32, 0.456, 0.406];
    let std = [0.229_f32, 0.224, 0.225];
    for (index, pixel) in pixels.pixels().enumerate() {
        for channel in 0..3 {
            data[channel * 224 * 224 + index] =
                (f32::from(pixel[channel]) / 255.0 - mean[channel]) / std[channel];
        }
    }
    let inputs = vec![(
        input_name.into(),
        Tensor::from_array(([1usize, 3, 224, 224], data))?.into_dyn(),
    )];
    let raw_outputs = run_graph(graph, &inputs)?;
    let scores = raw_outputs
        .iter()
        .filter(|output| output.floats().is_some_and(|data| data.len() == 1000))
        .collect::<Vec<_>>();
    let derived = if scores.len() == 1 {
        let output = scores[0];
        let scores = output.floats().context("classifier score dtype changed")?;
        let mut ranking = (0..scores.len()).collect::<Vec<_>>();
        ranking.sort_by(|&left, &right| {
            scores[right]
                .total_cmp(&scores[left])
                .then(left.cmp(&right))
        });
        Derived::Mobilenet {
            score_output: output.name.clone(),
            ranking,
        }
    } else {
        // Retain timing and raw values even for a broken output contract.
        Derived::Invalid {
            error: "classifier must return one complete 1000-score float32 vector".into(),
        }
    };
    Ok(RequestOutput {
        inputs,
        raw_outputs,
        derived,
    })
}

fn mini_request(
    graph: &mut Graph,
    tokenizer: &Tokenizer,
    names: &[String],
    batch: usize,
    length: usize,
) -> Result<RequestOutput> {
    let encoded = tokenizer
        .encode_batch(SENTENCES[..batch].to_vec(), true)
        .map_err(|error| anyhow::anyhow!("tokenize MiniLM cases: {error}"))?;
    ensure!(
        encoded.len() == batch && encoded.iter().all(|encoding| encoding.len() == length),
        "tokenizer did not produce registered batch/length"
    );
    let mut inputs = Vec::with_capacity(names.len());
    for name in names {
        let data = encoded
            .iter()
            .flat_map(|encoding| match name.as_str() {
                "input_ids" => encoding.get_ids(),
                "attention_mask" => encoding.get_attention_mask(),
                "token_type_ids" => encoding.get_type_ids(),
                _ => unreachable!("input metadata was validated at load"),
            })
            .map(|&value| i64::from(value))
            .collect::<Vec<_>>();
        inputs.push((
            name.clone(),
            Tensor::from_array(([batch, length], data))?.into_dyn(),
        ));
    }
    let raw_outputs = run_graph(graph, &inputs)?;
    let candidates = raw_outputs
        .iter()
        .filter(|output| {
            output.floats().is_some()
                && output.shape.len() == 3
                && output.shape[0] == batch as i64
                && output.shape[1] == length as i64
                && output.shape[2] > 0
        })
        .collect::<Vec<_>>();
    let derived = if candidates.len() == 1 {
        let output = candidates[0];
        let hidden =
            usize::try_from(output.shape[2]).context("embedding dimension is too large")?;
        let data = output.floats().context("token output dtype changed")?;
        let mut pooled_embeddings = vec![vec![0.0_f32; hidden]; batch];
        for (row, embedding) in pooled_embeddings.iter_mut().enumerate() {
            let mask = encoded[row].get_attention_mask();
            let count = mask
                .iter()
                .map(|&value| value as f32)
                .sum::<f32>()
                .max(1e-9);
            for (position, &weight) in mask.iter().enumerate() {
                let offset = (row * length + position) * hidden;
                for (dimension, target) in embedding.iter_mut().enumerate() {
                    *target += data[offset + dimension] * weight as f32;
                }
            }
            for value in embedding.iter_mut() {
                *value /= count;
            }
            let norm = embedding
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                .sqrt()
                .max(1e-12);
            for value in embedding {
                *value /= norm;
            }
        }
        let cosine_similarities = pooled_embeddings
            .iter()
            .map(|left| {
                pooled_embeddings
                    .iter()
                    .map(|right| left.iter().zip(right).map(|(a, b)| a * b).sum::<f32>())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let ordered_neighbors = cosine_similarities
            .iter()
            .enumerate()
            .map(|(row, scores)| {
                let mut order = (0..batch).filter(|&index| index != row).collect::<Vec<_>>();
                order.sort_by(|&left, &right| {
                    scores[right]
                        .total_cmp(&scores[left])
                        .then(left.cmp(&right))
                });
                order
            })
            .collect();
        Derived::Minilm {
            token_output: output.name.clone(),
            pooled_embeddings,
            cosine_similarities,
            ordered_neighbors,
        }
    } else {
        Derived::Invalid {
            error: "encoder must return one float32 [batch,sequence,hidden] token output".into(),
        }
    };
    Ok(RequestOutput {
        inputs,
        raw_outputs,
        derived,
    })
}

fn peak_rss_bytes() -> Option<u64> {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: getrusage initializes the correctly sized, exclusively borrowed output on success.
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
            return None;
        }
        // SAFETY: successful getrusage initialized every field.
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
    {
        None
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.iterations > 0, "iterations must be positive");
    let total = args
        .warmups
        .checked_add(args.iterations)
        .context("iteration count overflow")?;
    match args.task {
        Task::Mobilenet => ensure!(args.batch == 1, "MobileNet protocol uses batch 1"),
        Task::Minilm => ensure!(
            [1, 4].contains(&args.batch) && [32, 128].contains(&args.sequence_length),
            "MiniLM protocol uses batch 1/4 and padded length 32/128"
        ),
    }
    tracing_subscriber::fmt()
        .with_env_filter(if args.diagnostics.is_some() {
            "info"
        } else {
            "warn"
        })
        .with_ansi(false)
        .with_writer(std::io::stderr)
        .init();
    let image = if matches!(args.task, Task::Mobilenet) {
        Some(image::open(&args.image).context("decode benchmark image")?)
    } else {
        None
    };
    if let Some(directory) = &args.diagnostics {
        std::fs::create_dir(directory).context("diagnostics requires a fresh directory")?;
    }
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
    let model = args.model_dir.join(match args.task {
        Task::Mobilenet => "mobilenetv2-12.onnx",
        Task::Minilm => "onnx/model.onnx",
    });
    let load_start = Instant::now();
    // Every task receives exactly the public default backend policy.
    let mut graph = options.load(&model)?;
    let names = graph
        .inputs()
        .iter()
        .map(|input| input.name().to_owned())
        .collect::<Vec<_>>();
    let tokenizer = match args.task {
        Task::Mobilenet => {
            ensure!(names.len() == 1, "classifier must have one input");
            None
        }
        Task::Minilm => {
            let names = names.iter().map(String::as_str).collect::<BTreeSet<_>>();
            ensure!(
                names.contains("input_ids")
                    && names.contains("attention_mask")
                    && names.iter().all(|name| matches!(
                        *name,
                        "input_ids" | "attention_mask" | "token_type_ids"
                    )),
                "unsupported MiniLM token input contract"
            );
            let mut tokenizer = Tokenizer::from_file(args.model_dir.join("tokenizer.json"))
                .map_err(|error| anyhow::anyhow!("load MiniLM tokenizer: {error}"))?;
            let config: Value =
                serde_json::from_slice(&std::fs::read(args.model_dir.join("config.json"))?)?;
            let pad_id = u32::try_from(
                config["pad_token_id"]
                    .as_u64()
                    .context("MiniLM config has no pad token ID")?,
            )
            .context("pad ID too large")?;
            let pad_token = tokenizer
                .id_to_token(pad_id)
                .context("MiniLM pad token is absent from vocabulary")?;
            tokenizer
                .with_truncation(Some(TruncationParams {
                    max_length: args.sequence_length,
                    ..Default::default()
                }))
                .map_err(|error| anyhow::anyhow!("configure MiniLM truncation: {error}"))?;
            tokenizer.with_padding(Some(PaddingParams {
                strategy: PaddingStrategy::Fixed(args.sequence_length),
                direction: PaddingDirection::Right,
                pad_to_multiple_of: None,
                pad_id,
                pad_type_id: 0,
                pad_token,
            }));
            Some(tokenizer)
        }
    };
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    let mut warmup_ms = Vec::with_capacity(args.warmups);
    let mut samples_ms = Vec::with_capacity(args.iterations);
    let mut reference: Option<Value> = None;
    let mut prepared_inputs = None;
    let mut changed_outputs = Vec::new();
    let mut finite_outputs = true;
    let mut repeat_content_exact = true;
    let mut task_structure_valid = true;
    for iteration in 0..total {
        if iteration == args.warmups {
            if let Some(path) = &args.ready_file {
                std::fs::write(path, std::process::id().to_string())?;
            }
            if let Some(path) = &args.start_file {
                let start = Instant::now();
                while !path.exists() {
                    ensure!(
                        start.elapsed() < Duration::from_secs(180),
                        "profiler handshake timed out"
                    );
                    std::thread::sleep(Duration::from_millis(25));
                }
            }
        }
        let start = Instant::now();
        let mut output = match args.task {
            Task::Mobilenet => mobile_request(
                &mut graph,
                &names[0],
                image.as_ref().context("image missing")?,
            )?,
            Task::Minilm => mini_request(
                &mut graph,
                tokenizer.as_ref().context("tokenizer missing")?,
                &names,
                args.batch,
                args.sequence_length,
            )?,
        };
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        // Quality/snapshots are outside timing; failed quality never stops later requests.
        if iteration < args.warmups {
            warmup_ms.push(elapsed_ms);
        } else {
            samples_ms.push(elapsed_ms);
        }
        for tensor in &mut output.raw_outputs {
            tensor.capture_bits();
        }
        finite_outputs &=
            output.raw_outputs.iter().all(NamedTensor::finite) && output.derived.finite();
        task_structure_valid &= !matches!(output.derived, Derived::Invalid { .. });
        if prepared_inputs.is_none() {
            let mut tensors = output
                .inputs
                .iter()
                .map(|(name, value)| NamedTensor::materialize(name, value))
                .collect::<Result<Vec<_>>>()?;
            for tensor in &mut tensors {
                tensor.capture_bits();
            }
            prepared_inputs = Some(tensors);
        }
        let content = json!({"outputs":output.raw_outputs,"derived":output.derived});
        if let Some(expected) = &reference {
            if *expected != content {
                repeat_content_exact = false;
                changed_outputs.push(json!({"iteration":iteration,"content":content}));
            }
        } else {
            reference = Some(content);
        }
    }
    let execution_info = graph.execution_info();
    let profiles = if args.diagnostics.is_some() {
        graph.end_profiling()?
    } else {
        Vec::new()
    };
    let task = match args.task {
        Task::Mobilenet => "mobilenet",
        Task::Minilm => "minilm",
    };
    let report = json!({
        "coreml_cpu_only_control":coreml_policy["coreml_cpu_only_control"],
        "engine_policy":if coreml_policy["coreml_cpu_only_control"] == true {"generic_prepared_coreml_cpu_only_control"} else if args.device == Device::Ane {"ordinary_public_coreml"} else {"original_ort_cpu"},
        "coreml_policy":coreml_policy,
        "schema":"mesh-onnx.heldout-task-benchmark.v1","task":task,"model":model,
        "device":args.device,"cpu_threads":args.cpu_threads,"batch":args.batch,
        "sequence_length":if matches!(args.task,Task::Minilm) {Some(args.sequence_length)} else {None},
        "image":if matches!(args.task,Task::Mobilenet) {Some(&args.image)} else {None},
        "sentences":if matches!(args.task,Task::Minilm) {Some(&SENTENCES[..args.batch])} else {None},
        "diagnostic":args.diagnostics.is_some(),"profiler_handshake":args.ready_file.is_some(),
        "runtime":ort::info(),"load_ms":load_ms,"warmup_ms":warmup_ms,"samples_ms":samples_ms,
        "content":reference,"changed_outputs":changed_outputs,"prepared_inputs":prepared_inputs,
        "finite_outputs":finite_outputs,"repeat_content_exact":repeat_content_exact,"task_structure_valid":task_structure_valid,
        "peak_rss_bytes":peak_rss_bytes(),"execution_info":execution_info,"profiles":profiles,
        "timer":match args.task {
            Task::Mobilenet=>"complete native task from decoded image: RGB Triangle resize to224x224, ImageNet normalization, tensor creation, all original graph outputs fully materialized, complete1000class ranking; file reads/image decoding, session loading, quality checks and JSON snapshots excluded",
            Task::Minilm=>"complete native task from fixed UTF8 sentences: publisher tokenization/padding/masks, tensor creation, all original graph outputs fully materialized, mask-aware mean pooling, L2 normalization, complete pairwise cosine matrix and neighbor rankings; file reads/session+tokenizer loading, quality checks and JSON snapshots excluded",
        },
        "limits":"Fixture pipeline equivalence, not ImageNet/retrieval accuracy or HTTP latency. Raw float32 bits preserve nonfinite/signed-zero values losslessly; JSON numeric data may contain null for nonfinite outputs. RSS is process high-water including input/output snapshots; external CoreML services excluded. CPU/candidate quality and source/binary/model/input hashes require external registered orchestration. Diagnostic/hardware-instrumented timings must be excluded from performance comparisons.",
    });
    std::fs::write(&args.output, serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}
