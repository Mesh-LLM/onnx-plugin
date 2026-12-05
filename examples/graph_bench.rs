//! Graph-only native timing with named JSON tensors and every original output.
//!
//! Example input: {"schema":"mesh-onnx.graph-inputs.v1","inputs":[
//! {"name":"x","dtype":"float32","shape":[1,2],"data":[0.25,0.5]}]}.
//! This excludes application preprocessing and is not a complete-task benchmark.

use std::{collections::BTreeSet, path::PathBuf, time::Instant};

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, ValueEnum};
use mesh_onnx::execution::{Device, Graph, SessionOptions};
use ort::{
    session::{Session, SessionOutputs, builder::GraphOptimizationLevel},
    value::{DynValue, Outlet, Tensor, TensorElementType, ValueType},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    inputs: PathBuf,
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
    /// Diagnostic timings must not be used as performance comparisons.
    #[arg(long)]
    diagnostics: Option<PathBuf>,
    /// Diagnostic raw ORT CPU reference; bypasses compiler preparation.
    #[arg(long, value_enum)]
    raw_cpu_optimization: Option<CpuOptimization>,
    /// Diagnostic Core ML CPU-only reference for an already prepared graph.
    #[arg(long, requires = "raw_cpu_optimization")]
    coreml_cpu_only: bool,
    /// Diagnostic raw-session named dimension override: name=positive_size.
    #[arg(long, requires = "raw_cpu_optimization")]
    dimension: Vec<String>,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CpuOptimization {
    Disabled,
    Basic,
    All,
}

enum Backend {
    Generic(Box<Graph>),
    Raw { session: Box<Session>, coreml: bool },
}
impl Backend {
    fn inputs(&self) -> &[Outlet] {
        match self {
            Self::Generic(g) => g.inputs(),
            Self::Raw { session, .. } => session.inputs(),
        }
    }
    fn outputs(&self) -> &[Outlet] {
        match self {
            Self::Generic(g) => g.outputs(),
            Self::Raw { session, .. } => session.outputs(),
        }
    }
    fn run<'s, 'v>(
        &'s mut self,
        values: Vec<(&'v str, &'v DynValue)>,
    ) -> Result<SessionOutputs<'s>> {
        match self {
            Self::Generic(g) => Ok(g.run(values)?),
            Self::Raw { session, .. } => Ok(session.run(values)?),
        }
    }
    fn execution_info(&self) -> Value {
        match self {
            Self::Generic(g) => json!(g.execution_info()),
            Self::Raw { coreml, .. } => {
                json!({"backend":if *coreml {"raw_coreml_cpu_only_reference"} else {"raw_ort_cpu_reference"},"hardware_placement":"cpu","preparation":"none"})
            }
        }
    }
    fn end_profiling(&mut self) -> Result<Vec<String>> {
        match self {
            Self::Generic(g) => g.end_profiling(),
            Self::Raw { session, .. } => Ok(vec![session.end_profiling()?]),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InputBundle {
    schema: String,
    inputs: Vec<InputTensor>,
    #[serde(default)]
    metadata: Value,
}

#[derive(Deserialize)]
struct InputTensor {
    name: String,
    #[serde(flatten)]
    tensor: TensorData,
}

#[derive(Deserialize)]
#[serde(tag = "dtype", rename_all = "lowercase", deny_unknown_fields)]
enum TensorData {
    Float32 { shape: Vec<i64>, data: Vec<f32> },
    Int64 { shape: Vec<i64>, data: Vec<i64> },
    Bool { shape: Vec<i64>, data: Vec<bool> },
}

fn check_shape(shape: &[i64], count: usize) -> Result<()> {
    let elements = shape.iter().try_fold(1usize, |product, &dimension| {
        let dimension = usize::try_from(dimension).context("negative input dimension")?;
        product
            .checked_mul(dimension)
            .context("input shape is too large")
    })?;
    ensure!(elements == count, "input shape/data length mismatch");
    Ok(())
}

impl InputTensor {
    fn into_value(self) -> Result<(String, DynValue)> {
        ensure!(!self.name.is_empty(), "input tensor name is empty");
        let value = match self.tensor {
            TensorData::Float32 { shape, data } => {
                check_shape(&shape, data.len())?;
                ensure!(
                    data.iter().all(|x| x.is_finite()),
                    "input contains nonfinite values"
                );
                Tensor::from_array((shape, data))?.into_dyn()
            }
            TensorData::Int64 { shape, data } => {
                check_shape(&shape, data.len())?;
                Tensor::from_array((shape, data))?.into_dyn()
            }
            TensorData::Bool { shape, data } => {
                check_shape(&shape, data.len())?;
                Tensor::from_array((shape, data))?.into_dyn()
            }
        };
        Ok((self.name, value))
    }
}

#[derive(Serialize)]
struct OutputTensor {
    name: String,
    shape: Vec<i64>,
    #[serde(flatten)]
    tensor: OutputData,
}

#[derive(Serialize)]
#[serde(tag = "dtype", rename_all = "lowercase")]
enum OutputData {
    Float32 {
        data: Vec<f32>,
        /// Lossless companion for signed zero and NaN/Inf (JSON numbers cannot encode them).
        bits: Vec<u32>,
    },
    Int64 {
        data: Vec<i64>,
    },
}

impl OutputTensor {
    fn materialize(name: &str, value: &DynValue) -> Result<Self> {
        let (shape, tensor) = match value.dtype() {
            ValueType::Tensor {
                ty: TensorElementType::Float32,
                ..
            } => {
                let (shape, data) = value.try_extract_tensor::<f32>()?;
                let data = data.to_vec();
                (
                    shape.to_vec(),
                    OutputData::Float32 {
                        data,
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
                    OutputData::Int64 {
                        data: data.to_vec(),
                    },
                )
            }
            unsupported => bail!("output {name} has unsupported dtype/container: {unsupported:?}"),
        };
        Ok(Self {
            name: name.into(),
            shape,
            tensor,
        })
    }

    fn finite(&self) -> bool {
        match &self.tensor {
            OutputData::Float32 { data, .. } => data.iter().all(|value| value.is_finite()),
            OutputData::Int64 { .. } => true,
        }
    }

    fn capture_bits(&mut self) {
        if let OutputData::Float32 { data, bits } = &mut self.tensor {
            *bits = data.iter().map(|value| value.to_bits()).collect();
        }
    }

    fn bit_equal(&self, other: &Self) -> bool {
        self.name == other.name
            && self.shape == other.shape
            && match (&self.tensor, &other.tensor) {
                (
                    OutputData::Float32 { bits: left, .. },
                    OutputData::Float32 { bits: right, .. },
                ) => left == right,
                (OutputData::Int64 { data: left }, OutputData::Int64 { data: right }) => {
                    left == right
                }
                _ => false,
            }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.iterations > 0, "iterations must be positive");
    let total = args
        .warmups
        .checked_add(args.iterations)
        .context("iteration count overflow")?;
    tracing_subscriber::fmt()
        .with_env_filter(if args.diagnostics.is_some() {
            "info"
        } else {
            "warn"
        })
        .with_ansi(false)
        .with_writer(std::io::stderr)
        .init();
    let bundle: InputBundle = serde_json::from_slice(&std::fs::read(&args.inputs)?)
        .context("read named graph input tensors")?;
    ensure!(
        bundle.schema == "mesh-onnx.graph-inputs.v1",
        "unsupported input schema"
    );
    let mut names = BTreeSet::new();
    for input in &bundle.inputs {
        ensure!(
            names.insert(input.name.as_str()),
            "duplicate input tensor name"
        );
    }
    let input_values = bundle
        .inputs
        .into_iter()
        .map(InputTensor::into_value)
        .collect::<Result<Vec<_>>>()?;
    let options = SessionOptions {
        cpu_threads: args.cpu_threads,
        device: args.device,
        diagnostics: args.diagnostics.clone(),
    };
    let start = Instant::now();
    // No model-specific graph options: exercise exactly the public default policy.
    let mut graph = if let Some(optimization) = args.raw_cpu_optimization {
        ensure!(
            args.device == Device::Cpu,
            "raw CPU reference requires --device cpu"
        );
        let level = match optimization {
            CpuOptimization::Disabled => GraphOptimizationLevel::Disable,
            CpuOptimization::Basic => GraphOptimizationLevel::Level1,
            CpuOptimization::All => GraphOptimizationLevel::Level3,
        };
        let builder = if args.coreml_cpu_only {
            Session::builder()?
                .with_no_environment_execution_providers()
                .map_err(ort::Error::<()>::from)?
        } else {
            mesh_onnx::execution::cpu_session_builder()?
        };
        let mut builder = builder
            .with_intra_threads(args.cpu_threads)
            .map_err(ort::Error::<()>::from)?
            .with_optimization_level(level)
            .map_err(ort::Error::<()>::from)?;
        for dimension in &args.dimension {
            let (name, size) = dimension
                .split_once('=')
                .context("dimension requires name=size")?;
            let size: i64 = size.parse().context("invalid dimension size")?;
            ensure!(
                !name.is_empty() && size > 0,
                "dimension requires a name and positive size"
            );
            builder = builder
                .with_dimension_override(name, size)
                .map_err(ort::Error::<()>::from)?;
        }
        if args.coreml_cpu_only {
            #[cfg(all(feature = "coreml", target_os = "macos"))]
            {
                use ort::ep::{
                    CoreML,
                    coreml::{ComputeUnits, ModelFormat},
                };
                let provider = CoreML::default()
                    .with_model_format(ModelFormat::MLProgram)
                    .with_compute_units(ComputeUnits::CPUOnly)
                    .build()
                    .error_on_failure();
                builder = builder
                    .with_execution_providers([provider])
                    .map_err(ort::Error::<()>::from)?;
            }
            #[cfg(not(all(feature = "coreml", target_os = "macos")))]
            bail!("Core ML CPU reference requires macOS and --features coreml");
        }
        if let Some(path) = &args.diagnostics {
            std::fs::create_dir_all(path)?;
            builder = builder
                .with_profiling(path.join("raw_cpu"))
                .map_err(ort::Error::<()>::from)?;
        }
        Backend::Raw {
            session: Box::new(builder.commit_from_file(&args.model)?),
            coreml: args.coreml_cpu_only,
        }
    } else {
        Backend::Generic(Box::new(options.load(&args.model)?))
    };
    let load_ms = start.elapsed().as_secs_f64() * 1000.0;
    let declared_inputs = graph
        .inputs()
        .iter()
        .map(|value| {
            json!({
                "name":value.name(),"type":format!("{:?}",value.dtype()),
            })
        })
        .collect::<Vec<_>>();
    let declared_outputs = graph
        .outputs()
        .iter()
        .map(|value| {
            json!({
                "name":value.name(),"type":format!("{:?}",value.dtype()),
            })
        })
        .collect::<Vec<_>>();
    let mut warmup_ms = Vec::with_capacity(args.warmups);
    let mut samples_ms = Vec::with_capacity(args.iterations);
    let mut reference: Option<Vec<OutputTensor>> = None;
    let mut changed_outputs = Vec::new();
    let mut finite_outputs = true;
    let mut repeat_content_exact = true;
    for iteration in 0..total {
        // Borrow existing ORT values; input parsing/allocation is outside graph timing.
        let values = input_values
            .iter()
            .map(|(name, value)| (name.as_str(), value))
            .collect::<Vec<_>>();
        let start = Instant::now();
        let mut output = {
            let values = graph.run(values)?;
            values
                .iter()
                .map(|(name, value)| OutputTensor::materialize(name, &value))
                .collect::<Result<Vec<_>>>()?
        };
        // Includes device completion, extraction and copying EVERY graph output.
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        for tensor in &mut output {
            tensor.capture_bits();
        }
        if iteration < args.warmups {
            warmup_ms.push(elapsed_ms);
        } else {
            samples_ms.push(elapsed_ms);
        }
        finite_outputs &= output.iter().all(OutputTensor::finite);
        if let Some(expected) = &reference {
            let exact = expected.len() == output.len()
                && expected
                    .iter()
                    .zip(&output)
                    .all(|(left, right)| left.bit_equal(right));
            if !exact {
                repeat_content_exact = false;
                changed_outputs.push(json!({"iteration":iteration,"outputs":output}));
            }
        } else {
            reference = Some(output);
        }
    }
    let execution_info = graph.execution_info();
    let profiles = if args.diagnostics.is_some() {
        graph.end_profiling()?
    } else {
        Vec::new()
    };
    let report = json!({
        "schema":"mesh-onnx.graph-benchmark.v1",
        "model":args.model,"inputs":args.inputs,"input_metadata":bundle.metadata,
        "device":args.device,"cpu_threads":args.cpu_threads,
        "raw_cpu_optimization":args.raw_cpu_optimization.map(|level| format!("{level:?}")),
        "coreml_cpu_only":args.coreml_cpu_only,"dimension_overrides":args.dimension,
        "diagnostic":args.diagnostics.is_some(),"runtime":ort::info(),
        "load_ms":load_ms,"warmup_ms":warmup_ms,"samples_ms":samples_ms,
        "content":{"outputs":reference},"changed_outputs":changed_outputs,
        "finite_outputs":finite_outputs,"repeat_content_exact":repeat_content_exact,
        "declared_inputs":declared_inputs,"declared_outputs":declared_outputs,
        "execution_info":execution_info,"profiles":profiles,
        "timer":"graph-only: prebuilt named ORT inputs through extraction/copy of every original graph output; excludes input parsing/allocation, task preprocessing/postprocessing, loading, output validation and JSON serialization",
        "limits":"Graph timings are not complete-task or HTTP latency. Float32 bits preserve all values including nonfinite outputs that JSON numeric data represents as null. External orchestration must pin binary, source, model and input hashes and compare CPU/candidate quality.",
    });
    std::fs::write(&args.output, serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}
