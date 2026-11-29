//! ONNX execution selection. ANE permits CPU fallback, but never GPU execution.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use ort::session::Session;
use serde::{Deserialize, Serialize};

mod graph;
pub use graph::{ExecutionInfo, Graph};
#[cfg(all(feature = "coreml", target_os = "macos"))]
mod attention;
#[cfg(all(feature = "coreml", target_os = "macos"))]
pub(crate) mod cache;
#[cfg(all(feature = "coreml", target_os = "macos"))]
mod layer_norm;
#[cfg(all(feature = "coreml", target_os = "macos"))]
mod normalize;
#[cfg(all(feature = "coreml", target_os = "macos"))]
mod precision;
#[cfg(all(feature = "coreml", target_os = "macos"))]
mod safety;
#[cfg(all(feature = "coreml", target_os = "macos"))]
mod skip_layer_norm;

/// Resolved generic compiler policy. This does not establish hardware placement.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PreparationInfo {
    pub normalized_nodes: usize,
    pub transformed_nodes: usize,
    pub inserted_casts: usize,
    pub precision: String,
    pub shape_specialization: bool,
    pub coreml_candidate: bool,
    pub retry_safe: bool,
    pub outputs_checkable: bool,
    pub reasons: Vec<String>,
}
impl Default for PreparationInfo {
    fn default() -> Self {
        Self {
            normalized_nodes: 0,
            transformed_nodes: 0,
            inserted_casts: 0,
            precision: "original".into(),
            shape_specialization: false,
            coreml_candidate: false,
            retry_safe: false,
            outputs_checkable: false,
            reasons: Vec::new(),
        }
    }
}

/// Core ML representation. NeuralNetwork permits Core ML's internal mixed precision;
/// MLProgram retains the precision encoded by the ONNX graph.
#[derive(Clone, Copy, Debug, Default, Serialize, Hash)]
#[serde(rename_all = "snake_case")]
pub enum CoreMlFormat {
    NeuralNetwork,
    #[default]
    MlProgram,
}

/// Per-graph policy supplied by an adapter, never inferred from the filename.
#[derive(Clone, Copy, Debug, Serialize, Hash)]
pub struct GraphOptions {
    pub format: CoreMlFormat,
    /// Specialize named, positive symbolic dimensions. Dynamic/anonymous inputs
    /// remain dynamic. Leave false for growing KV caches and control-flow models.
    pub specialize_shapes: bool,
    /// ORT CPU allocation planning. Defaults to the standard ORT setting (true).
    pub memory_pattern: bool,
}
impl Default for GraphOptions {
    fn default() -> Self {
        Self {
            format: CoreMlFormat::MlProgram,
            specialize_shapes: true,
            memory_pattern: true,
        }
    }
}

/// Requested execution backend; selecting ANE alone does not prove placement.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Device {
    #[default]
    Cpu,
    Ane,
}

impl Device {
    /// Reject unsupported explicit requests before acquiring model assets.
    pub fn validate(self) -> Result<()> {
        if self == Self::Ane && !cfg!(all(feature = "coreml", target_os = "macos")) {
            bail!("device = ane requires macOS and a build with --features coreml");
        }
        #[cfg(all(feature = "coreml", target_os = "macos"))]
        if self == Self::Ane {
            use ort::ep::ExecutionProvider;
            if !ort::ep::CoreML::default().is_available()? {
                bail!("device = ane requires an ONNX Runtime build with the Core ML provider");
            }
        }
        Ok(())
    }
}

/// Execution options shared by every ONNX task adapter.
#[derive(Clone, Debug)]
pub struct SessionOptions {
    pub cpu_threads: usize,
    pub device: Device,
    /// Diagnostic runs only: retain compiled Core ML models and write ORT traces.
    /// Leave unset when measuring latency.
    pub diagnostics: Option<PathBuf>,
}

impl SessionOptions {
    pub fn cpu(cpu_threads: usize) -> Self {
        Self {
            cpu_threads,
            device: Device::Cpu,
            diagnostics: None,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !(1..=256).contains(&self.cpu_threads) {
            bail!("cpu_threads must be between 1 and 256");
        }
        self.device.validate()
    }

    /// Load any ONNX graph with CPU or best-effort CPU+ANE execution.
    /// Original graph files and tensor contracts are preserved. Cached copies may
    /// embed external tensor bytes so Core ML can resolve initializers.
    pub fn load(&self, path: &Path) -> Result<Graph> {
        self.load_with_options(path, GraphOptions::default())
    }

    pub fn load_with_options(&self, path: &Path, graph: GraphOptions) -> Result<Graph> {
        Graph::load(self, path, graph)
    }

    fn build_session(
        &self,
        path: &Path,
        dimensions: &[(String, i64)],
        graph: GraphOptions,
        cache_identity: Option<&str>,
    ) -> Result<Session> {
        self.validate()?;
        if !path.is_file() {
            bail!("model asset missing: {}", path.display());
        }
        let mut builder = Session::builder()?
            .with_intra_threads(self.cpu_threads)
            .map_err(ort::Error::<()>::from)?
            .with_memory_pattern(graph.memory_pattern)
            .map_err(ort::Error::<()>::from)?;
        for (name, size) in dimensions {
            builder = builder
                .with_dimension_override(name, *size)
                .map_err(ort::Error::<()>::from)?;
        }
        if let Some(directory) = &self.diagnostics {
            std::fs::create_dir_all(directory).context("create ORT diagnostics directory")?;
            builder = builder
                .with_log_level(ort::logging::LogLevel::Info)
                .map_err(ort::Error::<()>::from)?
                .with_profiling(directory.join(profile_stem(
                    path,
                    dimensions,
                    graph,
                    cache_identity,
                )?))
                .map_err(ort::Error::<()>::from)?;
        }
        #[cfg(all(feature = "coreml", target_os = "macos"))]
        if self.device == Device::Ane {
            use ort::ep::{
                CoreML,
                coreml::{ComputeUnits, ModelFormat},
            };
            let format = match graph.format {
                CoreMlFormat::NeuralNetwork => ModelFormat::NeuralNetwork,
                CoreMlFormat::MlProgram => ModelFormat::MLProgram,
            };
            let mut coreml = CoreML::default()
                .with_model_format(format)
                .with_compute_units(ComputeUnits::CPUAndNeuralEngine);
            let cache = if let Some(directory) = &self.diagnostics {
                directory.join("models").join(profile_stem(
                    path,
                    dimensions,
                    graph,
                    cache_identity,
                )?)
            } else {
                cache::root()?
                    .join(cache_identity.context("Core ML cache identity missing")?)
                    .join(cache::digest(ort::info().as_bytes()))
                    .join(cache::digest(&serde_json::to_vec(&(
                        graph.format,
                        dimensions,
                    ))?))
            };
            std::fs::create_dir_all(&cache)?;
            let cache_lock = std::fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(cache.join("compile.lock"))?;
            cache_lock
                .lock()
                .context("lock Core ML compilation cache")?;
            coreml = coreml
                .with_model_cache_dir(cache.to_str().context("Core ML cache path must be UTF-8")?);
            let provider = coreml.build().error_on_failure();
            builder = builder
                // ORT workers have no work during synchronous Core ML calls.
                // Sleeping avoids competing with CPU fallback and Core ML's
                // own CPU work between small accelerator partitions.
                .with_intra_op_spinning(false)
                .map_err(ort::Error::<()>::from)?
                .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level1)
                .map_err(ort::Error::<()>::from)?
                .with_execution_providers([provider])
                .map_err(ort::Error::<()>::from)?;
            return builder
                .commit_from_file(path)
                .with_context(|| format!("load specialized ONNX graph {} on ANE", path.display()));
        }
        #[cfg(not(all(feature = "coreml", target_os = "macos")))]
        let _ = (graph, cache_identity);
        builder
            .commit_from_file(path)
            .with_context(|| format!("load ONNX graph {} on {:?}", path.display(), self.device))
    }
}

fn profile_stem(
    path: &Path,
    dimensions: &[(String, i64)],
    graph: GraphOptions,
    cache_identity: Option<&str>,
) -> Result<String> {
    use std::hash::{Hash, Hasher};
    let stem = path
        .file_stem()
        .context("graph has no stem")?
        .to_str()
        .context("graph name must be UTF-8")?;
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    path.hash(&mut hash);
    dimensions.hash(&mut hash);
    graph.hash(&mut hash);
    cache_identity.hash(&mut hash);
    Ok(format!("{stem}__{:016x}", hash.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_device_and_thread_requests_are_validated() {
        assert!(SessionOptions::cpu(0).validate().is_err());
        assert!(SessionOptions::cpu(257).validate().is_err());
        assert!(SessionOptions::cpu(4).validate().is_ok());
        assert_eq!(Device::default(), Device::Cpu);
        assert_eq!(
            Device::Ane.validate().is_ok(),
            cfg!(all(feature = "coreml", target_os = "macos"))
        );
        assert!(serde_json::from_str::<Device>("\"gpu\"").is_err());
    }
}
