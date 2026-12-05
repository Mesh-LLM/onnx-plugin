//! ONNX execution selection. ANE permits CPU fallback, but never GPU execution.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use ort::session::Session;
use serde::{Deserialize, Serialize};

mod cpu;
#[doc(hidden)]
pub use cpu::cpu_session_builder;
mod graph;
pub use graph::{ExecutionInfo, Graph};
#[cfg(all(feature = "coreml", target_os = "macos"))]
mod attention;
#[cfg(all(feature = "coreml", target_os = "macos"))]
pub(crate) mod cache;
#[cfg(all(feature = "coreml", target_os = "macos"))]
#[doc(hidden)]
pub mod compact_attention;
#[cfg(all(feature = "coreml", target_os = "macos"))]
mod compact_cache;
#[cfg(all(feature = "coreml", target_os = "macos"))]
#[doc(hidden)]
pub mod compact_decoder;
#[cfg(all(feature = "coreml", target_os = "macos"))]
#[doc(hidden)]
pub mod coreml_program;
#[cfg(all(feature = "coreml", target_os = "macos"))]
#[doc(hidden)]
pub mod direct_ane;
#[cfg(all(feature = "coreml", target_os = "macos"))]
mod layer_norm;
#[cfg(all(feature = "coreml", target_os = "macos"))]
mod long_attention;
#[cfg(all(feature = "coreml", target_os = "macos"))]
mod normalize;
#[cfg(all(feature = "coreml", target_os = "macos"))]
#[doc(hidden)]
pub mod packed_sequence;
#[cfg(all(feature = "coreml", target_os = "macos"))]
mod precision;
#[cfg(all(feature = "coreml", target_os = "macos"))]
mod safety;
#[cfg(all(feature = "coreml", target_os = "macos"))]
mod skip_layer_norm;
#[cfg(all(feature = "coreml", target_os = "macos"))]
#[doc(hidden)]
pub mod temporal_attention;

/// Resolved generic compiler policy. This does not establish hardware placement.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PreparationInfo {
    #[serde(default)]
    pub source_graph_bytes: usize,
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
            source_graph_bytes: 0,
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
        coreml_cpu_control_requested()?;
        if !(1..=256).contains(&self.cpu_threads) {
            bail!("cpu_threads must be between 1 and 256");
        }
        self.device.validate()
    }

    pub(super) fn coreml_cpu_only_control(&self) -> Result<bool> {
        Ok(coreml_cpu_control_requested()? && self.device == Device::Ane)
    }

    /// Benchmark-only configured policy. This does not prove provider coverage.
    #[cfg(feature = "coreml-cpu-control")]
    pub fn coreml_control_info(&self) -> Result<serde_json::Value> {
        let cpu_only = self.coreml_cpu_only_control()?;
        Ok(serde_json::json!({
            "coreml_cpu_only_control":cpu_only,"frontend_device":self.device,
            "feature_enabled":true,
            "compute_units":if self.device == Device::Ane {Some(if cpu_only {"CPUOnly"} else {"CPUAndNeuralEngine"})} else {None},
            "resolved_policy_device":if cpu_only {Device::Cpu} else {self.device},
            "cache_namespace":if cpu_only {"cpu-only-control"} else {"default"},
            "gpu_enabled":false,
            "scope":"Configured policy only; CPUOnly excludes ANE/GPU, ORT CPU fallback remains enabled, and provider partition coverage requires separate diagnostics"
        }))
    }

    /// Load any ONNX graph with CPU or best-effort CPU+ANE execution.
    /// Original graph files and tensor contracts are preserved. Cached copies may
    /// embed external tensor bytes so Core ML can resolve initializers.
    pub fn load(&self, path: &Path) -> Result<Graph> {
        self.load_with_options(path, GraphOptions::default())
    }

    pub fn load_with_options(&self, path: &Path, graph: GraphOptions) -> Result<Graph> {
        Graph::load(self, path, graph, &[], false)
    }

    /// A private consumer that reads outputs by name may declare the subset it
    /// needs. The compiler may eliminate work exclusive to other outputs.
    pub(crate) fn load_for_outputs(
        &self,
        path: &Path,
        outputs: &'static [&'static str],
    ) -> Result<Graph> {
        Graph::load(self, path, GraphOptions::default(), outputs, false)
    }

    #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn load_coreml_cpu_fallback(&self, path: &Path) -> Result<Graph> {
        Graph::load(self, path, GraphOptions::default(), &[], true)
    }

    fn build_session(
        &self,
        path: &Path,
        dimensions: &[(String, i64)],
        graph: GraphOptions,
        cache_identity: Option<&str>,
    ) -> Result<Session> {
        self.build_session_in(path, dimensions, graph, cache_identity, None, false)
    }

    fn build_session_in(
        &self,
        path: &Path,
        dimensions: &[(String, i64)],
        graph: GraphOptions,
        cache_identity: Option<&str>,
        provider_cache: Option<&Path>,
        prefer_coreml_cpu: bool,
    ) -> Result<Session> {
        self.validate()?;
        if !path.is_file() {
            bail!("model asset missing: {}", path.display());
        }
        let builder = match self.device {
            Device::Cpu => cpu_session_builder()?,
            Device::Ane => Session::builder()?
                .with_no_environment_execution_providers()
                .map_err(ort::Error::<()>::from)?,
        };
        let mut builder = builder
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
            use ort::ep::{CoreML, coreml::ModelFormat};
            let format = match graph.format {
                CoreMlFormat::NeuralNetwork => ModelFormat::NeuralNetwork,
                CoreMlFormat::MlProgram => ModelFormat::MLProgram,
            };
            let cpu_only_control = self.coreml_cpu_only_control()? || prefer_coreml_cpu;
            let mut coreml = CoreML::default()
                .with_model_format(format)
                .with_compute_units(coreml_compute_units(cpu_only_control));
            let cache = if let Some(cache) = provider_cache {
                cache.to_owned()
            } else if let Some(directory) = &self.diagnostics {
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
            let cache = coreml_control_cache(cache, cpu_only_control);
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
            let label = if cpu_only_control {
                "Core ML CPUOnly"
            } else {
                "ANE"
            };
            return builder.commit_from_file(path).with_context(|| {
                format!("load specialized ONNX graph {} on {label}", path.display())
            });
        }
        #[cfg(not(all(feature = "coreml", target_os = "macos")))]
        let _ = (graph, cache_identity, provider_cache, prefer_coreml_cpu);
        builder
            .commit_from_file(path)
            .with_context(|| format!("load ONNX graph {} on {:?}", path.display(), self.device))
    }
}

fn parse_coreml_cpu_control(
    value: Option<&std::ffi::OsStr>,
    feature_enabled: bool,
) -> Result<bool> {
    match value {
        None => Ok(false),
        Some(value) if value == "0" => Ok(false),
        Some(value) if value == "1" && feature_enabled => Ok(true),
        Some(value) if value == "1" => {
            bail!("ONNX_COREML_CPU_ONLY_CONTROL requires benchmark feature coreml-cpu-control")
        }
        Some(_) => {
            bail!("ONNX_COREML_CPU_ONLY_CONTROL accepts only 0 or 1; unset it for default policy")
        }
    }
}

fn coreml_cpu_control_requested() -> Result<bool> {
    parse_coreml_cpu_control(
        std::env::var_os("ONNX_COREML_CPU_ONLY_CONTROL").as_deref(),
        cfg!(feature = "coreml-cpu-control"),
    )
}

#[cfg(all(feature = "coreml", target_os = "macos"))]
fn coreml_compute_units(cpu_only_control: bool) -> ort::ep::coreml::ComputeUnits {
    if cpu_only_control {
        ort::ep::coreml::ComputeUnits::CPUOnly
    } else {
        ort::ep::coreml::ComputeUnits::CPUAndNeuralEngine
    }
}

#[cfg(all(feature = "coreml", target_os = "macos"))]
fn coreml_control_cache(cache: PathBuf, cpu_only_control: bool) -> PathBuf {
    if cpu_only_control {
        cache.join("cpu-only-control")
    } else {
        cache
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

    #[test]
    fn cpu_only_control_requires_exact_feature_gated_opt_in() {
        use std::ffi::OsStr;
        for feature in [false, true] {
            assert!(!parse_coreml_cpu_control(None, feature).unwrap());
            assert!(!parse_coreml_cpu_control(Some(OsStr::new("0")), feature).unwrap());
            for invalid in ["", "true", "2"] {
                assert!(parse_coreml_cpu_control(Some(OsStr::new(invalid)), feature).is_err());
            }
        }
        assert!(parse_coreml_cpu_control(Some(OsStr::new("1")), true).unwrap());
        assert!(parse_coreml_cpu_control(Some(OsStr::new("1")), false).is_err());
    }

    #[cfg(all(feature = "coreml", target_os = "macos"))]
    #[test]
    fn cpu_only_provider_cache_does_not_change_default_or_share_compiled_artifacts() {
        use ort::ep::coreml::ComputeUnits;
        assert_eq!(
            coreml_compute_units(false),
            ComputeUnits::CPUAndNeuralEngine
        );
        assert_eq!(coreml_compute_units(true), ComputeUnits::CPUOnly);
        for cache in [
            PathBuf::from("cache/model/runtime/shape"),
            PathBuf::from("diagnostics/models/model-shape"),
        ] {
            assert_eq!(coreml_control_cache(cache.clone(), false), cache);
            assert_eq!(
                coreml_control_cache(cache.clone(), true),
                cache.join("cpu-only-control")
            );
        }
    }
}
