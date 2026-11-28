//! ONNX execution selection. ANE permits CPU fallback, but never GPU execution.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use ort::session::Session;
use serde::{Deserialize, Serialize};

mod graph;
pub(crate) use graph::Graph;
#[cfg(all(feature = "coreml", target_os = "macos"))]
mod prepare;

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

/// Options shared by every graph in an Indra pipeline.
#[derive(Clone, Debug)]
pub struct SessionOptions {
    pub threads: usize,
    pub device: Device,
    /// Diagnostic runs only: retain compiled Core ML models and write ORT traces.
    /// Leave unset when measuring latency.
    pub diagnostics: Option<PathBuf>,
}

impl SessionOptions {
    pub fn cpu(threads: usize) -> Self {
        Self {
            threads,
            device: Device::Cpu,
            diagnostics: None,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !(1..=256).contains(&self.threads) {
            bail!("threads must be between 1 and 256");
        }
        self.device.validate()
    }

    pub(crate) fn load(&self, path: &Path) -> Result<Graph> {
        Graph::load(self, path)
    }

    fn accelerates(&self, path: &Path) -> bool {
        self.device == Device::Ane
            && matches!(
                path.file_stem().and_then(|p| p.to_str()),
                Some("rec" | "rec_cjk" | "rec_rtl" | "rec_world")
            )
    }

    fn build_session(&self, path: &Path, dimensions: &[(String, i64)]) -> Result<Session> {
        self.validate()?;
        if !path.is_file() {
            bail!("model asset missing: {}", path.display());
        }
        let mut builder = Session::builder()?
            .with_intra_threads(self.threads)
            .map_err(ort::Error::<()>::from)?
            .with_memory_pattern(false)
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
                .with_profiling(directory.join(profile_stem(path, dimensions)?))
                .map_err(ort::Error::<()>::from)?;
        }
        #[cfg(all(feature = "coreml", target_os = "macos"))]
        if self.accelerates(path) {
            use ort::ep::{
                CoreML,
                coreml::{ComputeUnits, ModelFormat},
            };
            let mut coreml = CoreML::default()
                // Prepared graphs use FP16 internally and retain FP32 public IO.
                .with_model_format(ModelFormat::MLProgram)
                .with_compute_units(ComputeUnits::CPUAndNeuralEngine);
            let cache = if let Some(directory) = &self.diagnostics {
                directory
                    .join("models")
                    .join(profile_stem(path, dimensions)?)
            } else {
                path.parent()
                    .context("prepared graph has no parent")?
                    .join("coreml")
                    .join(prepare::digest(ort::info().as_bytes()))
                    .join(prepare::digest(&serde_json::to_vec(dimensions)?))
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
                .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level1)
                .map_err(ort::Error::<()>::from)?
                // Every Indra adapter submits a single image/line at a time.
                .with_dimension_override("B", 1)
                .map_err(ort::Error::<()>::from)?
                .with_execution_providers([provider])
                .map_err(ort::Error::<()>::from)?;
            return builder
                .commit_from_file(path)
                .with_context(|| format!("load specialized ONNX graph {} on ANE", path.display()));
        }
        builder
            .commit_from_file(path)
            .with_context(|| format!("load ONNX graph {} on {:?}", path.display(), self.device))
    }
}

fn profile_stem(path: &Path, dimensions: &[(String, i64)]) -> Result<String> {
    let stem = path
        .file_stem()
        .context("graph has no stem")?
        .to_str()
        .context("graph name must be UTF-8")?;
    if dimensions.is_empty() {
        return Ok(stem.to_owned());
    }
    #[cfg(all(feature = "coreml", target_os = "macos"))]
    {
        Ok(format!(
            "{stem}__{}",
            prepare::digest(&serde_json::to_vec(dimensions)?)
        ))
    }
    #[cfg(not(all(feature = "coreml", target_os = "macos")))]
    anyhow::bail!("specialized diagnostics require macOS Core ML")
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
