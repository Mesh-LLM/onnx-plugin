//! General ONNX sessions with optional shape specialization and bounded residency.
use super::{Device, GraphOptions, SessionOptions};
use anyhow::{Context, Result, ensure};
use ort::{
    session::{Session, SessionInputs, SessionOutputs},
    value::{Outlet, ValueType},
};
use serde::Serialize;
use std::{
    collections::{BTreeMap, VecDeque},
    path::{Path, PathBuf},
};
const MAX_SHAPES: usize = 32;
type Dimensions = Vec<(String, i64)>;

/// Configuration/residency facts. Core ML registration is not ANE placement proof.
#[derive(Debug, Serialize)]
pub struct ExecutionInfo {
    pub requested_device: Device,
    pub graph_options: GraphOptions,
    pub resident_specializations: usize,
    pub hardware_placement: &'static str,
}

/// A graph-agnostic ONNX execution session. No tokenizer, modality or output names
/// are assumed. CPU fallback is permitted; GPU execution is excluded on ANE.
pub struct Graph {
    prototype: Session,
    options: SessionOptions,
    graph_options: GraphOptions,
    path: PathBuf,
    cache_identity: Option<String>,
    specialized: VecDeque<(Dimensions, Session)>,
}
impl Graph {
    pub(super) fn load(
        options: &SessionOptions,
        path: &Path,
        graph_options: GraphOptions,
    ) -> Result<Self> {
        options.validate()?;
        #[cfg(all(feature = "coreml", target_os = "macos"))]
        let (path, cache_identity) = if options.device == Device::Ane {
            let (prepared, identity) = super::cache::prepare(path)?;
            (prepared, Some(identity))
        } else {
            (path.to_owned(), None)
        };
        #[cfg(not(all(feature = "coreml", target_os = "macos")))]
        let (path, cache_identity) = (path.to_owned(), None);
        let path = path.as_path();
        // Exact-shape sessions are created lazily. The prototype supplies input metadata.
        let prototype_options = if options.device == Device::Ane && graph_options.specialize_shapes
        {
            SessionOptions {
                device: Device::Cpu,
                diagnostics: None,
                ..options.clone()
            }
        } else {
            options.clone()
        };
        let prototype =
            prototype_options.build_session(path, &[], graph_options, cache_identity.as_deref())?;
        tracing::info!(graph = %path.display(), device = ?options.device, format = ?graph_options.format,
            "ONNX graph loaded; Core ML availability does not establish ANE placement");
        Ok(Self {
            prototype,
            options: options.clone(),
            graph_options,
            path: path.to_owned(),
            cache_identity,
            specialized: VecDeque::new(),
        })
    }
    pub fn inputs(&self) -> &[Outlet] {
        self.prototype.inputs()
    }
    pub fn outputs(&self) -> &[Outlet] {
        self.prototype.outputs()
    }
    pub fn execution_info(&self) -> ExecutionInfo {
        ExecutionInfo {
            requested_device: self.options.device,
            graph_options: self.graph_options,
            resident_specializations: self.specialized.len(),
            hardware_placement: if self.options.device == Device::Cpu {
                "cpu"
            } else {
                "unverified; inspect compute plans and hardware traces"
            },
        }
    }
    /// Stop diagnostic profiling and return the ORT trace paths. CoreML provider
    /// events identify executed partitions, not their actual hardware placement.
    pub fn end_profiling(&mut self) -> Result<Vec<String>> {
        ensure!(
            self.options.diagnostics.is_some(),
            "profiling was not enabled"
        );
        let mut paths = Vec::new();
        if self.options.device == Device::Cpu || !self.graph_options.specialize_shapes {
            paths.push(self.prototype.end_profiling()?);
        }
        for (_, session) in &mut self.specialized {
            paths.push(session.end_profiling()?);
        }
        Ok(paths)
    }
    pub fn run<'s, 'i, 'v: 'i, const N: usize>(
        &'s mut self,
        values: impl Into<SessionInputs<'i, 'v, N>>,
    ) -> Result<SessionOutputs<'s>> {
        let values = values.into();
        if self.options.device != Device::Ane || !self.graph_options.specialize_shapes {
            return Ok(self.prototype.run(values)?);
        }
        let dimensions = self.dimensions(&values)?;
        if let Some(index) = self
            .specialized
            .iter()
            .position(|(shape, _)| *shape == dimensions)
        {
            let entry = self
                .specialized
                .remove(index)
                .context("specialized session disappeared")?;
            self.specialized.push_back(entry);
        } else {
            let session = self.options.build_session(
                &self.path,
                &dimensions,
                self.graph_options,
                self.cache_identity.as_deref(),
            )?;
            if self.specialized.len() == MAX_SHAPES {
                self.specialized.pop_front();
            }
            self.specialized.push_back((dimensions, session));
        }
        Ok(self
            .specialized
            .back_mut()
            .context("specialized session missing")?
            .1
            .run(values)?)
    }
    fn dimensions<const N: usize>(&self, values: &SessionInputs<'_, '_, N>) -> Result<Dimensions> {
        let mut dimensions = BTreeMap::new();
        for (index, input) in self.prototype.inputs().iter().enumerate() {
            let value = match values {
                SessionInputs::ValueMap(entries) => entries
                    .iter()
                    .find(|(name, _)| name.as_ref() == input.name())
                    .map(|(_, value)| value),
                SessionInputs::ValueArray(entries) => entries.get(index),
                SessionInputs::ValueSlice(entries) => entries.get(index),
            }
            .with_context(|| format!("missing graph input {}", input.name()))?;
            let ValueType::Tensor {
                shape,
                dimension_symbols,
                ..
            } = input.dtype()
            else {
                return Ok(Vec::new()); // Non-tensor/anonymous/empty dimensions retain dynamic execution.
            };
            let actual = value
                .dtype()
                .tensor_shape()
                .context("input is not a tensor")?;
            if shape.len() != actual.len() {
                return Ok(Vec::new());
            } // Let ORT distinguish unknown rank from a true rank mismatch.
            for (index, (&expected, &size)) in shape.iter().zip(actual.iter()).enumerate() {
                if expected >= 0 {
                    ensure!(expected == size, "fixed input dimension changed");
                } else {
                    let name = &dimension_symbols[index];
                    if name.is_empty() || size <= 0 {
                        return Ok(Vec::new());
                    }
                    if let Some(previous) = dimensions.insert(name.clone(), size)
                        && previous != size
                    {
                        return Ok(Vec::new());
                    }
                }
            }
        }
        Ok(dimensions.into_iter().collect())
    }
}
