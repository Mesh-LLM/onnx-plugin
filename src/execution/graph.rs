//! General ONNX sessions with optional shape specialization and bounded residency.
use super::{Device, GraphOptions, PreparationInfo, SessionOptions};
use anyhow::{Context, Result, ensure};
use ort::{
    session::{Session, SessionInputs, SessionOutputs},
    value::{Outlet, ValueType},
};
use serde::Serialize;
use std::{
    collections::{BTreeMap, VecDeque},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
const MAX_SHAPES: usize = 32;
static NEXT_DIAGNOSTIC_ID: AtomicU64 = AtomicU64::new(0);
#[cfg(all(test, feature = "coreml", target_os = "macos"))]
mod tests;
type Dimensions = Vec<(String, i64)>;

fn run_borrowed<'s, const N: usize>(
    session: &'s mut Session,
    inputs: &SessionInputs<'_, '_, N>,
) -> ort::Result<SessionOutputs<'s>> {
    match inputs {
        SessionInputs::ValueMap(entries) => session.run(
            entries
                .iter()
                .map(|(name, value)| (name.as_ref(), value.view()))
                .collect::<Vec<_>>(),
        ),
        SessionInputs::ValueArray(entries) => session.run(entries.as_slice()),
        SessionInputs::ValueSlice(entries) => session.run(*entries),
    }
}

enum CpuTarget<'s> {
    Reuse(&'s mut Session),
    Lazy {
        slot: &'s mut Option<Session>,
        path: &'s Path,
        options: SessionOptions,
        graph: GraphOptions,
    },
}

fn run_cpu<'s, const N: usize>(
    target: CpuTarget<'s>,
    inputs: &SessionInputs<'_, '_, N>,
) -> Result<SessionOutputs<'s>> {
    match target {
        CpuTarget::Reuse(session) => Ok(run_borrowed(session, inputs)?),
        CpuTarget::Lazy {
            slot,
            path,
            options,
            graph,
        } => {
            if slot.is_none() {
                *slot =
                    Some(options.build_session(path, &[], graph, Some("original-cpu-fallback"))?);
            }
            Ok(run_borrowed(
                slot.as_mut().context("original CPU fallback missing")?,
                inputs,
            )?)
        }
    }
}

fn nonfinite_output(outputs: &SessionOutputs<'_>) -> Result<Option<String>> {
    #[cfg(all(feature = "coreml", target_os = "macos"))]
    {
        match super::safety::inspect(outputs)? {
            super::safety::Check::Finite => Ok(None),
            super::safety::Check::Nonfinite(name) => Ok(Some(name)),
            super::safety::Check::Unchecked(name) => {
                anyhow::bail!("accelerated output has an unchecked type: {name}")
            }
        }
    }
    #[cfg(not(all(feature = "coreml", target_os = "macos")))]
    {
        let _ = outputs;
        anyhow::bail!("ANE finite-output checking is unavailable in this build")
    }
}

fn guarded_run<'s, const N: usize>(
    candidate: &'s mut Session,
    cpu: CpuTarget<'s>,
    inputs: &SessionInputs<'_, '_, N>,
    dimensions: Dimensions,
    cpu_shapes: &mut BTreeMap<Dimensions, String>,
    info: &mut FiniteGuardInfo,
) -> Result<SessionOutputs<'s>> {
    let outputs = run_borrowed(candidate, inputs)?;
    let Some(name) = nonfinite_output(&outputs)? else {
        info.last_device = Some(Device::Ane);
        return Ok(outputs);
    };
    drop(outputs);
    let reason = format!("accelerated {name}; original optimized CPU selected");
    tracing::warn!(%reason,"ONNX numerical fallback");
    if cpu_shapes.len() == MAX_SHAPES {
        cpu_shapes.pop_first();
    }
    cpu_shapes.insert(dimensions, reason.clone());
    info.nonfinite_retries += 1;
    info.cpu_routed_calls += 1;
    info.last_fallback_reason = Some(reason);
    info.last_device = Some(Device::Cpu);
    let outputs = run_cpu(cpu, inputs)?;
    if nonfinite_output(&outputs)?.is_none() {
        info.finite_recoveries += 1;
    } else {
        info.nonfinite_cpu_retry_results += 1;
    }
    Ok(outputs)
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct FiniteGuardInfo {
    pub nonfinite_retries: u64,
    pub finite_recoveries: u64,
    pub nonfinite_cpu_retry_results: u64,
    pub cpu_routed_calls: u64,
    pub last_device: Option<Device>,
    pub last_fallback_reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct CpuShapeRoute {
    pub dimensions: Vec<(String, i64)>,
    pub reason: String,
}

/// Configuration/residency facts. Core ML registration is not ANE placement proof.
#[derive(Debug, Serialize)]
pub struct ExecutionInfo {
    /// Calls attempted through this Graph, including calls that return errors.
    pub attempted_calls: u64,
    pub requested_device: Device,
    pub resolved_device: Device,
    pub coreml_cpu_only_control: bool,
    /// Configured units; provider partition coverage requires diagnostics.
    pub coreml_compute_units: Option<&'static str>,
    pub graph_options: GraphOptions,
    pub resident_specializations: usize,
    pub hardware_placement: &'static str,
    pub preparation: PreparationInfo,
    pub finite_guard: FiniteGuardInfo,
    pub cpu_shape_routes: Vec<CpuShapeRoute>,
    pub cpu_fallback_resident: bool,
}

/// A graph-agnostic ONNX execution session. No tokenizer, modality or output names
/// are assumed. CPU fallback is permitted; GPU execution is excluded on ANE.
pub struct Graph {
    prototype: Session,
    options: SessionOptions,
    graph_options: GraphOptions,
    path: PathBuf,
    cache_identity: Option<String>,
    #[cfg(all(feature = "coreml", target_os = "macos"))]
    attention_candidate: bool,
    specialized: VecDeque<(Dimensions, Session)>,
    preparation: PreparationInfo,
    resolved_device: Device,
    coreml_cpu_only_control: bool,
    original_path: PathBuf,
    cpu_fallback: Option<Session>,
    cpu_shapes: BTreeMap<Dimensions, String>,
    finite_guard: FiniteGuardInfo,
    attempted_calls: u64,
    diagnostic_receipt: Option<PathBuf>,
}
impl Graph {
    pub(super) fn load(
        options: &SessionOptions,
        path: &Path,
        mut graph_options: GraphOptions,
    ) -> Result<Self> {
        options.validate()?;
        let coreml_cpu_only_control = options.coreml_cpu_only_control()?;
        #[cfg(all(feature = "coreml", target_os = "macos"))]
        let (path, original_path, cache_identity, preparation, attention_candidate) =
            if options.device == Device::Ane {
                let (prepared, original, identity, info, attention_candidate) =
                    super::cache::prepare_ane(path, graph_options.format)?;
                graph_options.specialize_shapes &= info.shape_specialization;
                (
                    prepared,
                    original,
                    Some(identity),
                    info,
                    attention_candidate,
                )
            } else {
                (
                    path.to_owned(),
                    path.to_owned(),
                    None,
                    PreparationInfo::default(),
                    false,
                )
            };
        #[cfg(not(all(feature = "coreml", target_os = "macos")))]
        let (path, original_path, cache_identity, preparation) = {
            let _ = &mut graph_options;
            (
                path.to_owned(),
                path.to_owned(),
                None,
                PreparationInfo::default(),
            )
        };
        let resolved_device = if options.device == Device::Ane
            && (!preparation.coreml_candidate
                || !preparation.retry_safe
                || !preparation.outputs_checkable)
        {
            Device::Cpu
        } else {
            options.device
        };
        if resolved_device == Device::Cpu {
            graph_options.specialize_shapes = false;
        }
        let path = path.as_path();
        // Exact-shape sessions are created lazily. The prototype supplies input metadata.
        let prototype_options = if resolved_device == Device::Ane && graph_options.specialize_shapes
        {
            SessionOptions {
                device: Device::Cpu,
                diagnostics: None,
                ..options.clone()
            }
        } else {
            SessionOptions {
                device: resolved_device,
                ..options.clone()
            }
        };
        // Metadata comes from the original tensor contract. The CPU prototype
        // never executes a specialization and need not compile FP16 kernels.
        let prototype_path = if resolved_device == Device::Cpu || graph_options.specialize_shapes {
            original_path.as_path()
        } else {
            path
        };
        let prototype = prototype_options.build_session(
            prototype_path,
            &[],
            graph_options,
            cache_identity.as_deref(),
        )?;
        tracing::info!(graph = %prototype_path.display(), requested = ?options.device, resolved = ?resolved_device, format = ?graph_options.format,
            "ONNX graph loaded; Core ML availability does not establish ANE placement");
        Ok(Self {
            prototype,
            options: options.clone(),
            graph_options,
            path: path.to_owned(),
            cache_identity,
            #[cfg(all(feature = "coreml", target_os = "macos"))]
            attention_candidate,
            specialized: VecDeque::new(),
            preparation,
            resolved_device,
            coreml_cpu_only_control,
            original_path,
            cpu_fallback: None,
            cpu_shapes: BTreeMap::new(),
            finite_guard: FiniteGuardInfo::default(),
            attempted_calls: 0,
            diagnostic_receipt: options.diagnostics.as_ref().map(|directory| {
                directory.join(format!(
                    "graph-{}-{}.execution-info",
                    std::process::id(),
                    NEXT_DIAGNOSTIC_ID.fetch_add(1, Ordering::Relaxed)
                ))
            }),
        })
    }
    fn build_specialized_session(&self, dimensions: &[(String, i64)]) -> Result<Session> {
        #[cfg(all(feature = "coreml", target_os = "macos"))]
        if self.attention_candidate {
            let identity = self
                .cache_identity
                .as_deref()
                .context("attention preparation has no cache identity")?;
            let attempt = super::cache::specialize_long_attention(
                &self.path,
                &self.original_path,
                identity,
                dimensions,
            )
            .and_then(|variant| {
                variant
                    .map(|v| {
                        self.options.build_session(
                            &v.path,
                            dimensions,
                            self.graph_options,
                            Some(&v.identity),
                        )
                    })
                    .transpose()
            });
            match attempt {
                Ok(Some(session)) => return Ok(session),
                Ok(None) => {}
                Err(error) => {
                    tracing::debug!(%error, "using standard precision for this attention specialization")
                }
            }
        }
        self.options.build_session(
            &self.path,
            dimensions,
            self.graph_options,
            self.cache_identity.as_deref(),
        )
    }

    pub fn inputs(&self) -> &[Outlet] {
        self.prototype.inputs()
    }
    pub fn outputs(&self) -> &[Outlet] {
        self.prototype.outputs()
    }
    pub fn execution_info(&self) -> ExecutionInfo {
        let mut finite_guard = self.finite_guard.clone();
        if self.coreml_cpu_only_control {
            finite_guard.last_device = finite_guard.last_device.map(|_| Device::Cpu);
        }
        ExecutionInfo {
            attempted_calls: self.attempted_calls,
            requested_device: self.options.device,
            resolved_device: if self.coreml_cpu_only_control {
                Device::Cpu
            } else {
                self.resolved_device
            },
            coreml_cpu_only_control: self.coreml_cpu_only_control,
            coreml_compute_units: if self.coreml_cpu_only_control {
                Some("CPUOnly")
            } else if self.resolved_device == Device::Ane {
                Some("CPUAndNeuralEngine")
            } else {
                None
            },
            graph_options: self.graph_options,
            preparation: self.preparation.clone(),
            finite_guard,
            cpu_shape_routes: self
                .cpu_shapes
                .iter()
                .map(|(dimensions, reason)| CpuShapeRoute {
                    dimensions: dimensions.clone(),
                    reason: reason.clone(),
                })
                .collect(),
            cpu_fallback_resident: self.cpu_fallback.is_some()
                || self.resolved_device == Device::Cpu
                || (self.graph_options.specialize_shapes && self.options.diagnostics.is_none()),
            resident_specializations: self.specialized.len(),
            hardware_placement: if self.coreml_cpu_only_control {
                "CoreML CPUOnly control; no ANE/GPU permitted by provider policy; ORT CPU fallback remains enabled"
            } else if self.resolved_device == Device::Cpu {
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
        if let Some(session) = &mut self.cpu_fallback {
            paths.push(session.end_profiling()?);
        }
        Ok(paths)
    }
    pub fn run<'s, 'i, 'v: 'i, const N: usize>(
        &'s mut self,
        values: impl Into<SessionInputs<'i, 'v, N>>,
    ) -> Result<SessionOutputs<'s>> {
        self.attempted_calls += 1;
        let values = values.into();
        if self.resolved_device == Device::Cpu {
            self.finite_guard.last_device = Some(Device::Cpu);
            if self.options.device == Device::Ane {
                self.finite_guard.cpu_routed_calls += 1;
            }
            return Ok(self.prototype.run(values)?);
        }
        let dimensions = if self.graph_options.specialize_shapes {
            self.dimensions(&values)?
        } else {
            Vec::new()
        };
        let cpu_options = SessionOptions {
            device: Device::Cpu,
            ..self.options.clone()
        };
        let original_cpu = |slot| CpuTarget::Lazy {
            slot,
            path: &self.original_path,
            options: cpu_options.clone(),
            graph: self.graph_options,
        };
        if self.cpu_shapes.contains_key(&dimensions) {
            self.finite_guard.cpu_routed_calls += 1;
            self.finite_guard.last_device = Some(Device::Cpu);
            if self.graph_options.specialize_shapes && self.options.diagnostics.is_none() {
                return Ok(run_borrowed(&mut self.prototype, &values)?);
            }
            return run_cpu(original_cpu(&mut self.cpu_fallback), &values);
        }
        if !self.graph_options.specialize_shapes {
            return guarded_run(
                &mut self.prototype,
                original_cpu(&mut self.cpu_fallback),
                &values,
                dimensions,
                &mut self.cpu_shapes,
                &mut self.finite_guard,
            );
        }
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
            let session = self.build_specialized_session(&dimensions)?;
            if self.specialized.len() == MAX_SHAPES {
                self.specialized.pop_front();
            }
            self.specialized.push_back((dimensions.clone(), session));
        }
        let candidate = &mut self
            .specialized
            .back_mut()
            .context("specialized session missing")?
            .1;
        let cpu = if self.options.diagnostics.is_none() {
            CpuTarget::Reuse(&mut self.prototype)
        } else {
            original_cpu(&mut self.cpu_fallback)
        };
        guarded_run(
            candidate,
            cpu,
            &values,
            dimensions,
            &mut self.cpu_shapes,
            &mut self.finite_guard,
        )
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

impl Drop for Graph {
    fn drop(&mut self) {
        let Some(path) = &self.diagnostic_receipt else {
            return;
        };
        // A separate JSON receipt preserves routing counters for adapters that
        // own private Graphs. The distinct extension keeps existing ORT trace
        // readers from treating this object as an array of profiling events.
        // Never overwrite a receipt from another Graph or prior process.
        let write = || -> Result<()> {
            let file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)?;
            serde_json::to_writer_pretty(
                file,
                &serde_json::json!({
                    "schema": "mesh-onnx.graph-execution.v1",
                    "source_graph": self.original_path,
                    "prepared_graph": self.path,
                    "preparation_identity": self.cache_identity,
                    "execution": self.execution_info(),
                    "limits": "Final graph call/routing counters, not operator/device timing or hardware attribution. Retried requests can execute both candidate and original CPU. attempted_calls includes errors."
                }),
            )?;
            Ok(())
        };
        if let Err(error) = write() {
            tracing::warn!(receipt = %path.display(), %error, "could not save final ONNX execution counters");
        }
    }
}
