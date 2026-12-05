//! Export a guarded private ONNX specialization using the Core ML provider.

use std::{fs, path::Path};

use anyhow::{Context, Result, ensure};
use objc2::rc::autoreleasepool;
use objc2_core_ml::{MLFeatureDescription, MLModel, MLMultiArrayDataType};
use objc2_foundation::{NSDictionary, NSString, NSURL};
use onnx_protobuf::ModelProto;
use ort::{
    ep::{
        CoreML,
        coreml::{ComputeUnits, ModelFormat},
    },
    session::{Session, builder::GraphOptimizationLevel},
    value::{Outlet, TensorElementType, ValueType},
};
use protobuf::Message;

use crate::execution::{Device, coreml_program, precision};

use super::{Backend, Port, Program};

#[cfg(test)]
mod tests;

impl Backend {
    /// Compile a fixed-shape graph whose private FP16 computation has been
    /// qualified by the caller. This does not modify the source ONNX bundle.
    pub fn compile_onnx_fp16(
        &self,
        source: &[u8],
        scratch: &Path,
        native_cache: &Path,
    ) -> Result<Program> {
        let mut candidate =
            ModelProto::parse_from_bytes(source).context("parse private ONNX graph")?;
        precision::lower_private_fp16(&mut candidate)?;
        let export = tempfile::Builder::new()
            .prefix("coreml-export-")
            .tempdir_in(scratch)?;
        let graph = export.path().join("candidate.onnx");
        let provider_cache = export.path().join("provider");
        fs::write(&graph, candidate.write_to_bytes()?)?;
        drop(candidate);
        fs::create_dir(&provider_cache)?;
        let cpu_only = self.export_device == Device::Cpu;
        let provider = CoreML::default()
            .with_model_format(ModelFormat::MLProgram)
            .with_compute_units(if cpu_only {
                ComputeUnits::CPUOnly
            } else {
                ComputeUnits::CPUAndNeuralEngine
            })
            .with_static_input_shapes(true)
            .with_model_cache_dir(
                provider_cache
                    .to_str()
                    .context("cache path must be UTF-8")?,
            )
            .build()
            .error_on_failure();
        let session = Session::builder()?
            .with_no_environment_execution_providers()
            .map_err(ort::Error::<()>::from)?
            .with_intra_threads(1)
            .map_err(ort::Error::<()>::from)?
            .with_disable_cpu_fallback()
            .map_err(ort::Error::<()>::from)?
            .with_optimization_level(GraphOptimizationLevel::Level1)
            .map_err(ort::Error::<()>::from)?
            .with_execution_providers([provider])
            .map_err(ort::Error::<()>::from)?
            .commit_from_file(graph)
            .context("export a complete Core ML partition")?;
        let compiled =
            coreml_program::only_ort_partition(&provider_cache)?.join(coreml_program::ORT_COMPILED);
        let inputs = signature(session.inputs())?;
        let outputs = signature(session.outputs())?;
        verify_model(&compiled, &inputs, &outputs)?;
        drop(session);
        let ports = |tensors: &[Tensor]| tensors.iter().map(Tensor::port).collect::<Result<_>>();
        // SAFETY: ORT exported a complete single partition in an isolated
        // directory. The system model description confirmed every name,
        // element type and dimension against the fixed ONNX boundary.
        let dispatch = if cpu_only {
            Backend::compile_cpu_words
        } else {
            Backend::compile
        };
        let mut program = unsafe {
            dispatch(
                self,
                &compiled.join("model.mil"),
                native_cache,
                ports(&inputs)?,
                ports(&outputs)?,
            )
        }?;
        program._export = Some(export);
        Ok(program)
    }
}

struct Tensor {
    name: String,
    shape: Vec<usize>,
    elements: usize,
}

impl Tensor {
    fn port(&self) -> Result<Port> {
        Port::new(&self.name, self.elements)
    }
}

fn signature(outlets: &[Outlet]) -> Result<Vec<Tensor>> {
    outlets
        .iter()
        .map(|outlet| {
            let ValueType::Tensor {
                ty: TensorElementType::Float16,
                shape,
                ..
            } = outlet.dtype()
            else {
                anyhow::bail!("native ONNX partition requires FP16 ports");
            };
            let shape = shape
                .iter()
                .map(|&dim| usize::try_from(dim))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            ensure!(
                !shape.is_empty() && shape.iter().all(|&dim| dim > 0),
                "native ONNX partition requires positive fixed dimensions"
            );
            let elements = shape
                .iter()
                .try_fold(1usize, |total, dim| total.checked_mul(*dim))
                .context("native ONNX tensor size overflows")?;
            Ok(Tensor {
                name: outlet.name().into(),
                shape,
                elements,
            })
        })
        .collect()
}

fn verify_model(package: &Path, inputs: &[Tensor], outputs: &[Tensor]) -> Result<()> {
    let path = package
        .to_str()
        .context("compiled Core ML path must be UTF-8")?;
    autoreleasepool(|_| {
        let url = NSURL::fileURLWithPath_isDirectory(&NSString::from_str(path), true);
        // SAFETY: The URL identifies the trusted, complete local partition
        // produced above. The model and dictionaries retain their contents.
        let (features, predictions) = unsafe {
            let model = MLModel::modelWithContentsOfURL_error(&url).map_err(|error| {
                anyhow::anyhow!(
                    "inspect compiled Core ML model: {}",
                    error.localizedDescription()
                )
            })?;
            let description = model.modelDescription();
            (
                description.inputDescriptionsByName(),
                description.outputDescriptionsByName(),
            )
        };
        verify_tensors(&features, inputs)?;
        verify_tensors(&predictions, outputs)
    })
}

fn verify_tensors(
    descriptions: &NSDictionary<NSString, MLFeatureDescription>,
    tensors: &[Tensor],
) -> Result<()> {
    ensure!(
        descriptions.count() == tensors.len(),
        "Core ML partition signature has a different arity"
    );
    for tensor in tensors {
        let port = descriptions
            .objectForKey(&NSString::from_str(&tensor.name))
            .with_context(|| format!("Core ML partition has no port {}", tensor.name))?;
        // SAFETY: The port is a retained system model feature description.
        let (optional, data_type, shape) = unsafe {
            let constraint = port
                .multiArrayConstraint()
                .context("Core ML port is not a tensor")?;
            (port.isOptional(), constraint.dataType(), constraint.shape())
        };
        ensure!(
            !optional
                && data_type == MLMultiArrayDataType::Float16
                && shape.count() == tensor.shape.len()
                && shape
                    .iter()
                    .zip(&tensor.shape)
                    .all(|(actual, &dim)| usize::try_from(actual.integerValue()) == Ok(dim)),
            "Core ML partition port {} has a different type or shape",
            tensor.name
        );
    }
    Ok(())
}
