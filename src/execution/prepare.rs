//! Prepare content-addressed Indra graphs without changing their public tensor IO.

mod tensor;
mod transform;

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use onnx_protobuf::{Message, ModelProto, StringStringEntryProto};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const VERSION: &str = "indra-ane-v2";

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(super) enum Precision {
    Fp32,
    Fp16,
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    version: String,
    source_sha256: String,
    artifact_sha256: String,
    precision: Precision,
}

pub(super) fn cache_root() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("ONNX_ANE_CACHE_DIR") {
        return Ok(path.into());
    }
    Ok(dirs::cache_dir()
        .context("locate ONNX ANE cache directory")?
        .join("mesh-onnx")
        .join(VERSION))
}

pub(super) fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub(super) fn prepare(path: &Path, precision: Precision) -> Result<PathBuf> {
    prepare_in(path, precision, &cache_root()?)
}

fn prepare_in(path: &Path, precision: Precision, root: &Path) -> Result<PathBuf> {
    let bytes = fs::read(path).with_context(|| format!("read ONNX graph {}", path.display()))?;
    let source_sha256 = digest(&bytes);
    let directory = root.join(format!("{source_sha256}-{precision:?}"));
    fs::create_dir_all(&directory).context("create prepared graph cache")?;
    let target = directory.join(path.file_name().context("model has no filename")?);
    let manifest_path = target.with_extension("manifest.json");
    if let (Ok(manifest), Ok(artifact)) = (fs::read(&manifest_path), fs::read(&target))
        && let Ok(manifest) = serde_json::from_slice::<Manifest>(&manifest)
        && manifest.version == VERSION
        && manifest.source_sha256 == source_sha256
        && manifest.precision == precision
        && manifest.artifact_sha256 == digest(&artifact)
    {
        return Ok(target);
    }
    let mut model = ModelProto::parse_from_bytes(&bytes).context("parse Indra ONNX graph")?;
    let graph = model.graph.as_mut().context("ONNX graph is missing")?;
    if matches!(
        path.file_stem().and_then(|p| p.to_str()),
        Some("rec" | "rec_cjk" | "rec_rtl" | "rec_world")
    ) {
        transform::prune_recognizer(graph)?;
    }
    if precision == Precision::Fp16 {
        transform::float16(graph)?;
    }
    model
        .metadata_props
        .retain(|property| property.key != "CACHE_KEY");
    model.metadata_props.push(StringStringEntryProto {
        key: "CACHE_KEY".into(),
        value: digest(format!("{VERSION}:{precision:?}:{source_sha256}").as_bytes()),
        ..StringStringEntryProto::default()
    });
    let artifact = model
        .write_to_bytes()
        .context("serialize prepared ONNX graph")?;
    let manifest = Manifest {
        version: VERSION.into(),
        source_sha256,
        artifact_sha256: digest(&artifact),
        precision,
    };
    atomic_write(&target, &artifact)?;
    atomic_write(&manifest_path, &serde_json::to_vec_pretty(&manifest)?)?;
    Ok(target)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut temporary =
        tempfile::NamedTempFile::new_in(path.parent().context("cache has no parent")?)?;
    temporary.write_all(bytes)?;
    temporary
        .persist(path)
        .map_err(|error| error.error)
        .context("install prepared ONNX graph")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_protobuf::{
        GraphProto, NodeProto, OperatorSetIdProto, TensorProto, TensorShapeProto, TypeProto,
        ValueInfoProto,
        tensor_shape_proto::{Dimension, dimension::Value},
        type_proto,
    };
    use protobuf::MessageField;

    fn value(name: &str) -> ValueInfoProto {
        ValueInfoProto {
            name: name.into(),
            type_: MessageField::some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: 1,
                    shape: MessageField::some(TensorShapeProto {
                        dim: vec![Dimension {
                            value: Some(Value::DimValue(9)),
                            ..Dimension::default()
                        }],
                        ..TensorShapeProto::default()
                    }),
                    ..type_proto::Tensor::default()
                })),
                ..TypeProto::default()
            }),
            ..ValueInfoProto::default()
        }
    }

    fn model() -> ModelProto {
        ModelProto {
            ir_version: 8,
            opset_import: vec![OperatorSetIdProto {
                version: 17,
                ..OperatorSetIdProto::default()
            }],
            graph: MessageField::some(GraphProto {
                name: "half-test".into(),
                input: vec![value("x")],
                output: vec![value("y")],
                initializer: vec![TensorProto {
                    name: "bias".into(),
                    data_type: 1,
                    float_data: vec![0.25],
                    ..TensorProto::default()
                }],
                node: vec![
                    NodeProto {
                        op_type: "Add".into(),
                        input: vec!["x".into(), "bias".into()],
                        output: vec!["biased".into()],
                        ..NodeProto::default()
                    },
                    NodeProto {
                        op_type: "HardSwish".into(),
                        input: vec!["biased".into()],
                        output: vec!["y".into()],
                        ..NodeProto::default()
                    },
                ],
                ..GraphProto::default()
            }),
            ..ModelProto::default()
        }
    }

    #[test]
    fn converted_graph_preserves_float_io_and_evaluates_hardswish() {
        use ort::{session::Session, value::Tensor};
        let mut converted = model();
        let mut reference = Session::builder()
            .unwrap()
            .commit_from_memory(&converted.write_to_bytes().unwrap())
            .unwrap();
        transform::float16(converted.graph.as_mut().unwrap()).unwrap();
        let mut candidate = Session::builder()
            .unwrap()
            .commit_from_memory(&converted.write_to_bytes().unwrap())
            .unwrap();
        let input = vec![-10.0_f32, -3., -2.5, -1., 0., 1., 2.5, 3., 10.];
        let expected = reference
            .run(ort::inputs![
                Tensor::from_array(([9], input.clone())).unwrap()
            ])
            .unwrap();
        let actual = candidate
            .run(ort::inputs![Tensor::from_array(([9], input)).unwrap()])
            .unwrap();
        let (shape, actual) = actual[0].try_extract_tensor::<f32>().unwrap();
        let (_, expected) = expected[0].try_extract_tensor::<f32>().unwrap();
        assert_eq!(shape.as_ref(), &[9]);
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(a, b)| a.is_finite() && (a - b).abs() < 0.005)
        );
        assert!(
            converted
                .graph
                .as_ref()
                .unwrap()
                .node
                .iter()
                .all(|node| node.op_type != "HardSwish")
        );
    }

    #[test]
    fn cache_identity_tracks_weights_and_recovers_corrupt_artifacts() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("toy.onnx");
        let cache = temp.path().join("cache");
        let mut model = model();
        fs::write(&source, model.write_to_bytes().unwrap()).unwrap();
        let first = prepare_in(&source, Precision::Fp16, &cache).unwrap();
        let valid = fs::read(&first).unwrap();
        assert_eq!(prepare_in(&source, Precision::Fp16, &cache).unwrap(), first);
        fs::write(&first, b"truncated").unwrap();
        assert_eq!(prepare_in(&source, Precision::Fp16, &cache).unwrap(), first);
        assert_eq!(fs::read(&first).unwrap(), valid);
        model.graph.as_mut().unwrap().initializer[0].float_data[0] = 0.5;
        fs::write(&source, model.write_to_bytes().unwrap()).unwrap();
        assert_ne!(prepare_in(&source, Precision::Fp16, &cache).unwrap(), first);
    }

    #[test]
    fn pruning_keeps_required_dependencies_and_rejects_changed_contract() {
        let mut graph = GraphProto {
            input: vec![value("x")],
            output: ["ids", "conf", "lengths", "topv"].map(value).to_vec(),
            node: [
                ("x", "shared"),
                ("shared", "ids"),
                ("shared", "conf"),
                ("x", "lengths"),
                ("x", "unused"),
                ("unused", "topv"),
            ]
            .map(|(input, output)| NodeProto {
                op_type: "Identity".into(),
                input: vec![input.into()],
                output: vec![output.into()],
                ..NodeProto::default()
            })
            .to_vec(),
            ..GraphProto::default()
        };
        transform::prune_recognizer(&mut graph).unwrap();
        assert_eq!(graph.output.len(), 3);
        assert_eq!(graph.node.len(), 4);
        assert_eq!(graph.node[0].output, ["shared"]);
        graph.output.pop();
        assert!(transform::prune_recognizer(&mut graph).is_err());
    }
}
