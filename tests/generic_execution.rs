#![cfg(all(feature = "coreml", target_os = "macos"))]
//! Exercises the public tensor API with arbitrary IO names and batch sizes.
use mesh_onnx::execution::{Device, GraphOptions, SessionOptions};
use onnx_protobuf::{
    GraphProto, Message, ModelProto, NodeProto, OperatorSetIdProto, StringStringEntryProto,
    TensorProto, TensorShapeProto, TypeProto, ValueInfoProto,
    tensor_shape_proto::{Dimension, dimension},
    type_proto,
};
use ort::value::Tensor;
use protobuf::{EnumOrUnknown, MessageField};
use std::path::Path;

fn tensor_info(name: &str) -> ValueInfoProto {
    ValueInfoProto {
        name: name.into(),
        type_: MessageField::some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: 1,
                shape: MessageField::some(TensorShapeProto {
                    dim: vec![
                        Dimension {
                            value: Some(dimension::Value::DimParam("items".into())),
                            ..Default::default()
                        },
                        Dimension {
                            value: Some(dimension::Value::DimValue(4)),
                            ..Default::default()
                        },
                        Dimension {
                            value: Some(dimension::Value::DimValue(16)),
                            ..Default::default()
                        },
                        Dimension {
                            value: Some(dimension::Value::DimValue(16)),
                            ..Default::default()
                        },
                    ],
                    ..Default::default()
                }),
                ..Default::default()
            })),
            ..Default::default()
        }),
        ..Default::default()
    }
}
fn model(external: bool) -> ModelProto {
    let weights = TensorProto {
        name: "kernel".into(),
        dims: vec![4, 4, 1, 1],
        data_type: 1,
        float_data: if external { vec![] } else { vec![0.125; 16] },
        data_location: EnumOrUnknown::from_i32(if external { 1 } else { 0 }),
        external_data: if external {
            vec![StringStringEntryProto {
                key: "location".into(),
                value: "weights.bin".into(),
                ..Default::default()
            }]
        } else {
            vec![]
        },
        ..Default::default()
    };
    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            version: 17,
            ..Default::default()
        }],
        graph: MessageField::some(GraphProto {
            name: "arbitrary_tensor_graph".into(),
            input: vec![tensor_info("photos")],
            output: vec![tensor_info("scores")],
            initializer: vec![weights],
            node: vec![
                NodeProto {
                    op_type: "Conv".into(),
                    input: vec!["photos".into(), "kernel".into()],
                    output: vec!["features".into()],
                    ..Default::default()
                },
                NodeProto {
                    op_type: "Relu".into(),
                    input: vec!["features".into()],
                    output: vec!["activated".into()],
                    ..Default::default()
                },
                NodeProto {
                    op_type: "Conv".into(),
                    input: vec!["activated".into(), "kernel".into()],
                    output: vec!["projected".into()],
                    ..Default::default()
                },
                NodeProto {
                    op_type: "Sin".into(),
                    input: vec!["projected".into()],
                    output: vec!["scores".into()],
                    ..Default::default()
                },
            ],
            ..Default::default()
        }),
        ..Default::default()
    }
}
fn save(path: &Path, external: bool) {
    std::fs::write(path, model(external).write_to_bytes().unwrap()).unwrap();
    if external {
        std::fs::write(
            path.with_file_name("weights.bin"),
            [0.125_f32.to_le_bytes(); 16].concat(),
        )
        .unwrap();
    }
}
fn check(graph: &mut mesh_onnx::execution::Graph, batch: usize) {
    let outputs=graph.run(ort::inputs!["photos"=>Tensor::from_array(([batch,4,16,16],vec![0.25_f32;batch*4*16*16])).unwrap()]).unwrap();
    let (shape, data) = outputs["scores"].try_extract_tensor::<f32>().unwrap();
    assert_eq!(shape.as_ref(), [batch as i64, 4, 16, 16]);
    assert!(
        data.iter()
            .all(|x| x.is_finite() && (*x - 0.0625_f32.sin()).abs() < 0.001)
    );
}
#[test]
fn cpu_accepts_unrelated_rec_filename_external_weights_and_batches() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("rec.onnx");
    save(&path, true);
    let mut graph = SessionOptions::cpu(2).load(&path).unwrap();
    assert_eq!(graph.inputs()[0].name(), "photos");
    assert_eq!(graph.outputs()[0].name(), "scores");
    check(&mut graph, 2);
    check(&mut graph, 3);
}

#[test]
fn ane_request_resolves_integer_only_graph_to_original_optimized_cpu() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("arbitrary_postprocessor.onnx");
    let integer_info = |name| {
        let mut info = tensor_info(name);
        if let Some(type_proto::Value::TensorType(tensor)) =
            info.type_.as_mut().unwrap().value.as_mut()
        {
            tensor.elem_type = 7;
            tensor.shape.as_mut().unwrap().dim = vec![Dimension {
                value: Some(dimension::Value::DimValue(2)),
                ..Default::default()
            }];
        }
        info
    };
    let source = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            version: 17,
            ..Default::default()
        }],
        graph: MessageField::some(GraphProto {
            input: vec![integer_info("ids")],
            output: vec![integer_info("result")],
            node: vec![NodeProto {
                op_type: "Identity".into(),
                input: vec!["ids".into()],
                output: vec!["result".into()],
                ..Default::default()
            }],
            ..Default::default()
        }),
        ..Default::default()
    }
    .write_to_bytes()
    .unwrap();
    std::fs::write(&path, &source).unwrap();
    let mut graph = SessionOptions {
        device: Device::Ane,
        ..SessionOptions::cpu(2)
    }
    .load(&path)
    .unwrap();
    let info = graph.execution_info();
    assert_eq!(info.requested_device, Device::Ane);
    assert_eq!(info.resolved_device, Device::Cpu);
    assert_eq!(info.hardware_placement, "cpu");
    assert!(!info.graph_options.specialize_shapes);
    let values = graph
        .run(ort::inputs!["ids" => Tensor::from_array(([2], vec![42_i64,7])).unwrap()])
        .unwrap();
    assert_eq!(
        values["result"].try_extract_tensor::<i64>().unwrap().1,
        [42, 7]
    );
    assert_eq!(std::fs::read(path).unwrap(), source);
}
#[test]
#[ignore = "requires local Core ML/ANE; CPU fallback and partition execution are checked explicitly"]
fn ane_accepts_arbitrary_names_batches_external_weights_and_cpu_fallback() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("rec.onnx");
    save(&path, true);
    let options = SessionOptions {
        device: Device::Ane,
        diagnostics: Some(temp.path().join("profiles")),
        ..SessionOptions::cpu(2)
    };
    let mut graph = options
        .load_with_options(
            &path,
            GraphOptions {
                specialize_shapes: true,
                ..Default::default()
            },
        )
        .unwrap();
    check(&mut graph, 2);
    check(&mut graph, 3);
    check(&mut graph, 2);
    assert_eq!(graph.execution_info().resident_specializations, 2);
    let traces = graph.end_profiling().unwrap();
    let mut providers = std::collections::BTreeSet::new();
    for trace in traces {
        let events: serde_json::Value =
            serde_json::from_slice(&std::fs::read(trace).unwrap()).unwrap();
        for event in events.as_array().unwrap() {
            if let Some(provider) = event["args"]["provider"].as_str() {
                providers.insert(provider.to_owned());
            }
        }
    }
    assert!(providers.contains("CoreMLExecutionProvider"));
    assert!(providers.contains("CPUExecutionProvider"));
    assert!(!providers.iter().any(|name| name.contains("GPU")));
    // Updating only a sibling weights file must not reuse the old compiled graph.
    std::fs::write(
        path.with_file_name("weights.bin"),
        [0.25_f32.to_le_bytes(); 16].concat(),
    )
    .unwrap();
    let mut reloaded = SessionOptions {
        device: Device::Ane,
        ..SessionOptions::cpu(2)
    }
    .load(&path)
    .unwrap();
    let output=reloaded.run(ort::inputs!["photos"=>Tensor::from_array(([2,4,16,16],vec![0.25_f32;2*4*16*16])).unwrap()]).unwrap();
    let (_, data) = output["scores"].try_extract_tensor::<f32>().unwrap();
    assert!(data.iter().all(|x| (*x - 0.25_f32.sin()).abs() < 0.001));
}

#[test]
#[ignore = "requires local Core ML; verifies changed inline weights with a reused diagnostics directory"]
fn diagnostic_cache_invalidation_ignores_a_reused_model_cache_key() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("arbitrary.onnx");
    let mut source = model(false);
    source.metadata_props.push(StringStringEntryProto {
        key: "CACHE_KEY".into(),
        value: "fixed".into(),
        ..Default::default()
    });
    std::fs::write(&path, source.write_to_bytes().unwrap()).unwrap();
    let options = SessionOptions {
        device: Device::Ane,
        diagnostics: Some(dir.path().join("diagnostics")),
        ..SessionOptions::cpu(2)
    };
    let mut first = options.load(&path).unwrap();
    check(&mut first, 2);
    let first_trace = first.end_profiling().unwrap();
    drop(first);
    source.graph.as_mut().unwrap().initializer[0]
        .float_data
        .fill(0.25);
    std::fs::write(&path, source.write_to_bytes().unwrap()).unwrap();
    let mut second = options.load(&path).unwrap();
    let output=second.run(ort::inputs!["photos"=>Tensor::from_array(([2,4,16,16],vec![0.25_f32;2*4*16*16])).unwrap()]).unwrap();
    let (_, values) = output["scores"].try_extract_tensor::<f32>().unwrap();
    assert!(values.iter().all(|x| (*x - 0.25_f32.sin()).abs() < 0.001));
    drop(output);
    let second_trace = second.end_profiling().unwrap();
    assert_ne!(first_trace, second_trace);
}
