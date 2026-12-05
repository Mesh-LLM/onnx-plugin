//! CPU session surrogates exercise retry/routing without claiming ANE execution.
use super::*;
use onnx_protobuf::{
    GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto, TensorShapeProto,
    TypeProto, ValueInfoProto,
    tensor_shape_proto::{Dimension, dimension},
    type_proto,
};
use ort::{session::builder::GraphOptimizationLevel, value::Tensor};
use protobuf::{Message, MessageField};

fn value(name: &str, kind: i32, shape: &[i64]) -> ValueInfoProto {
    ValueInfoProto {
        name: name.into(),
        type_: MessageField::some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: kind,
                shape: MessageField::some(TensorShapeProto {
                    dim: shape
                        .iter()
                        .map(|size| Dimension {
                            value: Some(dimension::Value::DimValue(*size)),
                            ..Default::default()
                        })
                        .collect(),
                    ..Default::default()
                }),
                ..Default::default()
            })),
            ..Default::default()
        }),
        ..Default::default()
    }
}
fn node(op: &str, inputs: &[&str], output: &str) -> NodeProto {
    NodeProto {
        op_type: op.into(),
        input: inputs.iter().map(|s| (*s).into()).collect(),
        output: vec![output.into()],
        ..Default::default()
    }
}
fn model(graph: GraphProto) -> ModelProto {
    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            version: 17,
            ..Default::default()
        }],
        graph: MessageField::some(graph),
        ..Default::default()
    }
}
fn cpu(model: &ModelProto) -> Result<Session> {
    Ok(crate::execution::cpu_session_builder()?
        .with_intra_threads(1)
        .map_err(ort::Error::<()>::from)?
        .with_optimization_level(GraphOptimizationLevel::Level1)
        .map_err(ort::Error::<()>::from)?
        .commit_from_memory(&model.write_to_bytes()?)?)
}
fn surrogate(original: &ModelProto, candidate: &ModelProto) -> Result<Graph> {
    Ok(Graph {
        prototype: cpu(original)?,
        options: SessionOptions {
            device: Device::Ane,
            ..SessionOptions::cpu(1)
        },
        graph_options: GraphOptions::default(),
        path: PathBuf::new(),
        cache_identity: None,
        attention_candidate: false,
        requested_outputs: &[],
        compact: None,
        specialized: VecDeque::from([(Vec::new(), cpu(candidate)?)]),
        preparation: PreparationInfo::default(),
        resolved_device: Device::Ane,
        coreml_cpu_only_control: false,
        original_path: PathBuf::new(),
        cpu_fallback: None,
        cpu_shapes: BTreeMap::new(),
        finite_guard: FiniteGuardInfo::default(),
        attempted_calls: 0,
        diagnostic_receipt: None,
    })
}

fn overflow_model() -> ModelProto {
    model(GraphProto {
        input: vec![value("x", 1, &[1, 1])],
        output: vec![value("result", 1, &[1, 1]), value("copy", 1, &[1, 1])],
        initializer: vec![
            TensorProto {
                name: "w1".into(),
                data_type: 1,
                dims: vec![1, 1],
                float_data: vec![512.],
                ..Default::default()
            },
            TensorProto {
                name: "w2".into(),
                data_type: 1,
                dims: vec![1, 1],
                float_data: vec![1. / 1024.],
                ..Default::default()
            },
        ],
        node: vec![
            node("MatMul", &["x", "w1"], "hidden"),
            node("Relu", &["hidden"], "active"),
            node("MatMul", &["active", "w2"], "result"),
            node("Identity", &["result"], "copy"),
        ],
        ..Default::default()
    })
}

#[test]
fn missing_specialized_artifact_routes_full_and_projected_graphs_to_the_original() -> Result<()> {
    let original = overflow_model();
    for requested_outputs in [&[][..], &["result"][..]] {
        let mut graph = surrogate(&original, &original)?;
        graph.requested_outputs = requested_outputs;
        graph.specialized.clear();
        for calls in 1..=2 {
            let input = Tensor::from_array(([1, 1], vec![512_f32]))?;
            let outputs = graph.run(ort::inputs![input])?;
            assert_eq!(outputs["result"].try_extract_tensor::<f32>()?.1, [256.]);
            assert_eq!(outputs["copy"].try_extract_tensor::<f32>()?.1, [256.]);
            drop(outputs);
            assert_eq!(graph.finite_guard.cpu_routed_calls, calls);
            assert_eq!(graph.cpu_shapes.len(), 1);
            assert!(graph.specialized.is_empty());
        }
    }
    Ok(())
}

#[test]
fn nonfinite_candidate_retries_original_and_routes_named_owned_and_borrowed_inputs() -> Result<()> {
    let original = overflow_model();
    // A deterministic bad-output surrogate tests routing independently of CPU
    // precision optimizations. Actual Core ML overflow is covered separately.
    let mut prepared = original.clone();
    let candidate = prepared.graph.as_mut().unwrap();
    candidate.initializer = vec![TensorProto {
        name: "result".into(),
        data_type: 1,
        dims: vec![1, 1],
        float_data: vec![f32::INFINITY],
        ..Default::default()
    }];
    candidate.node = vec![node("Identity", &["result"], "copy")];
    let mut graph = surrogate(&original, &prepared)?;
    let diagnostics = tempfile::tempdir()?;
    let receipt = diagnostics.path().join("routing.execution-info");
    graph.diagnostic_receipt = Some(receipt.clone());
    let assert_values = |outputs: SessionOutputs<'_>| -> Result<()> {
        assert_eq!(outputs.len(), 2);
        for name in ["result", "copy"] {
            assert_eq!(outputs[name].try_extract_tensor::<f32>()?.1, [256.]);
        }
        Ok(())
    };
    assert_values(graph.run(ort::inputs!["x"=>Tensor::from_array(([1,1],vec![512_f32]))?])?)?;
    assert_eq!(graph.finite_guard.nonfinite_retries, 1);
    assert_eq!(graph.finite_guard.finite_recoveries, 1);
    let input = Tensor::from_array(([1, 1], vec![512_f32]))?;
    assert_values(graph.run(ort::inputs!["x"=>input.view()])?)?;
    let owned = ort::inputs![Tensor::from_array(([1, 1], vec![512_f32]))?];
    assert_values(graph.run(owned.as_slice())?)?;
    assert_eq!(graph.finite_guard.nonfinite_retries, 1);
    assert_eq!(graph.finite_guard.cpu_routed_calls, 3);
    assert_eq!(graph.execution_info().attempted_calls, 3);
    assert_eq!(graph.execution_info().cpu_shape_routes.len(), 1);
    assert_eq!(
        graph.execution_info().finite_guard.last_device,
        Some(Device::Cpu)
    );
    drop(graph);
    let counters: serde_json::Value = serde_json::from_slice(&std::fs::read(&receipt)?)?;
    assert_eq!(counters["schema"], "mesh-onnx.graph-execution.v1");
    assert_eq!(counters["execution"]["attempted_calls"], 3);
    assert_eq!(
        counters["execution"]["finite_guard"]["nonfinite_retries"],
        1
    );
    assert_eq!(counters["execution"]["finite_guard"]["cpu_routed_calls"], 3);
    // Reusing a destination must not silently replace the first graph's proof.
    let original_receipt = std::fs::read(&receipt)?;
    let mut other = surrogate(&original, &original)?;
    other.diagnostic_receipt = Some(receipt.clone());
    drop(other);
    assert_eq!(std::fs::read(receipt)?, original_receipt);
    Ok(())
}

#[test]
#[ignore = "local Core ML numerical fallback check; not ANE hardware attribution"]
fn coreml_overflow_uses_immutable_original_and_profiles_the_cpu_retry() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("arbitrary.onnx");
    let mut source = overflow_model();
    std::fs::write(&path, source.write_to_bytes()?)?;
    let mut graph = SessionOptions {
        device: Device::Ane,
        diagnostics: Some(temp.path().join("profiles")),
        ..SessionOptions::cpu(1)
    }
    .load(&path)?;
    // A lazy retry must use the graph loaded above, including when the caller
    // replaces its source file between loading and inference.
    source.graph.as_mut().unwrap().initializer[0].float_data[0] = 0.;
    std::fs::write(&path, source.write_to_bytes()?)?;
    for _ in 0..2 {
        let output = graph.run(ort::inputs!["x"=>Tensor::from_array(([1,1],vec![512_f32]))?])?;
        assert_eq!(output.len(), 2);
        for name in ["result", "copy"] {
            assert_eq!(output[name].try_extract_tensor::<f32>()?.1, [256.]);
        }
    }
    let info = graph.execution_info();
    assert_eq!(info.finite_guard.nonfinite_retries, 1);
    assert_eq!(info.finite_guard.finite_recoveries, 1);
    assert_eq!(info.finite_guard.cpu_routed_calls, 2);
    assert!(info.cpu_fallback_resident);
    let mut providers = std::collections::BTreeSet::new();
    for path in graph.end_profiling()? {
        let events: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        for event in events.as_array().unwrap() {
            if let Some(provider) = event["args"]["provider"].as_str() {
                providers.insert(provider.to_owned());
            }
        }
    }
    assert!(providers.contains("CPUExecutionProvider"));
    assert!(providers.contains("CoreMLExecutionProvider"));
    drop(graph);
    let receipts = std::fs::read_dir(temp.path().join("profiles"))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "execution-info"))
        .collect::<Vec<_>>();
    assert_eq!(receipts.len(), 1);
    let receipt: serde_json::Value = serde_json::from_slice(&std::fs::read(&receipts[0])?)?;
    assert_eq!(receipt["execution"]["attempted_calls"], 2);
    assert_eq!(receipt["execution"]["finite_guard"]["cpu_routed_calls"], 2);
    assert_eq!(receipt["execution"]["finite_guard"]["nonfinite_retries"], 1);
    Ok(())
}

#[test]
#[ignore = "uses the original MiniLM bundle at ONNX_TEST_MINILM_GRAPH"]
fn compact_attention_uses_the_guard_on_every_request() -> Result<()> {
    let path = PathBuf::from(
        std::env::var_os("ONNX_TEST_MINILM_GRAPH").context("locate MiniLM test graph")?,
    );
    let mut graph = SessionOptions {
        device: Device::Ane,
        ..SessionOptions::cpu(4)
    }
    .load(&path)?;
    let run = |graph: &mut Graph, active: usize| -> Result<Vec<f32>> {
        let ids = Tensor::from_array(([1, 32], vec![101_i64; 32]))?;
        let types = Tensor::from_array(([1, 32], vec![0_i64; 32]))?;
        let mask = Tensor::from_array((
            [1, 32],
            (0..32).map(|i| i64::from(i < active)).collect::<Vec<_>>(),
        ))?;
        let outputs = graph
            .run(ort::inputs!["input_ids"=>ids, "token_type_ids"=>types, "attention_mask"=>mask])?;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        assert_eq!(&shape[..2], [1, 32]);
        assert!(data.iter().all(|x| x.is_finite()));
        Ok(data.to_vec())
    };
    let short = run(&mut graph, 11)?;
    assert_eq!(graph.execution_info().compact_attention_calls, 1);
    let dense = run(&mut graph, 32)?;
    assert_eq!(graph.execution_info().compact_attention_calls, 1);
    assert_ne!(short, dense);
    assert_eq!(short, run(&mut graph, 11)?);
    assert_eq!(graph.execution_info().compact_attention_calls, 2);
    Ok(())
}

#[test]
fn legitimate_half_nan_in_later_output_is_returned_once_without_a_retry_loop() -> Result<()> {
    let original = model(GraphProto {
        input: vec![value("x", 10, &[1])],
        output: vec![
            value("finite", 10, &[1]),
            value("result", 10, &[1]),
            value("copy", 10, &[1]),
        ],
        initializer: vec![TensorProto {
            name: "finite".into(),
            data_type: 10,
            dims: vec![1],
            raw_data: vec![0, 0],
            ..Default::default()
        }],
        node: vec![
            node("Identity", &["x"], "result"),
            node("Identity", &["result"], "copy"),
        ],
        ..Default::default()
    });
    let mut graph = surrogate(&original, &original)?;
    for _ in 0..2 {
        let values = graph.run(ort::inputs![Tensor::from_array((
            [1],
            vec![half::f16::NAN]
        ))?])?;
        assert_eq!(
            values["finite"].try_extract_tensor::<half::f16>()?.1,
            [half::f16::ZERO]
        );
        assert!(values["result"].try_extract_tensor::<half::f16>()?.1[0].is_nan());
        assert!(values["copy"].try_extract_tensor::<half::f16>()?.1[0].is_nan());
    }
    assert_eq!(graph.finite_guard.nonfinite_retries, 1);
    assert_eq!(graph.finite_guard.finite_recoveries, 0);
    assert_eq!(graph.finite_guard.nonfinite_cpu_retry_results, 1);
    assert_eq!(graph.finite_guard.cpu_routed_calls, 2);
    Ok(())
}
