use super::*;
use onnx_protobuf::{
    Message, OperatorSetIdProto, TensorShapeProto, TypeProto, tensor_shape_proto::Dimension,
};
use protobuf::MessageField;

fn value(name: &str, dims: &[i64]) -> ValueInfoProto {
    ValueInfoProto {
        name: name.into(),
        type_: MessageField::some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: 1,
                shape: MessageField::some(TensorShapeProto {
                    dim: dims
                        .iter()
                        .map(|n| Dimension {
                            value: Some(dimension::Value::DimValue(*n)),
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
fn model(
    batch: i64,
    query: i64,
    key: i64,
    hidden: i64,
    heads: i64,
    bias: bool,
    scale: Option<f32>,
) -> ModelProto {
    let mut attrs = vec![int("num_heads", heads)];
    if let Some(scale) = scale {
        attrs.push(AttributeProto {
            name: "scale".into(),
            f: scale,
            type_: EnumOrUnknown::new(AttributeType::FLOAT),
            ..Default::default()
        });
    }
    let mut inputs = vec![
        value("q", &[batch, query, hidden]),
        value("k", &[batch, key, hidden]),
        value("v", &[batch, key, hidden]),
    ];
    let mut node_inputs = vec!["q".into(), "k".into(), "v".into()];
    if bias {
        inputs.push(value("bias", &[3 * hidden]));
        node_inputs.push("bias".into());
    }
    ModelProto {
        ir_version: 8,
        opset_import: vec![
            OperatorSetIdProto {
                version: 21,
                ..Default::default()
            },
            OperatorSetIdProto {
                domain: "com.microsoft".into(),
                version: 1,
                ..Default::default()
            },
        ],
        graph: MessageField::some(GraphProto {
            input: inputs,
            output: vec![value("y", &[batch, query, hidden])],
            node: vec![NodeProto {
                domain: "com.microsoft".into(),
                op_type: "MultiHeadAttention".into(),
                name: "attention".into(),
                input: node_inputs,
                output: vec!["y".into()],
                attribute: attrs,
                ..Default::default()
            }],
            ..Default::default()
        }),
        ..Default::default()
    }
}
fn payload(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 17 + seed * 13) % 41) as f32 - 20.0) * 0.085)
        .collect()
}

#[test]
fn cpu_equivalence_times_every_self_cross_bias_and_scale_variant_before_quality_assertions() {
    use ort::{
        session::{Session, builder::GraphOptimizationLevel},
        value::Tensor,
    };
    use std::time::Instant;
    let mut failures = Vec::new();
    // Unequal Q/K lengths, batches, heads and asymmetric bias reveal layout,
    // bias segment, wrong-axis softmax and ignored-scale errors.
    for (batch, query, key, hidden, heads, bias, scale) in [
        (1, 3, 3, 4, 2, false, None),
        (2, 3, 5, 6, 3, true, Some(0.37)),
        (2, 1, 4, 8, 2, true, None),
        (1, 4, 2, 4, 1, false, Some(1.25)),
    ] {
        let original = model(batch, query, key, hidden, heads, bias, scale);
        let mut lowered = original.clone();
        let replaced = lower_multi_head_attention(&mut lowered).unwrap();
        if replaced != 1 {
            failures.push(format!("expected one lowering, got {replaced}"));
        }
        if original.graph.as_ref().unwrap().input != lowered.graph.as_ref().unwrap().input
            || original.graph.as_ref().unwrap().output != lowered.graph.as_ref().unwrap().output
        {
            failures.push("public IO changed".into());
        }
        let mut timing = Vec::new();
        let mut observed = Vec::new();
        for (label, variant) in [("original", &original), ("lowered", &lowered)] {
            let built = (|| -> anyhow::Result<Session> {
                Ok(crate::execution::cpu_session_builder()?
                    .with_optimization_level(GraphOptimizationLevel::Disable)
                    .map_err(ort::Error::<()>::from)?
                    .with_intra_threads(1)
                    .map_err(ort::Error::<()>::from)?
                    .commit_from_memory(&variant.write_to_bytes()?)?)
            })();
            let mut session = match built {
                Ok(session) => session,
                Err(error) => {
                    failures.push(format!("{label} build failed: {error}"));
                    timing.push((label, None));
                    observed.push(None);
                    continue;
                }
            };
            let mut elapsed = 0.0;
            let mut output = None;
            let mut error = None;
            // Both variants always run, including after a quality mismatch.
            for round in 0..4 {
                let mut inputs = vec![
                    (
                        "q",
                        Tensor::from_array((
                            [batch as usize, query as usize, hidden as usize],
                            payload((batch * query * hidden) as usize, 1),
                        ))
                        .unwrap(),
                    ),
                    (
                        "k",
                        Tensor::from_array((
                            [batch as usize, key as usize, hidden as usize],
                            payload((batch * key * hidden) as usize, 2),
                        ))
                        .unwrap(),
                    ),
                    (
                        "v",
                        Tensor::from_array((
                            [batch as usize, key as usize, hidden as usize],
                            payload((batch * key * hidden) as usize, 3),
                        ))
                        .unwrap(),
                    ),
                ]
                .into_iter()
                .map(|(name, tensor)| (name, ort::session::SessionInputValue::from(tensor)))
                .collect::<Vec<_>>();
                if bias {
                    inputs.push((
                        "bias",
                        Tensor::from_array((
                            [3 * hidden as usize],
                            payload(3 * hidden as usize, 7),
                        ))
                        .unwrap()
                        .into(),
                    ));
                }
                let start = Instant::now();
                match session.run(inputs) {
                    Ok(outputs) => {
                        if round > 0 {
                            elapsed += start.elapsed().as_secs_f64();
                        }
                        output = Some(outputs["y"].try_extract_tensor::<f32>().unwrap().1.to_vec());
                    }
                    Err(err) => {
                        error = Some(err.to_string());
                        break;
                    }
                }
            }
            if let Some(error) = error {
                failures.push(format!("{label} runtime failed: {error}"));
                timing.push((label, None));
                observed.push(None);
            } else {
                timing.push((label, Some(elapsed / 3.0)));
                observed.push(output);
            }
        }
        eprintln!(
            "MHA synthetic B={batch} Q={query} K={key} H={hidden} heads={heads} bias={bias} scale={scale:?} timing_seconds={timing:?}"
        );
        if let [Some(expected), Some(actual)] = observed.as_slice() {
            let max_error = expected
                .iter()
                .zip(actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            if expected.len() != actual.len()
                || !expected.iter().chain(actual).all(|x| x.is_finite())
                || expected
                    .iter()
                    .zip(actual)
                    .any(|(a, b)| (a - b).abs() > 2e-5 * a.abs().max(1.0))
            {
                failures.push(format!("quality B={batch},Q={query},K={key},bias={bias},scale={scale:?},max_error={max_error}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
fn untouched(mut candidate: ModelProto) {
    let original = candidate.write_to_bytes().unwrap();
    assert_eq!(lower_multi_head_attention(&mut candidate).unwrap(), 0);
    assert_eq!(candidate.write_to_bytes().unwrap(), original);
}

#[test]
fn unsupported_domains_versions_masks_caches_outputs_attributes_and_dtypes_are_transactional() {
    let base = model(2, 3, 5, 6, 3, true, None);
    for index in 4..10 {
        let mut m = base.clone();
        let n = &mut m.graph.as_mut().unwrap().node[0];
        n.input.resize(index + 1, String::new());
        n.input[index] = "optional_tensor".into();
        untouched(m);
    }
    for outputs in [
        vec!["y".into(), "past".into()],
        vec!["y".into(), String::new()],
        vec![String::new()],
    ] {
        let mut m = base.clone();
        m.graph.as_mut().unwrap().node[0].output = outputs;
        untouched(m);
    }
    for attr in [
        int("unidirectional", 1),
        int("output_qk", 0),
        int("num_heads", 0),
        int("num_heads", 4),
        int("unknown", 0),
    ] {
        let mut m = base.clone();
        let n = &mut m.graph.as_mut().unwrap().node[0];
        n.attribute.retain(|a| a.name != attr.name);
        n.attribute.push(attr);
        untouched(m);
    }
    for scale in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        untouched(model(2, 3, 5, 6, 3, true, Some(scale)));
    }
    for kind in [0, 7, 10, 11, 16] {
        let mut m = base.clone();
        for input in &mut m.graph.as_mut().unwrap().input {
            let Some(type_proto::Value::TensorType(t)) = &mut input.type_.as_mut().unwrap().value
            else {
                panic!("tensor")
            };
            t.elem_type = kind;
        }
        untouched(m);
    }
    let mut m = base.clone();
    m.graph.as_mut().unwrap().node[0].domain = "custom".into();
    untouched(m);
    let mut m = base.clone();
    m.graph.as_mut().unwrap().node[0].overload = "variant".into();
    untouched(m);
    let mut m = base.clone();
    m.opset_import[0].version = 12;
    untouched(m);
    let mut m = base.clone();
    m.opset_import[1].version = 2;
    untouched(m);
    let mut m = base.clone();
    m.opset_import.push(m.opset_import[0].clone());
    untouched(m);
    let mut m = base.clone();
    m.opset_import.push(m.opset_import[1].clone());
    untouched(m);
    let mut m = base.clone();
    m.functions.push(Default::default());
    untouched(m);
    let mut m = base.clone();
    m.training_info.push(Default::default());
    untouched(m);
    let mut m = base.clone();
    m.graph.as_mut().unwrap().node[0]
        .attribute
        .push(int("num_heads", 3));
    untouched(m);
    let mut m = base.clone();
    m.graph.as_mut().unwrap().node[0].attribute[0].type_ = EnumOrUnknown::new(AttributeType::FLOAT);
    untouched(m);
}

#[test]
fn bad_or_unknown_shapes_widths_and_bias_lengths_are_rejected() {
    for (index, dims) in [
        (0, vec![2, 3]),
        (0, vec![2, 3, 3]),
        (1, vec![1, 5, 6]),
        (2, vec![2, 4, 6]),
        (2, vec![2, 5, 9]),
        (3, vec![19]),
        (3, vec![3, 6]),
    ] {
        let mut m = model(2, 3, 5, 6, 3, true, None);
        m.graph.as_mut().unwrap().input[index] = value(["q", "k", "v", "bias"][index], &dims);
        untouched(m);
    }
    let mut m = model(2, 3, 5, 6, 3, true, None);
    m.graph.as_mut().unwrap().input[0].type_ = MessageField::none();
    untouched(m);
    let mut m = model(2, 3, 5, 6, 3, true, None);
    m.graph.as_mut().unwrap().output[0] = value("y", &[2, 3, 9]);
    untouched(m);
}

#[test]
fn accepted_rewrite_uses_unique_names_fp32_scalars_and_last_axis_softmax() {
    let mut m = model(2, 3, 5, 6, 3, true, Some(0.37));
    let collision = TensorProto {
        name: "__mesh_ane_mha_shape_0".into(),
        data_type: 7,
        dims: vec![1],
        int64_data: vec![99],
        ..Default::default()
    };
    m.graph
        .as_mut()
        .unwrap()
        .initializer
        .push(collision.clone());
    let before = m.graph.as_ref().unwrap().clone();
    assert_eq!(lower_multi_head_attention(&mut m).unwrap(), 1);
    let g = m.graph.as_ref().unwrap();
    assert_eq!(g.initializer[0], collision);
    assert_eq!(g.input, before.input);
    assert_eq!(g.output, before.output);
    let values = g
        .initializer
        .iter()
        .map(|t| &t.name)
        .chain(g.node.iter().flat_map(|n| n.output.iter()))
        .collect::<Vec<_>>();
    assert_eq!(values.len(), values.iter().collect::<BTreeSet<_>>().len());
    assert!(g.node.iter().all(|n| n.domain.is_empty()));
    let softmax = g.node.iter().find(|n| n.op_type == "Softmax").unwrap();
    assert_eq!(softmax.attribute[0].i, -1);
    let scale = g.initializer.iter().find(|t| t.data_type == 1).unwrap();
    assert!(scale.dims.is_empty());
    assert_eq!(scale.float_data, vec![0.37]);
    assert_eq!(g.node.iter().filter(|n| n.op_type == "Split").count(), 1);
    assert_eq!(g.node.iter().filter(|n| n.op_type == "Add").count(), 3);
    assert_eq!(lower_multi_head_attention(&mut m).unwrap(), 0);
}

fn symbolic(value: &mut ValueInfoProto, axis: usize, name: &str) {
    let Some(type_proto::Value::TensorType(tensor)) = &mut value.type_.as_mut().unwrap().value
    else {
        panic!("tensor")
    };
    tensor.shape.as_mut().unwrap().dim[axis].value = Some(dimension::Value::DimParam(name.into()));
}
#[test]
fn symbolic_dimensions_require_proven_shared_batch_and_kv_length() {
    let mut m = model(2, 3, 5, 6, 3, true, None);
    let g = m.graph.as_mut().unwrap();
    for v in &mut g.input[..3] {
        symbolic(v, 0, "batch");
    }
    symbolic(&mut g.input[0], 1, "queries");
    symbolic(&mut g.input[1], 1, "keys");
    symbolic(&mut g.input[2], 1, "keys");
    symbolic(&mut g.output[0], 0, "batch");
    symbolic(&mut g.output[0], 1, "queries");
    let supported = m.clone();
    assert_eq!(lower_multi_head_attention(&mut m).unwrap(), 1);
    for (input, axis, name) in [
        (0, 0, "different_batch"),
        (2, 1, "different_kv_length"),
        (0, 2, "unknown_hidden"),
    ] {
        let mut m = supported.clone();
        symbolic(&mut m.graph.as_mut().unwrap().input[input], axis, name);
        untouched(m);
    }
    let mut m = supported.clone();
    let Some(type_proto::Value::TensorType(tensor)) = &mut m.graph.as_mut().unwrap().input[0]
        .type_
        .as_mut()
        .unwrap()
        .value
    else {
        panic!("tensor")
    };
    tensor.shape.as_mut().unwrap().dim[0].value = None;
    untouched(m);
    for conflicting in [value("q", &[2, 3, 9]), {
        let mut v = value("q", &[2, 3, 6]);
        let Some(type_proto::Value::TensorType(t)) = &mut v.type_.as_mut().unwrap().value else {
            panic!("tensor")
        };
        t.elem_type = 10;
        v
    }] {
        let mut m = model(2, 3, 5, 6, 3, true, None);
        m.graph.as_mut().unwrap().value_info.push(conflicting);
        untouched(m);
    }
    let mut m = model(2, 3, 5, 6, 3, true, None);
    m.graph.as_mut().unwrap().value_info.push(ValueInfoProto {
        name: "q".into(),
        ..Default::default()
    });
    untouched(m);
}
