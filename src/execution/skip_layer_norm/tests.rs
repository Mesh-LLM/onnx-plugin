use super::*;
use onnx_protobuf::{
    Message, OperatorSetIdProto, StringStringEntryProto, TensorProto, TensorShapeProto, TypeProto,
    tensor_shape_proto::Dimension,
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
fn epsilon(number: f32) -> AttributeProto {
    AttributeProto {
        name: "epsilon".into(),
        f: number,
        type_: EnumOrUnknown::new(AttributeType::FLOAT),
        ..Default::default()
    }
}
fn model(hidden: i64, beta: bool, bias: bool, residual: bool, eps: f32) -> ModelProto {
    let mut input = vec![
        value("x", &[2, 3, hidden]),
        value("skip", &[2, 3, hidden]),
        value("gamma", &[hidden]),
    ];
    let mut node_input = vec!["x".into(), "skip".into(), "gamma".into()];
    if beta {
        input.push(value("beta", &[hidden]));
        node_input.push("beta".into());
    } else if bias {
        node_input.push(String::new());
    }
    if bias {
        input.push(value("bias", &[hidden]));
        node_input.push("bias".into());
    }
    let mut output = vec![value("y", &[2, 3, hidden])];
    let node_output = if residual {
        output.push(value("sum", &[2, 3, hidden]));
        vec!["y".into(), String::new(), String::new(), "sum".into()]
    } else {
        vec!["y".into()]
    };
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
            input,
            output,
            node: vec![NodeProto {
                name: "normalization".into(),
                domain: "com.microsoft".into(),
                op_type: "SkipLayerNormalization".into(),
                input: node_input,
                output: node_output,
                attribute: vec![epsilon(eps)],
                doc_string: "preserve this semantic note".into(),
                metadata_props: vec![StringStringEntryProto {
                    key: "note".into(),
                    value: "preserve".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        }),
        metadata_props: vec![StringStringEntryProto {
            key: "model-note".into(),
            value: "keep".into(),
            ..Default::default()
        }],
        ..Default::default()
    }
}
fn payload(
    hidden: usize,
    beta: bool,
    bias: bool,
    profile: &str,
) -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
    let ordinary = |seed: usize| {
        (0..6 * hidden)
            .map(|i| (((i * 17 + seed * 11) % 31) as f32 - 15.0) * 0.13)
            .collect::<Vec<_>>()
    };
    let (x, skip) = match profile {
        "constant" => (vec![0.25; 6 * hidden], vec![-0.125; 6 * hidden]),
        // Bias must follow the sum: x+(skip+bias) loses the small bias. Keeping
        // residual Add in FP32 also avoids half overflow at these finite values.
        "ordered_cancellation" => (vec![1.0e8; 6 * hidden], vec![-1.0e8; 6 * hidden]),
        "large_offset" => (
            (0..6 * hidden)
                .map(|i| 1024.0 + (i % hidden) as f32 * 0.125)
                .collect(),
            vec![0.0; 6 * hidden],
        ),
        _ => (ordinary(1), ordinary(2)),
    };
    let mut feeds = vec![
        ("x", vec![2, 3, hidden], x),
        ("skip", vec![2, 3, hidden], skip),
        (
            "gamma",
            vec![hidden],
            (0..hidden).map(|i| 0.75 + i as f32 * 0.11).collect(),
        ),
    ];
    if beta {
        feeds.push((
            "beta",
            vec![hidden],
            (0..hidden).map(|i| i as f32 * 0.07 - 0.11).collect(),
        ));
    }
    if bias {
        feeds.push((
            "bias",
            vec![hidden],
            (0..hidden).map(|i| i as f32 * 0.125 - 0.375).collect(),
        ));
    }
    feeds
}

#[test]
fn timed_cpu_equivalence_covers_optional_inputs_residual_sum_epsilon_and_add_order() {
    use ort::{
        session::{Session, builder::GraphOptimizationLevel},
        value::Tensor,
    };
    use std::time::Instant;
    let mut failures = Vec::new();
    for (hidden, beta, bias, residual, eps, profile) in [
        (4, false, false, false, 1e-5, "ordinary"),
        (5, true, true, true, 1e-6, "ordinary"),
        (4, false, true, true, 0.125, "ordered_cancellation"),
        (1, true, false, true, 1e-5, "constant"),
        (7, true, false, false, 0.03125, "ordinary"),
        (16, true, false, true, 1e-5, "large_offset"),
    ] {
        let original = model(hidden, beta, bias, residual, eps);
        let mut expanded = original.clone();
        let lowering = lower_skip_layer_norm(&mut expanded).unwrap();
        let count = lowering.lowered_nodes;
        if count != 1 {
            failures.push(format!("expected one expansion, got {count}"));
        }
        let mut prepared = expanded.clone();
        if let Err(error) = super::super::precision::lower_with_retained_values(
            &mut prepared,
            &lowering.retained_values,
        ) {
            failures.push(format!("preparation failed: {error}"));
        }
        let feeds = payload(hidden as usize, beta, bias, profile);
        let mut outputs = Vec::new();
        let mut repeated_outputs = Vec::new();
        for (label, variant) in [
            ("original", &original),
            ("expanded", &expanded),
            ("prepared", &prepared),
        ] {
            let built = (|| -> anyhow::Result<Session> {
                Ok(crate::execution::cpu_session_builder()?
                    .with_intra_threads(1)
                    .map_err(ort::Error::<()>::from)?
                    .with_optimization_level(GraphOptimizationLevel::Disable)
                    .map_err(ort::Error::<()>::from)?
                    .commit_from_memory(&variant.write_to_bytes()?)?)
            })();
            let mut session = match built {
                Ok(s) => s,
                Err(e) => {
                    failures.push(format!("{label} build error: {e}"));
                    eprintln!(
                        "SkipLN {profile} H={hidden} {label} timing=NOT RUN build error: {e}"
                    );
                    outputs.push(None);
                    repeated_outputs.push(None);
                    continue;
                }
            };
            let mut elapsed = 0.0;
            let mut observed = None;
            let mut samples = Vec::new();
            let mut error = None;
            for round in 0..4 {
                let tensors = feeds
                    .iter()
                    .map(|(name, shape, values)| {
                        (
                            *name,
                            ort::session::SessionInputValue::from(
                                Tensor::from_array((shape.clone(), values.clone())).unwrap(),
                            ),
                        )
                    })
                    .collect::<Vec<_>>();
                let start = Instant::now();
                match session.run(tensors) {
                    Ok(output) => {
                        if round > 0 {
                            elapsed += start.elapsed().as_secs_f64();
                        }
                        observed = Some(
                            output
                                .iter()
                                .map(|(name, value)| {
                                    (
                                        name.to_owned(),
                                        value.try_extract_tensor::<f32>().unwrap().1.to_vec(),
                                    )
                                })
                                .collect::<BTreeMap<_, _>>(),
                        );
                        samples.push(observed.as_ref().unwrap().clone());
                    }
                    Err(e) => {
                        error = Some(e.to_string());
                        break;
                    }
                }
            }
            if let Some(e) = error {
                failures.push(format!("{label} runtime error: {e}"));
                eprintln!("SkipLN {profile} H={hidden} {label} timing=NOT RUN runtime error: {e}");
                outputs.push(None);
                repeated_outputs.push(None);
            } else {
                eprintln!(
                    "SkipLN H={hidden} beta={beta} bias={bias} residual={residual} epsilon={eps} profile={profile} variant={label} mean_seconds={}",
                    elapsed / 3.0
                );
                outputs.push(observed);
                repeated_outputs.push(Some(samples));
            }
        }
        for (label, samples) in ["original", "expanded", "prepared"]
            .into_iter()
            .zip(&repeated_outputs)
        {
            if let Some(samples) = samples
                && samples.windows(2).any(|rounds| rounds[0] != rounds[1])
            {
                failures.push(format!(
                    "repeat instability H={hidden} profile={profile} variant={label}"
                ));
            }
        }
        // Every implemented variant has already been timed before quality is
        // inspected. Accumulate failures and continue through every case.
        if let Some(Some(reference)) = outputs.first() {
            for (label, observed) in ["expanded", "prepared"]
                .into_iter()
                .zip(outputs.iter().skip(1))
            {
                if let Some(observed) = observed {
                    for (name, expected) in reference {
                        let Some(actual) = observed.get(name) else {
                            failures.push(format!("missing output {name} in {label}"));
                            continue;
                        };
                        if expected.len() != actual.len()
                            || !expected.iter().chain(actual).all(|v| v.is_finite())
                            || expected
                                .iter()
                                .zip(actual)
                                .any(|(a, b)| (a - b).abs() > 5e-5 * a.abs().max(1.0))
                        {
                            failures.push(format!(
                                "quality H={hidden} profile={profile} {label} output={name}"
                            ));
                        }
                    }
                }
            }
        }
        if residual && let Some(Some(reference)) = outputs.first() {
            let x = &feeds[0].2;
            let skip = &feeds[1].2;
            let bias_values = feeds.iter().find(|v| v.0 == "bias").map(|v| &v.2);
            let expected = x
                .iter()
                .zip(skip)
                .enumerate()
                .map(|(i, (x, s))| {
                    let sum = x + s;
                    bias_values.map_or(sum, |bias| sum + bias[i % hidden as usize])
                })
                .collect::<Vec<_>>();
            if reference.get("sum") != Some(&expected) {
                failures.push("native residual differs from ordered Add contract".into());
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
fn untouched(mut m: ModelProto) {
    let bytes = m.write_to_bytes().unwrap();
    let report = lower_skip_layer_norm(&mut m).unwrap();
    assert_eq!(report.lowered_nodes, 0);
    assert!(report.retained_values.is_empty());
    assert_eq!(m.write_to_bytes().unwrap(), bytes);
}
#[test]
fn unsupported_outputs_attributes_dtypes_versions_and_shapes_remain_byte_exact() {
    let base = model(4, true, true, true, 1e-5);
    for output in [
        vec!["y".into(), "mean".into()],
        vec!["y".into(), String::new(), "invstd".into(), "sum".into()],
        vec!["y".into(), "mean".into(), String::new(), "sum".into()],
        vec!["y".into(), String::new(), String::new(), String::new()],
        vec!["y".into(), String::new()],
        vec![String::new()],
    ] {
        let mut m = base.clone();
        m.graph.as_mut().unwrap().node[0].output = output;
        untouched(m);
    }
    for attr in [
        vec![],
        vec![epsilon(0.0)],
        vec![epsilon(-1.0)],
        vec![epsilon(f32::NAN)],
        vec![epsilon(f32::INFINITY)],
        vec![epsilon(1e-5), epsilon(1e-5)],
        vec![integer("axis", -1)],
        vec![integer("stash_type", 1)],
    ] {
        let mut m = base.clone();
        m.graph.as_mut().unwrap().node[0].attribute = attr;
        untouched(m);
    }
    let mut m = base.clone();
    m.graph.as_mut().unwrap().node[0].attribute[0].type_ = EnumOrUnknown::new(AttributeType::INT);
    untouched(m);
    for (index, shape) in [
        (0, vec![6, 4]),
        (1, vec![1, 3, 4]),
        (1, vec![3, 4]),
        (1, vec![2, 2, 4]),
        (2, vec![1, 4]),
        (3, vec![5]),
        (4, vec![3]),
        (4, vec![0]),
    ] {
        let mut m = base.clone();
        let name = m.graph.as_ref().unwrap().input[index].name.clone();
        m.graph.as_mut().unwrap().input[index] = value(&name, &shape);
        untouched(m);
    }
    for kind in [0, 7, 10, 11, 16] {
        let mut m = base.clone();
        for v in &mut m.graph.as_mut().unwrap().input {
            let Some(type_proto::Value::TensorType(t)) = &mut v.type_.as_mut().unwrap().value
            else {
                panic!("tensor")
            };
            t.elem_type = kind;
        }
        untouched(m);
    }
    for version in [9, 16, 24] {
        let mut m = base.clone();
        m.opset_import[0].version = version;
        untouched(m);
    }
    let mut m = base.clone();
    m.opset_import[1].version = 2;
    untouched(m);
    let mut m = base.clone();
    m.opset_import.push(m.opset_import[0].clone());
    untouched(m);
    let mut m = base.clone();
    m.functions.push(Default::default());
    untouched(m);
    let mut m = base.clone();
    m.training_info.push(Default::default());
    untouched(m);
    let mut m = base.clone();
    m.graph.as_mut().unwrap().node[0].domain = "custom".into();
    untouched(m);
    let mut m = base.clone();
    m.graph.as_mut().unwrap().node[0].overload = "custom".into();
    untouched(m);
    let mut m = base.clone();
    m.graph.as_mut().unwrap().node[0].input.push(String::new());
    untouched(m);
}
#[test]
fn public_contract_metadata_symbols_and_existing_initializers_are_preserved() {
    let mut m = model(4, true, true, true, 1e-6);
    for v in m.graph.as_mut().unwrap().input.iter_mut().take(2) {
        let Some(type_proto::Value::TensorType(t)) = &mut v.type_.as_mut().unwrap().value else {
            panic!("tensor")
        };
        t.shape.as_mut().unwrap().dim[0].value = Some(dimension::Value::DimParam("batch".into()));
    }
    for v in &mut m.graph.as_mut().unwrap().output {
        let Some(type_proto::Value::TensorType(t)) = &mut v.type_.as_mut().unwrap().value else {
            panic!("tensor")
        };
        t.shape.as_mut().unwrap().dim[0].value = Some(dimension::Value::DimParam("batch".into()));
    }
    m.graph.as_mut().unwrap().initializer.push(TensorProto {
        name: "__mesh_ane_skip_ln_sum_0".into(),
        data_type: 1,
        dims: vec![1],
        float_data: vec![9.0],
        ..Default::default()
    });
    let original = m.clone();
    let report = lower_skip_layer_norm(&mut m).unwrap();
    assert_eq!(report.lowered_nodes, 1);
    let a = original.graph.as_ref().unwrap();
    let b = m.graph.as_ref().unwrap();
    assert_eq!(a.input, b.input);
    assert_eq!(a.output, b.output);
    assert_eq!(a.value_info, b.value_info);
    assert_eq!(a.initializer, b.initializer);
    assert_eq!(original.opset_import, m.opset_import);
    assert_eq!(original.metadata_props, m.metadata_props);
    let norm = b
        .node
        .iter()
        .find(|n| n.op_type == "LayerNormalization")
        .unwrap();
    assert_eq!(norm.metadata_props, a.node[0].metadata_props);
    assert_eq!(norm.doc_string, a.node[0].doc_string);
    assert_eq!(norm.name, a.node[0].name);
    assert_eq!(
        norm.attribute
            .iter()
            .find(|a| a.name == "stash_type")
            .unwrap()
            .i,
        1
    );
    let sums = b
        .node
        .iter()
        .filter(|n| n.op_type == "Add")
        .collect::<Vec<_>>();
    assert_eq!(sums[0].input, vec!["x", "skip"]);
    assert_eq!(
        sums[1].input,
        vec![sums[0].output[0].clone(), "bias".into()]
    );
    assert_eq!(sums[1].output, vec!["sum"]);
    let names = b
        .initializer
        .iter()
        .map(|t| &t.name)
        .chain(b.node.iter().flat_map(|n| n.output.iter()))
        .collect::<Vec<_>>();
    assert_eq!(names.len(), names.iter().collect::<BTreeSet<_>>().len());
    let mut conflict = original.clone();
    conflict
        .graph
        .as_mut()
        .unwrap()
        .value_info
        .push(value("gamma", &[5]));
    untouched(conflict);
    let mut incomplete = original.clone();
    incomplete
        .graph
        .as_mut()
        .unwrap()
        .value_info
        .push(ValueInfoProto {
            name: "gamma".into(),
            ..Default::default()
        });
    untouched(incomplete);
    let mut mismatch = original.clone();
    let Some(type_proto::Value::TensorType(t)) = &mut mismatch.graph.as_mut().unwrap().input[1]
        .type_
        .as_mut()
        .unwrap()
        .value
    else {
        panic!("tensor")
    };
    t.shape.as_mut().unwrap().dim[0].value = Some(dimension::Value::DimParam("other_batch".into()));
    untouched(mismatch);
}

#[test]
fn only_introduced_skip_adds_remain_fp32_with_shared_consumers_and_unrelated_norms() {
    let mut m = model(4, true, true, true, 1e-5);
    let lowering = lower_skip_layer_norm(&mut m).unwrap();
    let g = m.graph.as_mut().unwrap();
    // Public outputs sit behind MatMul boundaries, so generic output-frontier
    // retention cannot accidentally make this normalization-boundary test pass.
    g.output = vec![
        value("projected", &[2, 3, 4]),
        value("shared_projected", &[2, 3, 4]),
        value("other_projected", &[2, 3, 4]),
    ];
    g.initializer.push(TensorProto {
        name: "weights".into(),
        data_type: 1,
        dims: vec![4, 4],
        float_data: vec![0.25; 16],
        ..Default::default()
    });
    let mut names = Names::new(g);
    g.node.extend([
        operation(
            "MatMul",
            vec!["y".into(), "weights".into()],
            "projected".into(),
            "",
            &mut names,
        ),
        operation(
            "MatMul",
            vec!["sum".into(), "weights".into()],
            "shared_hidden".into(),
            "",
            &mut names,
        ),
        operation(
            "MatMul",
            vec!["shared_hidden".into(), "weights".into()],
            "shared_projected".into(),
            "",
            &mut names,
        ),
        operation(
            "Add",
            vec!["x".into(), "skip".into()],
            "unrelated".into(),
            "",
            &mut names,
        ),
        NodeProto {
            attribute: vec![integer("axis", -1), epsilon(1e-5), integer("stash_type", 1)],
            ..operation(
                "LayerNormalization",
                vec!["unrelated".into(), "gamma".into(), "beta".into()],
                "unrelated_norm".into(),
                "",
                &mut names,
            )
        },
        operation(
            "MatMul",
            vec!["unrelated_norm".into(), "weights".into()],
            "other_projected".into(),
            "",
            &mut names,
        ),
    ]);
    let before = g
        .node
        .iter()
        .filter(|n| n.op_type == "Add" && n.output != ["unrelated"])
        .cloned()
        .collect::<Vec<_>>();
    let retained_before = lowering.retained_values.clone();
    assert_eq!(
        retained_before,
        before
            .iter()
            .flat_map(|n| n.output.iter().cloned())
            .collect::<BTreeSet<_>>()
    );
    super::super::precision::lower_with_retained_values(&mut m, &lowering.retained_values).unwrap();
    let g = m.graph.as_ref().unwrap();
    for original in before {
        assert!(
            g.node.iter().any(|n| n == &original),
            "residual Add must retain its FP32 input and output contract"
        );
    }
    let norm = g
        .node
        .iter()
        .find(|n| n.op_type == "LayerNormalization")
        .unwrap();
    assert_eq!(norm.input[0], "sum");
    assert_eq!(norm.input[1], "gamma");
    assert_eq!(norm.output, ["y"]);
    assert!(
        g.node.iter().any(|n| n.op_type == "Cast"
            && n.input == ["sum"]
            && n.attribute.iter().any(|a| a.name == "to" && a.i == 10)),
        "shared FP32 sum needs a separate half alias for its eligible MatMul consumer"
    );
    assert!(
        g.node
            .iter()
            .any(|n| n.op_type == "Add" && n.input.iter().all(|i| i != "x" && i != "skip")),
        "preexisting Add feeding preexisting LN must retain its previous FP16 eligibility"
    );
    assert!(
        g.node
            .iter()
            .any(|n| n.op_type == "Cast" && n.input == ["unrelated"])
            || g.node
                .iter()
                .any(|n| n.op_type == "Cast" && n.output == ["unrelated"])
    );
}

#[test]
fn preexisting_standard_add_ln_graph_has_no_obligations_and_keeps_prior_half_policy() {
    let mut original = model(4, true, false, false, 1e-5);
    let g = original.graph.as_mut().unwrap();
    let mut names = Names::new(g);
    // A spelling resembling a generated intermediate carries no provenance.
    let sum = "__mesh_ane_skip_ln_sum_0";
    g.node = vec![
        operation(
            "Add",
            vec!["x".into(), "skip".into()],
            sum.into(),
            "",
            &mut names,
        ),
        NodeProto {
            attribute: vec![integer("axis", -1), epsilon(1e-5), integer("stash_type", 1)],
            ..operation(
                "LayerNormalization",
                vec![sum.into(), "gamma".into(), "beta".into()],
                "y".into(),
                "",
                &mut names,
            )
        },
        operation(
            "MatMul",
            vec!["y".into(), "weights".into()],
            "projected".into(),
            "",
            &mut names,
        ),
    ];
    g.output = vec![value("projected", &[2, 3, 4])];
    g.initializer.push(TensorProto {
        name: "weights".into(),
        data_type: 1,
        dims: vec![4, 4],
        float_data: vec![0.25; 16],
        ..Default::default()
    });
    let bytes = original.write_to_bytes().unwrap();
    let lowering = lower_skip_layer_norm(&mut original).unwrap();
    assert_eq!(lowering.lowered_nodes, 0);
    assert!(lowering.retained_values.is_empty());
    assert_eq!(original.write_to_bytes().unwrap(), bytes);
    let mut ordinary = original.clone();
    let mut explicit_empty = original.clone();
    super::super::precision::lower(&mut ordinary).unwrap();
    super::super::precision::lower_with_retained_values(
        &mut explicit_empty,
        &lowering.retained_values,
    )
    .unwrap();
    assert_eq!(
        ordinary.write_to_bytes().unwrap(),
        explicit_empty.write_to_bytes().unwrap(),
        "an empty compiler report must be byte-identical to normal preparation"
    );
    let g = ordinary.graph.as_ref().unwrap();
    let add = g.node.iter().find(|n| n.op_type == "Add").unwrap();
    assert!(
        add.input.iter().all(|n| n != "x" && n != "skip"),
        "preexisting residual Add must remain eligible for its prior half policy"
    );
    let norm = g
        .node
        .iter()
        .find(|n| n.op_type == "LayerNormalization")
        .unwrap();
    assert_eq!(norm.input, vec![sum, "gamma", "beta"]);
    assert_eq!(norm.output, ["y"]);
    assert!(
        g.node.iter().any(|n| n.op_type == "Cast"
            && n.output == [sum]
            && n.attribute.iter().any(|a| a.name == "to" && a.i == 1)),
        "original sum name is restored to FP32 for retained normalization"
    );
}

#[test]
fn compiler_report_is_exact_and_stale_or_non_add_obligations_are_transactional() {
    for (bias, residual) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut m = model(4, true, bias, residual, 1e-5);
        let report = lower_skip_layer_norm(&mut m).unwrap();
        let outputs = m
            .graph
            .as_ref()
            .unwrap()
            .node
            .iter()
            .filter(|n| n.op_type == "Add")
            .flat_map(|n| n.output.iter().cloned())
            .collect::<BTreeSet<_>>();
        assert_eq!(report.lowered_nodes, 1);
        assert_eq!(report.retained_values, outputs);
        assert_eq!(report.retained_values.len(), if bias { 2 } else { 1 });
        if residual {
            assert!(report.retained_values.contains("sum"));
        }
        let once = m.write_to_bytes().unwrap();
        let repeated = lower_skip_layer_norm(&mut m).unwrap();
        assert_eq!(repeated.lowered_nodes, 0);
        assert!(repeated.retained_values.is_empty());
        assert_eq!(m.write_to_bytes().unwrap(), once);
    }
    for retained in ["absent", "x", "y"] {
        let mut m = model(4, true, true, true, 1e-5);
        lower_skip_layer_norm(&mut m).unwrap();
        let bytes = m.write_to_bytes().unwrap();
        let report = super::super::precision::lower_with_retained_values(
            &mut m,
            &[retained.to_owned()].into_iter().collect(),
        )
        .unwrap();
        assert_eq!(report.converted_nodes, 0);
        assert!(
            report
                .reasons
                .iter()
                .any(|reason| reason.contains("compiler-retained value"))
        );
        assert_eq!(m.write_to_bytes().unwrap(), bytes);
    }
    let mut m = model(4, true, true, true, 1e-5);
    let lowering = lower_skip_layer_norm(&mut m).unwrap();
    let duplicate = m
        .graph
        .as_ref()
        .unwrap()
        .node
        .iter()
        .find(|n| n.op_type == "Add")
        .unwrap()
        .clone();
    m.graph.as_mut().unwrap().node.push(duplicate);
    let bytes = m.write_to_bytes().unwrap();
    let report =
        super::super::precision::lower_with_retained_values(&mut m, &lowering.retained_values)
            .unwrap();
    assert_eq!(report.converted_nodes, 0);
    assert_eq!(m.write_to_bytes().unwrap(), bytes);
}
