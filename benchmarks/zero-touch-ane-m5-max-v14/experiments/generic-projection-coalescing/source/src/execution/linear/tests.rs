use super::*;
use onnx_protobuf::{
    Message, OperatorSetIdProto, TensorShapeProto, TypeProto, tensor_shape_proto::Dimension,
};
use protobuf::MessageField;

fn declaration(name: &str, kind: i32, dims: &[Dim]) -> ValueInfoProto {
    ValueInfoProto {
        name: name.into(),
        type_: MessageField::some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: kind,
                shape: MessageField::some(TensorShapeProto {
                    dim: dims
                        .iter()
                        .map(|dim| Dimension {
                            value: match dim {
                                Dim::Fixed(n) => Some(dimension::Value::DimValue(*n)),
                                Dim::Symbol(name) => Some(dimension::Value::DimParam(name.clone())),
                                _ => None,
                            },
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

fn fixed_dims(dims: &[i64]) -> Vec<Dim> {
    dims.iter().copied().map(Dim::Fixed).collect()
}

fn operation(kind: &str, inputs: &[&str], output: &str) -> NodeProto {
    NodeProto {
        op_type: kind.into(),
        input: inputs.iter().map(|name| (*name).into()).collect(),
        output: vec![output.into()],
        ..Default::default()
    }
}

fn payload(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|index| {
            let signed = i32::try_from((index * 17 + seed * 13) % 37).unwrap() - 18;
            signed as f32 * 0.0625
        })
        .collect()
}

fn weights(name: &str, input: i64, output: i64, seed: usize) -> TensorProto {
    TensorProto {
        name: name.into(),
        data_type: FLOAT,
        dims: vec![input, output],
        float_data: payload(usize::try_from(input * output).unwrap(), seed),
        ..Default::default()
    }
}

fn model(dims: &[Dim], output: i64, shared: bool) -> ModelProto {
    let hidden = match dims.last().unwrap() {
        Dim::Fixed(hidden) => *hidden,
        _ => 3,
    };
    let mut shape = dims[..dims.len() - 1].to_vec();
    shape.push(Dim::Fixed(output));
    let mut projection = operation(
        "MatMul",
        &["arbitrary-data", "arbitrary-weight"],
        "public-projection",
    );
    projection.name = "arbitrary-projection-node".into();
    projection.doc_string = "preserve node documentation".into();
    projection
        .metadata_props
        .push(onnx_protobuf::StringStringEntryProto {
            key: "retained".into(),
            value: "yes".into(),
            ..Default::default()
        });
    let mut nodes = vec![
        projection,
        operation("Identity", &["arbitrary-data"], "public-copy"),
    ];
    let mut outputs = vec![
        declaration("public-projection", FLOAT, &shape),
        declaration("public-copy", FLOAT, dims),
    ];
    if shared {
        nodes.push(operation(
            "MatMul",
            &["arbitrary-data", "arbitrary-weight"],
            "shared-projection",
        ));
        outputs.push(declaration("shared-projection", FLOAT, &shape));
    }
    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            version: 11,
            ..Default::default()
        }],
        graph: MessageField::some(GraphProto {
            name: "unrelated-graph".into(),
            input: vec![declaration("arbitrary-data", FLOAT, dims)],
            output: outputs,
            initializer: vec![weights("arbitrary-weight", hidden, output, 7)],
            node: nodes,
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn cpu(variant: &ModelProto) -> anyhow::Result<ort::session::Session> {
    use ort::session::{Session, builder::GraphOptimizationLevel};
    Ok(Session::builder()?
        .with_intra_threads(1)
        .map_err(ort::Error::<()>::from)?
        .with_optimization_level(GraphOptimizationLevel::Disable)
        .map_err(ort::Error::<()>::from)?
        .commit_from_memory(&variant.write_to_bytes()?)?)
}

type OutputSnapshot = BTreeMap<String, (Vec<i64>, Vec<f32>)>;

fn observe(
    variant: &ModelProto,
    name: &str,
    shape: &[i64],
    input: &[f32],
) -> anyhow::Result<(f64, OutputSnapshot)> {
    use ort::value::Tensor as OrtTensor;
    use std::time::Instant;
    let mut session = cpu(variant)?;
    let mut elapsed = 0.0;
    let mut result = BTreeMap::new();
    for iteration in 0..4 {
        let values = OrtTensor::from_array((shape.to_vec(), input.to_vec()))?;
        let start = Instant::now();
        let outputs = session.run(ort::inputs![name => values])?;
        if iteration > 0 {
            elapsed += start.elapsed().as_secs_f64();
        }
        for (name, value) in outputs.iter() {
            let (shape, values) = value.try_extract_tensor::<f32>()?;
            result.insert(
                format!("{iteration}/{name}"),
                (shape.to_vec(), values.to_vec()),
            );
        }
    }
    Ok((elapsed / 3.0, result))
}

#[test]
fn cpu_semantics_time_all_rank_shape_and_shared_weight_variants_before_assertions() {
    let mut failures = Vec::new();
    for (declared, actual, shared) in [
        (fixed_dims(&[3, 5]), vec![3, 5], false),
        (fixed_dims(&[2, 3, 5]), vec![2, 3, 5], true),
        (fixed_dims(&[2, 3, 4, 5]), vec![2, 3, 4, 5], false),
        (
            vec![
                Dim::Symbol("arbitrary-batch".into()),
                Dim::Symbol("arbitrary-length".into()),
                Dim::Fixed(5),
            ],
            vec![1, 7, 5],
            true,
        ),
        (
            vec![
                Dim::Symbol("arbitrary-batch".into()),
                Dim::Symbol("arbitrary-length".into()),
                Dim::Fixed(5),
            ],
            vec![3, 2, 5],
            true,
        ),
    ] {
        let original = model(&declared, 7, shared);
        let mut lowered = original.clone();
        let count = lower_constant_matmul(&mut lowered).unwrap();
        if count != if shared { 2 } else { 1 } {
            failures.push(format!("unexpected lowering count: {count}"));
        }
        let old = original.graph.as_ref().unwrap();
        let new = lowered.graph.as_ref().unwrap();
        if old.input != new.input
            || old.output != new.output
            || old.initializer != new.initializer[..old.initializer.len()]
        {
            failures.push("original public IO or initializer bytes changed".into());
        }
        let input = payload(
            actual
                .iter()
                .map(|n| usize::try_from(*n).unwrap())
                .product(),
            11,
        );
        let mut observations = Vec::new();
        // Both variants run before any quality verdict; a failed build/runtime
        // retains its exact error and cannot suppress the other timing.
        eprintln!(
            "| MatMul synthetic shape {actual:?} shared={shared} | Timing seconds | Status |"
        );
        eprintln!("|---|---:|---|");
        for (label, variant) in [("original", &original), ("lowered", &lowered)] {
            match observe(variant, "arbitrary-data", &actual, &input) {
                Ok((elapsed, outputs)) => {
                    eprintln!("| {label} | {elapsed:.9} | measured |");
                    observations.push(Some(outputs));
                }
                Err(error) => {
                    eprintln!("| {label} | NOT RUN | {error} |");
                    failures.push(format!("{label}: {error}"));
                    observations.push(None);
                }
            }
        }
        if let [Some(reference), Some(candidate)] = observations.as_slice() {
            if reference.keys().collect::<Vec<_>>() != candidate.keys().collect::<Vec<_>>() {
                failures.push("original output inventory changed".into());
                continue;
            }
            for (name, (shape, expected)) in reference {
                let (actual_shape, actual_values) = &candidate[name];
                if shape != actual_shape
                    || expected.len() != actual_values.len()
                    || expected.iter().zip(actual_values).any(|(left, right)| {
                        !left.is_finite()
                            || !right.is_finite()
                            || (left - right).abs() > 1e-5_f32.max(left.abs() * 1e-5)
                    })
                {
                    failures.push(format!("layout/numeric mismatch in {name} for {actual:?}"));
                }
            }
        }
        let convolutions = new
            .node
            .iter()
            .filter(|node| node.op_type == "Conv")
            .collect::<Vec<_>>();
        if convolutions.len() != 1 {
            failures.push("parallel immutable projections were not coalesced".into());
        }
        if shared
            && !new.node.iter().any(|node| {
                node.op_type == "Concat"
                    && node.input == ["arbitrary-weight", "arbitrary-weight"]
                    && attribute_int(node, "axis", 0) == Some(1)
            })
        {
            failures.push("shared immutable weight references were not preserved".into());
        }
        let restored = new
            .node
            .iter()
            .find(|node| node.output == ["public-projection"])
            .unwrap();
        if restored.name != old.node[0].name
            || restored.doc_string != old.node[0].doc_string
            || restored.metadata_props != old.node[0].metadata_props
        {
            failures.push("projection metadata changed".into());
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn rejects_unproven_or_overridable_contracts_without_mutating_the_model() {
    let base = model(&fixed_dims(&[2, 3]), 4, false);
    let mut cases = Vec::new();
    let mut value = base.clone();
    value.graph.as_mut().unwrap().input.push(declaration(
        "arbitrary-weight",
        FLOAT,
        &fixed_dims(&[3, 4]),
    ));
    cases.push(("overridable initializer", value));
    let mut value = base.clone();
    value.graph.as_mut().unwrap().initializer.clear();
    value.graph.as_mut().unwrap().input.push(declaration(
        "arbitrary-weight",
        FLOAT,
        &fixed_dims(&[3, 4]),
    ));
    cases.push(("dynamic RHS", value));
    for overridable in [false, true] {
        let mut value = base.clone();
        let graph = value.graph.as_mut().unwrap();
        if !overridable {
            graph.initializer.clear();
        }
        graph
            .input
            .push(declaration("arbitrary-weight", FLOAT, &fixed_dims(&[3, 4])));
        let mut cast = operation("Cast", &["arbitrary-weight"], "cast-weight");
        cast.attribute.push(int_attribute("to", i64::from(FLOAT)));
        graph.node[0].input[1] = "aliased-weight".into();
        graph
            .node
            .insert(0, operation("Identity", &["cast-weight"], "aliased-weight"));
        graph.node.insert(0, cast);
        cases.push((
            if overridable {
                "overridable RHS aliases"
            } else {
                "dynamic RHS aliases"
            },
            value,
        ));
    }
    let mut value = base.clone();
    let type_proto::Value::TensorType(input) = value.graph.as_mut().unwrap().input[0]
        .type_
        .as_mut()
        .unwrap()
        .value
        .as_mut()
        .unwrap()
    else {
        unreachable!()
    };
    input.shape = MessageField::none();
    cases.push(("unknown rank", value));
    let mut value = base.clone();
    value.graph.as_mut().unwrap().input[0] = declaration(
        "arbitrary-data",
        FLOAT,
        &[Dim::Fixed(2), Dim::Symbol("unknown-inner".into())],
    );
    cases.push(("unknown inner width", value));
    let mut value = base.clone();
    let graph = value.graph.as_mut().unwrap();
    graph.input[0] = declaration(
        "arbitrary-data",
        FLOAT,
        &[Dim::Fixed(2), Dim::Symbol("unknown-inner".into())],
    );
    graph.node[0].input[0] = "annotated-alias".into();
    graph.node.insert(
        0,
        operation("Identity", &["arbitrary-data"], "annotated-alias"),
    );
    graph
        .value_info
        .push(declaration("annotated-alias", FLOAT, &fixed_dims(&[2, 3])));
    cases.push(("intermediate annotation cannot narrow public width", value));
    let mut value = base.clone();
    value.graph.as_mut().unwrap().initializer[0].dims = vec![1, 3, 4];
    cases.push(("batched RHS", value));
    let mut value = base.clone();
    value.graph.as_mut().unwrap().initializer[0].data_type = FLOAT16;
    cases.push(("mismatched dtype", value));
    let mut value = base.clone();
    value.graph.as_mut().unwrap().node[0].domain = "unrelated.example".into();
    cases.push(("custom MatMul", value));
    let mut value = base.clone();
    value.graph.as_mut().unwrap().node[0]
        .attribute
        .push(int_attribute("unsupported", 1));
    cases.push(("unsupported attributes", value));
    let mut value = base.clone();
    value.opset_import[0].version = 10;
    cases.push(("unsupported opset", value));
    let mut value = base.clone();
    value.graph.as_mut().unwrap().input[0] =
        declaration("arbitrary-data", FLOAT, &fixed_dims(&[0, 3]));
    cases.push(("statically empty input", value));
    for (label, mut model) in cases {
        let before = model.write_to_bytes().unwrap();
        assert_eq!(lower_constant_matmul(&mut model).unwrap(), 0, "{label}");
        assert_eq!(model.write_to_bytes().unwrap(), before, "{label}");
    }
}

#[test]
fn precision_is_selected_before_layout_and_the_pass_never_inserts_rounding() {
    let mut original = model(&fixed_dims(&[2, 3]), 2, false);
    let graph = original.graph.as_mut().unwrap();
    graph.initializer = vec![weights("first", 3, 5, 1), weights("last", 5, 2, 2)];
    graph.node = vec![
        operation("MatMul", &["arbitrary-data", "first"], "internal"),
        operation("Relu", &["internal"], "activated"),
        operation("MatMul", &["activated", "last"], "public-projection"),
        operation("Identity", &["arbitrary-data"], "public-copy"),
    ];
    let report = super::super::precision::lower(&mut original).unwrap();
    assert!(report.converted_nodes > 0);
    let before = original.graph.as_ref().unwrap();
    let casts = before
        .node
        .iter()
        .filter(|node| node.op_type == "Cast")
        .cloned()
        .collect::<Vec<_>>();
    let initializers = before.initializer.clone();
    let inputs = before.input.clone();
    let outputs = before.output.clone();
    assert_eq!(lower_constant_matmul(&mut original).unwrap(), 2);
    let after = original.graph.as_ref().unwrap();
    assert_eq!(after.input, inputs);
    assert_eq!(after.output, outputs);
    assert_eq!(after.initializer[..initializers.len()], initializers);
    assert_eq!(
        after
            .node
            .iter()
            .filter(|node| node.op_type == "Cast")
            .cloned()
            .collect::<Vec<_>>(),
        casts
    );
    let types = super::super::normalize::infer_types(after).unwrap();
    let kinds = after
        .node
        .iter()
        .filter(|node| node.op_type == "Conv")
        .map(|node| types[&node.output[0]])
        .collect::<BTreeSet<_>>();
    assert_eq!(kinds, BTreeSet::from([FLOAT, FLOAT16]));
}

#[test]
fn arbitrary_name_collisions_and_external_weight_descriptors_are_retained() {
    let mut original = model(&fixed_dims(&[2, 3]), 4, false);
    let graph = original.graph.as_mut().unwrap();
    graph.initializer.push(TensorProto {
        name: "__mesh_ane_linear_matrix_shape_0".into(),
        data_type: INT64,
        dims: vec![1],
        int64_data: vec![9],
        ..Default::default()
    });
    let weight = &mut graph.initializer[0];
    weight.float_data.clear();
    weight.data_location = EnumOrUnknown::from_i32(1);
    weight
        .external_data
        .push(onnx_protobuf::StringStringEntryProto {
            key: "location".into(),
            value: "weights.bin".into(),
            ..Default::default()
        });
    let initializers = graph.initializer.clone();
    assert_eq!(lower_constant_matmul(&mut original).unwrap(), 1);
    let graph = original.graph.as_ref().unwrap();
    assert_eq!(graph.initializer[..initializers.len()], initializers);
    let mut names = BTreeSet::new();
    for value in &graph.initializer {
        assert!(names.insert(value.name.clone()));
    }
    for node in &graph.node {
        for name in &node.output {
            assert!(names.insert(name.clone()));
        }
    }
}

fn integer(name: &str, shape: &[i64], values: &[i64]) -> TensorProto {
    TensorProto {
        name: name.into(),
        data_type: INT64,
        dims: shape.to_vec(),
        int64_data: values.to_vec(),
        ..Default::default()
    }
}

#[test]
fn gathered_integer_rows_cannot_prove_a_dynamic_internal_slice_nonempty() {
    let mut candidate = model(&fixed_dims(&[2, 3, 4]), 5, false);
    let graph = candidate.graph.as_mut().unwrap();
    graph.initializer.extend([
        integer("starts-table", &[1, 2], &[0, 3]),
        integer("ends-table", &[1, 2], &[2, 3]),
        integer("row-index", &[], &[0]),
    ]);
    graph.output[0] = declaration(
        "public-projection",
        FLOAT,
        &[Dim::Fixed(2), Dim::Symbol("Q".into()), Dim::Fixed(5)],
    );
    graph.node[0].input[0] = "cut".into();
    graph.node.splice(
        0..0,
        [
            operation("Gather", &["starts-table", "row-index"], "starts"),
            operation("Gather", &["ends-table", "row-index"], "ends"),
            operation("Slice", &["arbitrary-data", "starts", "ends"], "cut"),
        ],
    );
    // Gather(axis=0) returns both row entries: Slice cuts [2,3,4] to
    // [2,0,4]. The symbolic output Q deliberately supplies no zero hint.
    let before = candidate.write_to_bytes().unwrap();
    assert_eq!(lower_constant_matmul(&mut candidate).unwrap(), 0);
    assert_eq!(candidate.write_to_bytes().unwrap(), before);
}

#[test]
fn nonempty_public_inputs_do_not_imply_nonempty_internal_compress_or_slice() {
    for symbol in ["rows", "unrelated-internal-size"] {
        let mut candidate = model(&[Dim::Symbol("rows".into()), Dim::Fixed(3)], 4, false);
        let graph = candidate.graph.as_mut().unwrap();
        graph
            .input
            .push(declaration("condition", 9, &[Dim::Symbol("rows".into())]));
        graph.value_info.push(declaration(
            "cut",
            FLOAT,
            &[Dim::Symbol(symbol.into()), Dim::Fixed(3)],
        ));
        let mut compressed = operation("Compress", &["arbitrary-data", "condition"], "cut");
        compressed.attribute.push(int_attribute("axis", 0));
        graph.node.insert(0, compressed);
        graph.node[1].input[0] = "cut".into();
        let before = candidate.write_to_bytes().unwrap();
        assert_eq!(lower_constant_matmul(&mut candidate).unwrap(), 0);
        assert_eq!(candidate.write_to_bytes().unwrap(), before);
    }
    for (end, expected) in [(0, 0), (1, 1)] {
        let mut candidate = model(&fixed_dims(&[2, 3]), 4, false);
        let graph = candidate.graph.as_mut().unwrap();
        graph.initializer.extend([
            integer("begin", &[1], &[0]),
            integer("end", &[1], &[end]),
            integer("axis", &[1], &[0]),
        ]);
        graph.node.insert(
            0,
            operation("Slice", &["arbitrary-data", "begin", "end", "axis"], "cut"),
        );
        graph.node[1].input[0] = "cut".into();
        graph.output[0] = declaration("public-projection", FLOAT, &fixed_dims(&[end, 4]));
        assert_eq!(lower_constant_matmul(&mut candidate).unwrap(), expected);
    }
}

#[test]
fn shape_gather_slice_lineage_supports_symbolic_projection_without_intermediate_shapes() {
    let b = Dim::Symbol("request-rows".into());
    let s = Dim::Symbol("request-columns".into());
    let mut candidate = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            version: 11,
            ..Default::default()
        }],
        graph: MessageField::some(GraphProto {
            input: vec![declaration("index-data", INT64, &[b.clone(), s.clone()])],
            output: vec![
                declaration("all-scores", FLOAT, &[b.clone(), s.clone(), Dim::Fixed(6)]),
                declaration("unchanged-feature-copy", FLOAT, &[b, s, Dim::Fixed(4)]),
            ],
            initializer: vec![
                weights("lookup-one", 16, 4, 2),
                weights("lookup-two", 16, 4, 3),
                weights("projection-weight", 4, 6, 5),
                integer("positions", &[1, 16], &(0..16).collect::<Vec<_>>()),
                integer("column", &[], &[1]),
                integer("begin", &[1], &[0]),
                integer("which-axis", &[1], &[1]),
                integer("step", &[1], &[1]),
            ],
            node: {
                let mut unsqueeze = operation("Unsqueeze", &["length-scalar"], "length-vector");
                unsqueeze.attribute.push(ints_attribute("axes", &[0]));
                vec![
                    operation("Shape", &["index-data"], "input-layout"),
                    operation("Gather", &["input-layout", "column"], "length-scalar"),
                    unsqueeze,
                    operation(
                        "Slice",
                        &["positions", "begin", "length-vector", "which-axis", "step"],
                        "selected-positions",
                    ),
                    operation("Gather", &["lookup-one", "index-data"], "first-features"),
                    operation(
                        "Gather",
                        &["lookup-two", "selected-positions"],
                        "second-features",
                    ),
                    operation(
                        "Add",
                        &["first-features", "second-features"],
                        "combined-features",
                    ),
                    operation("Relu", &["combined-features"], "activation"),
                    operation("MatMul", &["activation", "projection-weight"], "all-scores"),
                    operation("Identity", &["first-features"], "unchanged-feature-copy"),
                ]
            },
            ..Default::default()
        }),
        ..Default::default()
    };
    assert!(candidate.graph.as_ref().unwrap().value_info.is_empty());
    let original = candidate.clone();
    let mut failures = Vec::new();
    let lowered = lower_constant_matmul(&mut candidate).unwrap();
    if lowered != 1 {
        failures.push(format!(
            "expected one shape-lineage lowering, got {lowered}"
        ));
    }
    for shape in [[1_i64, 3], [2, 1], [2, 5]] {
        let count = usize::try_from(shape[0] * shape[1]).unwrap();
        let input = (0..count)
            .map(|i| i64::try_from(i % 16).unwrap())
            .collect::<Vec<_>>();
        let mut observed = Vec::new();
        eprintln!("| Shape-driven synthetic {shape:?} | Seconds | Status |");
        eprintln!("|---|---:|---|");
        for (label, model) in [("original", &original), ("lowered", &candidate)] {
            let observation = (|| -> anyhow::Result<_> {
                use ort::value::Tensor as OrtTensor;
                use std::time::Instant;
                let mut session = cpu(model)?;
                let mut elapsed = 0.0;
                let mut snapshot = BTreeMap::new();
                for round in 0..4 {
                    let value = OrtTensor::from_array((shape, input.clone()))?;
                    let start = Instant::now();
                    let outputs = session.run(ort::inputs!["index-data" => value])?;
                    if round > 0 {
                        elapsed += start.elapsed().as_secs_f64();
                    }
                    snapshot.clear();
                    for (name, value) in outputs.iter() {
                        let (shape, data) = value.try_extract_tensor::<f32>()?;
                        snapshot.insert(name.to_owned(), (shape.to_vec(), data.to_vec()));
                    }
                }
                Ok((elapsed / 3.0, snapshot))
            })();
            match observation {
                Ok((elapsed, values)) => {
                    eprintln!("| {label} | {elapsed:.9} | measured |");
                    observed.push(Some(values));
                }
                Err(error) => {
                    eprintln!("| {label} | NOT RUN | {error} |");
                    failures.push(format!("{label}: {error}"));
                    observed.push(None);
                }
            }
        }
        if let [Some(expected), Some(actual)] = observed.as_slice() {
            if expected.keys().collect::<Vec<_>>() != actual.keys().collect::<Vec<_>>() {
                failures.push("output names differ".into());
                continue;
            }
            for (name, (expected_shape, expected_values)) in expected {
                let (actual_shape, actual_values) = &actual[name];
                if expected_shape != actual_shape
                    || expected_values.len() != actual_values.len()
                    || expected_values
                        .iter()
                        .zip(actual_values)
                        .any(|(a, b)| !a.is_finite() || !b.is_finite() || (a - b).abs() > 1e-5)
                {
                    failures.push(format!("shape-driven output differs: {name}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn corridor_model(public_intermediate: bool, dense_metadata: bool) -> ModelProto {
    let dims = vec![
        Dim::Symbol("rows".into()),
        Dim::Symbol("positions".into()),
        Dim::Fixed(3),
    ];
    let mut result = model(&dims, 4, false);
    let graph = result.graph.as_mut().unwrap();
    graph.initializer = vec![
        weights("first-map", 3, 5, 2),
        weights("shared-input-map", 3, 1, 3),
        weights("last-map", 5, 4, 4),
        TensorProto {
            name: "channel-bias".into(),
            data_type: FLOAT,
            dims: vec![1, 1, 5],
            float_data: payload(5, 7),
            ..Default::default()
        },
    ];
    for (name, value) in [
        ("root-two", std::f32::consts::SQRT_2),
        ("unit", 1.),
        ("half", 0.5),
    ] {
        graph.initializer.push(TensorProto {
            name: name.into(),
            data_type: FLOAT,
            float_data: vec![value],
            ..Default::default()
        });
    }
    let mut softmax = operation("Softmax", &["biased"], "probabilities");
    softmax.attribute.push(int_attribute("axis", -1));
    graph.node = vec![
        operation(
            "MatMul",
            &["arbitrary-data", "first-map"],
            "first-projection",
        ),
        operation(
            "MatMul",
            &["arbitrary-data", "shared-input-map"],
            "shared-projection",
        ),
        operation("Add", &["first-projection", "channel-bias"], "biased"),
        softmax,
        operation("Div", &["biased", "root-two"], "scaled"),
        operation("Erf", &["scaled"], "activation"),
        operation("Add", &["activation", "unit"], "shifted"),
        operation("Mul", &["biased", "shifted"], "diamond"),
        operation("Mul", &["diamond", "half"], "halved"),
        operation("Add", &["halved", "shared-projection"], "merged"),
        operation("MatMul", &["merged", "last-map"], "public-projection"),
        operation("Identity", &["arbitrary-data"], "public-copy"),
    ];
    for node in &mut graph.node {
        node.name = format!("original-node-{}", node.output[0]);
    }
    let mut intermediate_shape = dims.clone();
    intermediate_shape[2] = Dim::Fixed(5);
    graph
        .output
        .push(declaration("probabilities", FLOAT, &intermediate_shape));
    if public_intermediate {
        graph
            .output
            .push(declaration("diamond", FLOAT, &intermediate_shape));
    }
    if dense_metadata {
        let types = super::super::normalize::infer_types(graph).unwrap();
        let (tensors, _, _) = contracts(graph, &types, 11).unwrap();
        let public = graph
            .output
            .iter()
            .map(|value| value.name.as_str())
            .collect::<BTreeSet<_>>();
        graph.value_info = graph
            .node
            .iter()
            .flat_map(|node| &node.output)
            .filter(|name| !public.contains(name.as_str()))
            .filter_map(|name| {
                tensors
                    .get(name)
                    .map(|tensor| declaration(name, tensor.kind, &tensor.dims))
            })
            .collect();
    }
    result
}

#[test]
fn corridor_times_diamond_broadcast_shared_inputs_and_dense_metadata_before_quality() {
    let mut failures = Vec::new();
    for public_intermediate in [false, true] {
        let original = corridor_model(public_intermediate, false);
        let mut sparse = original.clone();
        let mut dense = corridor_model(public_intermediate, true);
        let sparse_count = lower_constant_matmul(&mut sparse).unwrap();
        let dense_count = lower_constant_matmul(&mut dense).unwrap();
        for shape in [[1_i64, 7, 3], [3, 2, 3], [2, 1, 3]] {
            let input = payload(usize::try_from(shape.iter().product::<i64>()).unwrap(), 13);
            let mut observations = Vec::new();
            eprintln!(
                "| Corridor {shape:?} public_intermediate={public_intermediate} | Seconds | Timing |"
            );
            eprintln!("|---|---:|---|");
            // Every original/lowered variant is timed before any quality or
            // structural assertion can reject a candidate or stop the loop.
            for (label, model) in [
                ("original", &original),
                ("corridor-sparse", &sparse),
                ("corridor-dense", &dense),
            ] {
                match observe(model, "arbitrary-data", &shape, &input) {
                    Ok((elapsed, outputs)) => {
                        eprintln!("| {label} | {elapsed:.9} | measured |");
                        observations.push(Some(outputs));
                    }
                    Err(error) => {
                        eprintln!("| {label} | NOT RUN | {error} |");
                        failures.push(format!("{label}: {error}"));
                        observations.push(None);
                    }
                }
            }
            if let Some(Some(reference)) = observations.first() {
                for (index, actual) in observations.iter().enumerate().skip(1) {
                    let Some(actual) = actual else { continue };
                    if reference.keys().collect::<Vec<_>>() != actual.keys().collect::<Vec<_>>() {
                        failures.push(format!("output inventory differs in variant {index}"));
                        continue;
                    }
                    for (name, (expected_shape, expected)) in reference {
                        let (actual_shape, actual) = &actual[name];
                        if expected_shape != actual_shape
                            || expected.len() != actual.len()
                            || expected.iter().zip(actual).any(|(left, right)| {
                                !left.is_finite()
                                    || !right.is_finite()
                                    || (left - right).abs() > 1e-5_f32.max(left.abs() * 1e-5)
                            })
                        {
                            failures.push(format!(
                                "corridor output {name} differs for {shape:?}, variant {index}"
                            ));
                        }
                    }
                }
            }
        }
        if sparse_count != 3 || dense_count != 3 {
            failures.push("expected all three generic projections to lower".into());
        }
        let old = original.graph.as_ref().unwrap();
        let packed = sparse.graph.as_ref().unwrap();
        let annotated = dense.graph.as_ref().unwrap();
        if packed.node != annotated.node || packed.initializer != annotated.initializer {
            failures.push("intermediate annotations forced extra execution/layout work".into());
        }
        if old.input != packed.input
            || old.output != packed.output
            || packed.initializer[..old.initializer.len()] != old.initializer
        {
            failures.push("original IO or initializer bytes changed".into());
        }
        let conv = packed
            .node
            .iter()
            .filter(|node| node.op_type == "Conv")
            .collect::<Vec<_>>();
        if conv.len() != 2 {
            failures.push("parallel corridor projections were not coalesced".into());
        }
        let packed_ops = [
            "biased",
            "scaled",
            "activation",
            "shifted",
            "diamond",
            "halved",
            "merged",
        ];
        let mut aliases = BTreeMap::new();
        for name in packed_ops {
            let source = old.node.iter().find(|node| node.output == [name]).unwrap();
            let matches = packed
                .node
                .iter()
                .filter(|node| node.name == source.name)
                .collect::<Vec<_>>();
            if matches.len() != 1
                || matches[0].op_type != source.op_type
                || matches[0].output == source.output
            {
                failures.push(format!(
                    "pointwise operation {name} was duplicated, omitted, or not propagated"
                ));
            } else {
                aliases.insert(name, matches[0].output[0].clone());
            }
        }
        if let (Some(merged), Some(last)) = (aliases.get("merged"), conv.last())
            && last.input[0] != *merged
        {
            failures.push("last projection repacked the pointwise corridor".into());
        }
        if packed
            .node
            .iter()
            .filter(|node| node.output == ["biased"])
            .count()
            != 1
        {
            failures.push("mixed-layout fanout was not restored exactly once".into());
        }
        let defined = annotated
            .node
            .iter()
            .flat_map(|node| node.output.iter())
            .chain(annotated.input.iter().map(|value| &value.name))
            .chain(annotated.initializer.iter().map(|value| &value.name))
            .collect::<BTreeSet<_>>();
        if annotated
            .value_info
            .iter()
            .any(|value| !defined.contains(&value.name))
        {
            failures.push("stale intermediate value_info remains".into());
        }
        for node in old.node.iter().filter(|node| node.op_type == "Softmax") {
            if !packed.node.contains(node) {
                failures.push("FP32 Softmax boundary changed".into());
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn corridor_stops_at_cast_normalization_control_and_opaque_consumers() {
    let mut candidate = corridor_model(false, false);
    candidate.opset_import[0].version = 17;
    let graph = candidate.graph.as_mut().unwrap();
    let mut cast = operation("Cast", &["biased"], "cast-copy");
    cast.attribute.push(int_attribute("to", i64::from(FLOAT)));
    let mut norm = operation(
        "LayerNormalization",
        &["biased", "channel-scale"],
        "norm-copy",
    );
    norm.attribute.push(int_attribute("axis", -1));
    norm.attribute.push(AttributeProto {
        name: "epsilon".into(),
        f: 1e-5,
        type_: EnumOrUnknown::new(AttributeType::FLOAT),
        ..Default::default()
    });
    graph.initializer.push(TensorProto {
        name: "channel-scale".into(),
        dims: vec![5],
        data_type: FLOAT,
        float_data: vec![1.; 5],
        ..Default::default()
    });
    let mut opaque = operation("NeverRemoveOpaque", &["biased"], "unused-opaque-output");
    opaque.domain = "external.test".into();
    let protected = vec![
        cast,
        norm,
        operation("Shape", &["biased"], "logical-shape"),
        operation("NonZero", &["biased"], "logical-indices"),
        opaque,
    ];
    graph.node.extend(protected.clone());
    graph.value_info.push(declaration(
        "unused-opaque-output",
        FLOAT,
        &[
            Dim::Symbol("rows".into()),
            Dim::Symbol("positions".into()),
            Dim::Fixed(5),
        ],
    ));
    assert_eq!(lower_constant_matmul(&mut candidate).unwrap(), 3);
    let graph = candidate.graph.as_ref().unwrap();
    for node in protected {
        assert!(
            graph.node.contains(&node),
            "boundary/opaque node changed: {}",
            node.op_type
        );
    }
    assert_eq!(
        graph
            .node
            .iter()
            .filter(|node| node.output == ["biased"])
            .count(),
        1
    );
    let restore = graph
        .node
        .iter()
        .position(|node| node.output == ["biased"])
        .unwrap();
    assert!(
        graph
            .node
            .iter()
            .position(|node| node.op_type == "Softmax")
            .unwrap()
            > restore
    );
    assert!(
        graph
            .node
            .iter()
            .position(|node| node.op_type == "NeverRemoveOpaque")
            .unwrap()
            > restore
    );
}

#[test]
fn corridor_refuses_unproven_broadcasts_wrong_dtypes_and_different_prefix_anchors() {
    let base = corridor_model(false, false);
    for role in [
        "dynamic",
        "unknown-leading",
        "wrong-dtype",
        "different-anchor",
    ] {
        let mut candidate = base.clone();
        let graph = candidate.graph.as_mut().unwrap();
        if role == "different-anchor" {
            let mut cast = operation("Cast", &["arbitrary-data"], "second-origin");
            cast.attribute.push(int_attribute("to", i64::from(FLOAT)));
            graph.node.insert(0, cast);
            graph
                .node
                .iter_mut()
                .find(|node| node.output == ["shared-projection"])
                .unwrap()
                .input[0] = "second-origin".into();
        } else {
            let bias = graph
                .initializer
                .iter()
                .position(|value| value.name == "channel-bias")
                .unwrap();
            match role {
                "dynamic" => {
                    graph.initializer.remove(bias);
                    graph
                        .input
                        .push(declaration("channel-bias", FLOAT, &fixed_dims(&[1, 1, 5])));
                }
                "unknown-leading" => {
                    graph.initializer[bias].dims = vec![2, 5];
                    graph.initializer[bias].float_data = payload(10, 7);
                }
                _ => {
                    let bias = &mut graph.initializer[bias];
                    bias.data_type = FLOAT16;
                    bias.raw_data = bias
                        .float_data
                        .iter()
                        .flat_map(|value| half::f16::from_f32(*value).to_bits().to_le_bytes())
                        .collect();
                    bias.float_data.clear();
                }
            }
        }
        let blocked_output = if role == "different-anchor" {
            "merged"
        } else {
            "biased"
        };
        let before = graph
            .node
            .iter()
            .find(|node| node.output == [blocked_output])
            .unwrap()
            .clone();
        lower_constant_matmul(&mut candidate).unwrap();
        assert!(
            candidate.graph.as_ref().unwrap().node.contains(&before),
            "incorrect corridor acceptance for {role}"
        );
    }
}

#[test]
fn corridor_preserves_preselected_half_islands_and_every_cpu_snapshot() {
    let mut original = corridor_model(false, false);
    let graph = original.graph.as_mut().unwrap();
    graph.node.retain(|node| node.op_type != "Softmax");
    graph.output.retain(|value| value.name != "probabilities");
    graph
        .node
        .iter_mut()
        .find(|node| node.output == ["public-projection"])
        .unwrap()
        .output[0] = "interior-projection".into();
    graph.initializer.push(weights("public-head", 4, 2, 11));
    graph.node.push(operation(
        "MatMul",
        &["interior-projection", "public-head"],
        "public-projection",
    ));
    let shape = [
        Dim::Symbol("rows".into()),
        Dim::Symbol("positions".into()),
        Dim::Fixed(2),
    ];
    graph.output[0] = declaration("public-projection", FLOAT, &shape);
    let report = super::super::precision::lower(&mut original).unwrap();
    let mut candidate = original.clone();
    let (lowered, removed_restorations) =
        lower_with_restorations(&mut candidate, &report.restoration_casts).unwrap();
    let mut failures = Vec::new();
    for actual in [[1_i64, 7, 3], [2, 3, 3]] {
        let input = payload(usize::try_from(actual.iter().product::<i64>()).unwrap(), 19);
        let mut observations = Vec::new();
        eprintln!("| Preselected FP16 corridor {actual:?} | Seconds | Timing |");
        eprintln!("|---|---:|---|");
        for (label, model) in [
            ("preselected-original", &original),
            ("preselected-corridor", &candidate),
        ] {
            match observe(model, "arbitrary-data", &actual, &input) {
                Ok((elapsed, outputs)) => {
                    eprintln!("| {label} | {elapsed:.9} | measured |");
                    observations.push(Some(outputs));
                }
                Err(error) => {
                    eprintln!("| {label} | NOT RUN | {error} |");
                    failures.push(format!("{label}: {error}"));
                    observations.push(None);
                }
            }
        }
        if let [Some(expected), Some(actual)] = observations.as_slice() {
            if expected.keys().collect::<Vec<_>>() != actual.keys().collect::<Vec<_>>() {
                failures.push("preselected output/snapshot inventory differs".into());
                continue;
            }
            for (name, (expected_shape, expected)) in expected {
                let (actual_shape, actual) = &actual[name];
                if expected_shape != actual_shape
                    || expected.len() != actual.len()
                    || expected.iter().zip(actual).any(|(left, right)| {
                        !left.is_finite()
                            || !right.is_finite()
                            || (left - right).abs() > 1e-3_f32.max(left.abs() * 1e-3)
                    })
                {
                    failures.push(format!("preselected snapshot {name} differs"));
                }
            }
        }
    }
    if report.converted_nodes == 0 || lowered != 4 {
        failures.push("preselected precision/projection coverage was not exercised".into());
    }
    let old = original.graph.as_ref().unwrap();
    let new = candidate.graph.as_ref().unwrap();
    if new
        .node
        .iter()
        .filter(|node| node.op_type == "Conv")
        .count()
        != 3
    {
        failures.push("preselected parallel half projections did not share a convolution".into());
    }
    if old.input != new.input
        || old.output != new.output
        || new.initializer[..old.initializer.len()] != old.initializer
    {
        failures.push("preselected source tensor bytes or public contract changed".into());
    }
    let used = old
        .node
        .iter()
        .flat_map(|node| &node.input)
        .chain(old.output.iter().map(|value| &value.name))
        .collect::<BTreeSet<_>>();
    let expected_casts = old
        .node
        .iter()
        .filter(|node| node.op_type == "Cast")
        .filter(|node| {
            !report
                .restoration_casts
                .iter()
                .any(|record| record.node() == *node)
                || node.output.iter().any(|name| used.contains(name))
        })
        .cloned()
        .collect::<Vec<_>>();
    let actual_casts = new
        .node
        .iter()
        .filter(|node| node.op_type == "Cast")
        .cloned()
        .collect::<Vec<_>>();
    if removed_restorations == 0 || expected_casts != actual_casts {
        failures.push("layout propagation crossed or changed precision Cast boundaries".into());
    }
    let types = super::super::normalize::infer_types(new).unwrap();
    if !new
        .node
        .iter()
        .any(|node| node.op_type == "Erf" && types.get(&node.output[0]) == Some(&FLOAT16))
    {
        failures.push("half pointwise corridor was not exercised".into());
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn only_exact_unused_compiler_restorations_are_removed_and_live_boundaries_remain() {
    let mut original = model(&fixed_dims(&[2, 3]), 2, false);
    original.opset_import[0].version = 17;
    let graph = original.graph.as_mut().unwrap();
    graph.initializer = vec![
        weights("first", 3, 5, 1),
        weights("last", 5, 2, 2),
        TensorProto {
            name: "gamma".into(),
            dims: vec![5],
            data_type: FLOAT,
            float_data: vec![1.; 5],
            ..Default::default()
        },
    ];
    let mut user_cast = operation("Cast", &["arbitrary-data"], "unused-user-cast");
    user_cast.name = "__mesh_ane_precision_cast_0".into();
    user_cast
        .attribute
        .push(int_attribute("to", i64::from(FLOAT)));
    let mut norm = operation("LayerNormalization", &["feature", "gamma"], "normalized");
    norm.attribute.push(int_attribute("axis", -1));
    graph.node = vec![
        user_cast.clone(),
        operation("MatMul", &["arbitrary-data", "first"], "feature"),
        operation("Relu", &["feature"], "positive"),
        operation("Erf", &["positive"], "activation"),
        operation("MatMul", &["activation", "last"], "public-projection"),
        operation("Identity", &["arbitrary-data"], "public-copy"),
        norm.clone(),
    ];
    graph
        .output
        .push(declaration("normalized", FLOAT, &fixed_dims(&[2, 5])));
    graph
        .value_info
        .push(declaration("positive", FLOAT, &fixed_dims(&[2, 5])));
    let report = super::super::precision::lower(&mut original).unwrap();
    let dead = report
        .restoration_casts
        .iter()
        .find(|record| record.node().output == ["positive"])
        .unwrap()
        .node();
    let live_norm = report
        .restoration_casts
        .iter()
        .find(|record| record.node().output == ["feature"])
        .unwrap()
        .node();
    let mut candidate = original.clone();
    let (_, removed) = lower_with_restorations(&mut candidate, &report.restoration_casts).unwrap();
    let graph = candidate.graph.as_ref().unwrap();
    assert!(removed > 0);
    assert!(
        graph.node.contains(&user_cast),
        "user Cast with compiler-like spelling was removed"
    );
    assert!(!graph.node.contains(dead));
    assert!(
        graph
            .value_info
            .iter()
            .all(|value| value.name != "positive")
    );
    assert!(graph.node.contains(live_norm));
    assert!(graph.node.contains(&norm));

    let mut public = original.clone();
    public.graph.as_mut().unwrap().output.push(declaration(
        "positive",
        FLOAT,
        &fixed_dims(&[2, 5]),
    ));
    let output_contract = public.graph.as_ref().unwrap().output.clone();
    lower_with_restorations(&mut public, &report.restoration_casts).unwrap();
    assert!(public.graph.as_ref().unwrap().node.contains(dead));
    assert_eq!(public.graph.as_ref().unwrap().output, output_contract);

    let mut changed_identity = original.clone();
    let changed = changed_identity
        .graph
        .as_mut()
        .unwrap()
        .node
        .iter_mut()
        .find(|node| &**node == dead)
        .unwrap();
    changed.name = "changed-after-precision".into();
    let changed = changed.clone();
    lower_with_restorations(&mut changed_identity, &report.restoration_casts).unwrap();
    assert!(
        changed_identity
            .graph
            .as_ref()
            .unwrap()
            .node
            .contains(&changed),
        "stale provenance matched a different node"
    );

    for nested in [true, false] {
        let mut refused = original.clone();
        if nested {
            let mut capture = operation("If", &[], "captured-result");
            capture.attribute.push(AttributeProto {
                name: "then_branch".into(),
                type_: EnumOrUnknown::new(AttributeType::GRAPH),
                g: MessageField::some(GraphProto {
                    node: vec![operation("Identity", &["positive"], "captured")],
                    output: vec![declaration("captured", FLOAT, &fixed_dims(&[2, 5]))],
                    ..Default::default()
                }),
                ..Default::default()
            });
            refused.graph.as_mut().unwrap().node.push(capture);
        } else {
            refused
                .functions
                .push(onnx_protobuf::FunctionProto::default());
        }
        let before = refused.write_to_bytes().unwrap();
        assert_eq!(
            lower_with_restorations(&mut refused, &report.restoration_casts).unwrap(),
            (0, 0)
        );
        assert_eq!(
            refused.write_to_bytes().unwrap(),
            before,
            "noneligible graph was pruned"
        );
    }
}

fn parallel_projection_model(
    dims: &[Dim],
    widths: &[i64],
    shared: bool,
    normalized: bool,
) -> ModelProto {
    let hidden = match dims.last().unwrap() {
        Dim::Fixed(value) => *value,
        _ => unreachable!(),
    };
    let mut result = model(dims, widths[0], false);
    result.opset_import[0].version = 17;
    let graph = result.graph.as_mut().unwrap();
    graph.node.clear();
    graph.output.clear();
    graph.initializer.clear();
    let input = if normalized {
        graph.initializer.push(TensorProto {
            name: "normalization-scale".into(),
            data_type: FLOAT,
            dims: vec![hidden],
            float_data: vec![1.; usize::try_from(hidden).unwrap()],
            ..Default::default()
        });
        let mut norm = operation(
            "LayerNormalization",
            &["arbitrary-data", "normalization-scale"],
            "normalized-input",
        );
        norm.attribute.push(int_attribute("axis", -1));
        graph.node.push(norm);
        "normalized-input"
    } else {
        "arbitrary-data"
    };
    for (index, width) in widths.iter().enumerate() {
        let weight = format!("projection-weight-{}", if shared { 0 } else { index });
        if !shared || index == 0 {
            graph
                .initializer
                .push(weights(&weight, hidden, *width, index + 3));
        }
        let output = format!("parallel-{index}");
        let mut projection = operation("MatMul", &[input, &weight], &output);
        projection.name = format!("source-projection-{index}");
        projection.doc_string = format!("source projection documentation {index}");
        projection
            .metadata_props
            .push(onnx_protobuf::StringStringEntryProto {
                key: "source-contract".into(),
                value: index.to_string(),
                ..Default::default()
            });
        graph.node.push(projection);
        let mut shape = dims[..dims.len() - 1].to_vec();
        shape.push(Dim::Fixed(*width));
        graph.output.push(declaration(&output, FLOAT, &shape));
        let activated = format!("positive-{index}");
        graph.node.push(operation("Relu", &[&output], &activated));
        graph.output.push(declaration(&activated, FLOAT, &shape));
        // This original-layout consumer executes before the next sibling is
        // defined; the same value also has the packed Relu fanout above.
        if index == 0 {
            let mut softmax = operation("Softmax", &[&output], "early-probabilities");
            softmax.attribute.push(int_attribute("axis", -1));
            graph.node.push(softmax);
            graph
                .output
                .push(declaration("early-probabilities", FLOAT, &shape));
        }
    }
    graph
        .node
        .push(operation("Identity", &["arbitrary-data"], "public-copy"));
    graph.output.push(declaration("public-copy", FLOAT, dims));
    result
}

#[test]
fn coalescing_times_two_three_interleaved_projections_dynamic_ranks_and_shared_weights() {
    let mut failures = Vec::new();
    for (dims, actual, widths, shared, normalized) in [
        (fixed_dims(&[3, 5]), vec![3, 5], vec![3, 7], false, false),
        (
            fixed_dims(&[2, 3, 5]),
            vec![2, 3, 5],
            vec![2, 4, 6],
            false,
            true,
        ),
        (
            vec![
                Dim::Symbol("arbitrary-leading".into()),
                Dim::Symbol("arbitrary-rows".into()),
                Dim::Fixed(5),
            ],
            vec![1, 7, 5],
            vec![4, 4, 4],
            true,
            true,
        ),
        (
            vec![
                Dim::Symbol("arbitrary-leading".into()),
                Dim::Unknown,
                Dim::Fixed(5),
            ],
            vec![3, 2, 5],
            vec![4, 4],
            true,
            false,
        ),
        (
            vec![
                Dim::Symbol("outer".into()),
                Dim::Unknown,
                Dim::Symbol("inner".into()),
                Dim::Fixed(5),
            ],
            vec![2, 1, 4, 5],
            vec![2, 3, 7],
            false,
            true,
        ),
    ] {
        let original = parallel_projection_model(&dims, &widths, shared, normalized);
        let mut coalesced = original.clone();
        let count = lower_constant_matmul(&mut coalesced).unwrap();
        let input = payload(
            actual
                .iter()
                .map(|value| usize::try_from(*value).unwrap())
                .product(),
            23,
        );
        let mut observations = Vec::new();
        eprintln!(
            "| Parallel projections {actual:?} widths={widths:?} shared={shared} | Seconds | Timing | Quality |"
        );
        eprintln!("|---|---:|---|---|");
        for (label, candidate) in [("original", &original), ("coalesced", &coalesced)] {
            match observe(candidate, "arbitrary-data", &actual, &input) {
                Ok((seconds, outputs)) => {
                    observations.push((label, Some(seconds), Some(outputs), None))
                }
                Err(error) => observations.push((label, None, None, Some(error.to_string()))),
            }
        }
        // Complete both timings before evaluating quality, so a broken result
        // cannot suppress the competing variant or any later case.
        let quality_matches = if let [(_, _, Some(reference), _), (_, _, Some(candidate), _)] =
            observations.as_slice()
        {
            reference.keys().eq(candidate.keys())
                && reference.iter().all(|(name, (shape, expected))| {
                    let (actual_shape, actual) = &candidate[name];
                    shape == actual_shape
                        && expected.len() == actual.len()
                        && expected.iter().zip(actual).all(|(left, right)| {
                            left.is_finite()
                                && right.is_finite()
                                && (left - right).abs() <= 1e-5_f32.max(left.abs() * 1e-5)
                        })
                })
        } else {
            false
        };
        for (label, seconds, _, error) in &observations {
            if let Some(seconds) = seconds {
                eprintln!(
                    "| {label} | {seconds:.9} | measured | {} |",
                    if *label == "original" {
                        "REFERENCE"
                    } else if quality_matches {
                        "PASS"
                    } else {
                        "FAIL"
                    }
                );
            } else {
                eprintln!(
                    "| {label} | NOT RUN | {} | UNPROVEN |",
                    error.as_deref().unwrap_or("native result missing")
                );
                failures.push(format!(
                    "{label}: {}",
                    error.as_deref().unwrap_or("native result missing")
                ));
            }
        }
        if !quality_matches {
            failures.push(format!(
                "parallel projection output differs: {actual:?} {widths:?}"
            ));
        }
        let old = original.graph.as_ref().unwrap();
        let new = coalesced.graph.as_ref().unwrap();
        if count != widths.len()
            || old.input != new.input
            || old.output != new.output
            || new.initializer[..old.initializer.len()] != old.initializer
        {
            failures.push(
                "coalescing changed coverage, public IO or original initializer bytes".into(),
            );
        }
        if new
            .node
            .iter()
            .filter(|node| node.op_type == "Conv")
            .count()
            != 1
        {
            failures.push("parallel projections did not become one convolution".into());
        }
        let expected_weights = old
            .node
            .iter()
            .filter(|node| node.op_type == "MatMul")
            .map(|node| node.input[1].clone())
            .collect::<Vec<_>>();
        if new
            .node
            .iter()
            .filter(|node| {
                node.op_type == "Concat"
                    && attribute_int(node, "axis", 0) == Some(1)
                    && node.input == expected_weights
            })
            .count()
            != 1
        {
            failures.push(
                "weights were not concatenated by references in original member order".into(),
            );
        }
        let early = new
            .node
            .iter()
            .position(|node| node.op_type == "Softmax")
            .unwrap();
        let slices = new
            .node
            .iter()
            .enumerate()
            .filter(|(_, node)| {
                node.op_type == "Slice"
                    && node.input.get(3).is_some_and(|name| {
                        new.initializer
                            .iter()
                            .any(|value| value.name == *name && value.int64_data == [1])
                    })
            })
            .collect::<Vec<_>>();
        if slices.len() != widths.len() || slices.iter().any(|(index, _)| *index >= early) {
            failures.push(
                "packed sibling slices were not available before interleaved consumers".into(),
            );
        }
        for node in old
            .node
            .iter()
            .filter(|node| matches!(node.op_type.as_str(), "LayerNormalization" | "Softmax"))
        {
            if !new.node.contains(node) {
                failures.push("original normalization/Softmax boundary changed".into());
            }
        }
        for source in old.node.iter().filter(|node| node.op_type == "MatMul") {
            let restored = new.node.iter().find(|node| node.output == source.output);
            if restored.is_none_or(|node| {
                node.name != source.name
                    || node.doc_string != source.doc_string
                    || node.metadata_props != source.metadata_props
            }) {
                failures.push("source MatMul metadata was not retained on its restoration".into());
            }
        }
        let mut defined = new
            .input
            .iter()
            .map(|value| value.name.as_str())
            .chain(new.initializer.iter().map(|value| value.name.as_str()))
            .collect::<BTreeSet<_>>();
        for node in &new.node {
            if node
                .input
                .iter()
                .any(|name| !name.is_empty() && !defined.contains(name.as_str()))
            {
                failures.push("coalescing broke original topological ordering".into());
            }
            for name in &node.output {
                if !defined.insert(name) {
                    failures.push("coalescing duplicated a tensor definition".into());
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn coalescing_requires_actual_input_identity_and_original_immutable_rhs_contracts() {
    let base = parallel_projection_model(&fixed_dims(&[2, 3]), &[4, 5], false, false);
    for reason in [
        "different-input",
        "dtype",
        "inner-width",
        "dynamic",
        "overridable",
        "late-constant",
    ] {
        let mut candidate = base.clone();
        let graph = candidate.graph.as_mut().unwrap();
        let member = graph
            .node
            .iter()
            .position(|node| node.output == ["parallel-1"])
            .unwrap();
        match reason {
            "different-input" => {
                graph.node[member].input[0] = "same-value-new-identity".into();
                graph.node.insert(
                    member,
                    operation("Identity", &["arbitrary-data"], "same-value-new-identity"),
                );
            }
            "dtype" => graph.initializer[1].data_type = FLOAT16,
            "inner-width" => graph.initializer[1].dims[0] = 2,
            "dynamic" | "overridable" => {
                graph.input.push(declaration(
                    "projection-weight-1",
                    FLOAT,
                    &fixed_dims(&[3, 5]),
                ));
                if reason == "dynamic" {
                    graph.initializer.remove(1);
                }
            }
            "late-constant" => {
                graph.node[member].input[1] = "late-produced-weight".into();
                graph.node.insert(
                    member,
                    operation("Identity", &["projection-weight-1"], "late-produced-weight"),
                );
            }
            _ => unreachable!(),
        }
        let source_nodes = graph.node.clone();
        let source_initializers = graph.initializer.clone();
        lower_constant_matmul(&mut candidate).unwrap();
        let graph = candidate.graph.as_ref().unwrap();
        assert!(
            !graph
                .node
                .iter()
                .any(|node| node.op_type == "Concat" && attribute_int(node, "axis", 0) == Some(1)),
            "unexpected coalescing for {reason}"
        );
        assert_eq!(
            graph.initializer[..source_initializers.len()],
            source_initializers,
            "source bytes changed for {reason}"
        );
        if matches!(reason, "dynamic" | "overridable") {
            assert!(
                graph.node.contains(
                    source_nodes
                        .iter()
                        .find(|node| node.output == ["parallel-1"])
                        .unwrap()
                ),
                "dynamic/overridable MatMul changed"
            );
        }
    }
    let mut overflow = base;
    overflow.graph.as_mut().unwrap().initializer[0].dims[1] = i64::MAX;
    let graph = overflow.graph.as_ref().unwrap();
    let types = super::super::normalize::infer_types(graph).unwrap();
    let (tensors, constants, symbols) = contracts(graph, &types, 17).unwrap();
    assert!(
        projection_groups(graph, &tensors, &constants, &symbols).is_empty(),
        "combined output-width overflow must reject the group"
    );
}

#[test]
fn coalesced_packed_only_members_keep_source_metadata_on_their_slices() {
    let mut candidate = parallel_projection_model(&fixed_dims(&[2, 3]), &[4, 5, 6], false, false);
    candidate
        .graph
        .as_mut()
        .unwrap()
        .output
        .retain(|value| !matches!(value.name.as_str(), "parallel-1" | "parallel-2"));
    let sources = candidate
        .graph
        .as_ref()
        .unwrap()
        .node
        .iter()
        .filter(|node| node.op_type == "MatMul")
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(lower_constant_matmul(&mut candidate).unwrap(), 3);
    let graph = candidate.graph.as_ref().unwrap();
    for source in &sources[1..] {
        let aliases = graph
            .node
            .iter()
            .filter(|node| node.name == source.name)
            .collect::<Vec<_>>();
        assert_eq!(aliases.len(), 1);
        assert_eq!(aliases[0].op_type, "Slice");
        assert_eq!(aliases[0].doc_string, source.doc_string);
        assert_eq!(aliases[0].metadata_props, source.metadata_props);
    }
}
