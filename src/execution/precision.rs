//! Conservative, model-independent FP16 islands with unchanged public tensor IO.
//!
//! This is a numerical optimization, not a lossless transformation. It never
//! clamps constants and does not imply that the resulting graph executes on ANE.
use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use half::f16;
use onnx_protobuf::{
    AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto,
    attribute_proto::AttributeType, type_proto,
};
use protobuf::{EnumOrUnknown, MessageField};
use serde::Serialize;

const FLOAT: i32 = 1;
const INT32: i32 = 6;
const INT64: i32 = 7;
const BOOL: i32 = 9;
const FLOAT16: i32 = 10;

#[derive(Clone, Debug, Default, Serialize)]
pub(super) struct Report {
    pub converted_nodes: usize,
    pub converted_initializers: usize,
    pub inserted_casts: usize,
    pub retained_operators: BTreeMap<String, usize>,
    pub reasons: Vec<String>,
}

/// Lower safe, flat standard-ONNX operator islands. Unsupported graph features
/// return an unchanged model and a reason, rather than breaking CPU execution.
/// The caller owns any filesystem/cache writes; this function performs none.
pub(super) fn lower(model: &mut ModelProto) -> Result<Report> {
    lower_with_policy(model, true)
}

/// Round a private, fixed-graph candidate to FP16, including its internal
/// boundaries. The caller must separately qualify the numerical change.
pub(super) fn lower_private_fp16(model: &mut ModelProto) -> Result<()> {
    preflight(model).map_err(anyhow::Error::msg)?;
    let graph = model
        .graph
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("missing private FP16 graph"))?;
    let lower_dtype = |kind: &mut i32| -> Result<()> {
        match *kind {
            FLOAT => *kind = FLOAT16,
            FLOAT16 | INT64 | BOOL | INT32 => {}
            _ => anyhow::bail!("unsupported tensor type in private FP16 graph: {kind}"),
        }
        Ok(())
    };
    let lower_tensor = |tensor: &mut TensorProto| -> Result<()> {
        if tensor.data_type == FLOAT {
            return convert_tensor(tensor).map_err(anyhow::Error::msg);
        }
        anyhow::ensure!(
            tensor.external_data.is_empty() && tensor.data_location.value() == 0,
            "private FP16 graph requires embedded tensors"
        );
        lower_dtype(&mut tensor.data_type)
    };
    for value in graph
        .input
        .iter_mut()
        .chain(&mut graph.output)
        .chain(&mut graph.value_info)
    {
        let Some(type_proto::Value::TensorType(tensor)) =
            value.type_.as_mut().and_then(|ty| ty.value.as_mut())
        else {
            anyhow::bail!("private FP16 graph requires tensor values");
        };
        lower_dtype(&mut tensor.elem_type)?;
    }
    for tensor in &mut graph.initializer {
        lower_tensor(tensor)?;
    }
    for node in &mut graph.node {
        anyhow::ensure!(
            standard(node)
                && matches!(
                    node.op_type.as_str(),
                    "Add"
                        | "Cast"
                        | "Concat"
                        | "Constant"
                        | "Conv"
                        | "Div"
                        | "Erf"
                        | "Gather"
                        | "Gemm"
                        | "Identity"
                        | "MatMul"
                        | "Mul"
                        | "Pow"
                        | "ReduceMean"
                        | "Relu"
                        | "Reshape"
                        | "Shape"
                        | "Slice"
                        | "Softmax"
                        | "Sqrt"
                        | "Squeeze"
                        | "Sub"
                        | "Tanh"
                        | "Transpose"
                        | "Unsqueeze"
                ),
            "unsupported private FP16 operation {}",
            node.op_type
        );
        for attribute in &mut node.attribute {
            if let Some(tensor) = attribute.t.as_mut() {
                lower_tensor(tensor)?;
            }
            if node.op_type == "Cast" && attribute.name == "to" {
                let mut kind = i32::try_from(attribute.i)?;
                lower_dtype(&mut kind)?;
                attribute.i = i64::from(kind);
            }
            anyhow::ensure!(
                node.op_type != "Constant" || attribute.name == "value" && attribute.t.is_some(),
                "private FP16 graph requires tensor-form constants"
            );
        }
    }
    Ok(())
}

/// Preserve the original normalization precision inside a private FP16 graph.
/// Match the original formula first so the promotion remains local to proven
/// reductions, centering, scaling and their immutable constants.
pub(super) fn lower_private_fp16_with_full_norm(model: &mut ModelProto) -> Result<()> {
    let (layers, opset) = super::layer_norm::float32_layer_norms(model);
    let layers = layers
        .into_iter()
        .filter_map(|(position, layer)| {
            let scale = layer.immutable_scale?;
            Some((position, layer.input, scale, layer.epsilon))
        })
        .collect::<Vec<_>>();
    anyhow::ensure!(
        !layers.is_empty(),
        "no complete FP32 normalization to retain"
    );
    let source = model
        .graph
        .as_ref()
        .expect("layer matcher checks the graph");
    let scales: BTreeMap<_, _> = source
        .initializer
        .iter()
        .filter(|tensor| layers.iter().any(|(_, _, scale, _)| *scale == tensor.name))
        .map(|tensor| (tensor.name.clone(), tensor.clone()))
        .collect();
    anyhow::ensure!(
        layers
            .iter()
            .all(|(_, _, scale, _)| scales.contains_key(scale))
    );
    lower_private_fp16(model)?;
    let graph = model
        .graph
        .as_mut()
        .expect("private precision lowering checks the graph");
    let mut names = Names::new(graph);
    let scales = scales
        .into_iter()
        .map(|(original, mut tensor)| {
            tensor.name = names.fresh("normalization_scale");
            let name = tensor.name.clone();
            graph.initializer.push(tensor);
            (original, name)
        })
        .collect::<BTreeMap<_, _>>();
    let axis = names.fresh("normalization_axis");
    if opset >= 18 {
        graph.initializer.push(TensorProto {
            name: axis.clone(),
            dims: vec![1],
            data_type: INT64,
            int64_data: vec![-1],
            ..Default::default()
        });
    }
    let mut layers = layers.into_iter().peekable();
    for (index, node) in std::mem::take(&mut graph.node).into_iter().enumerate() {
        if layers
            .peek()
            .is_none_or(|(position, ..)| *position != index)
        {
            graph.node.push(node);
            continue;
        }
        let (_, source_input, scale, source_epsilon) =
            layers.next().expect("the matching layer was just observed");
        let scale = &scales[&scale];
        let epsilon = names.fresh("normalization_epsilon");
        graph.initializer.push(TensorProto {
            name: epsilon.clone(),
            data_type: FLOAT,
            float_data: vec![source_epsilon],
            ..Default::default()
        });
        let [
            input,
            mean,
            centered,
            square,
            variance,
            regularized,
            deviation,
            normalized,
            scaled,
        ] = [(); 9].map(|_| names.fresh("normalization_f32"));
        let emit = |op: &str, operands: &[&str], output: &str| NodeProto {
            op_type: op.into(),
            input: operands.iter().map(|value| (*value).to_owned()).collect(),
            output: vec![output.to_owned()],
            ..Default::default()
        };
        let reduce = |value: &str, output: &str| {
            let mut node = emit("ReduceMean", &[value], output);
            if opset >= 18 {
                node.input.push(axis.clone());
            } else {
                node.attribute.push(AttributeProto {
                    name: "axes".into(),
                    type_: EnumOrUnknown::new(AttributeType::INTS),
                    ints: vec![-1],
                    ..Default::default()
                });
            }
            node
        };
        graph.node.extend([
            cast(&source_input, &input, FLOAT, &mut names),
            reduce(&input, &mean),
            emit("Sub", &[&input, &mean], &centered),
            emit("Mul", &[&centered, &centered], &square),
            reduce(&square, &variance),
            emit("Add", &[&variance, &epsilon], &regularized),
            emit("Sqrt", &[&regularized], &deviation),
            emit("Div", &[&centered, &deviation], &normalized),
            emit("Mul", &[&normalized, scale], &scaled),
            cast(&scaled, &node.output[0], FLOAT16, &mut names),
        ]);
    }
    Ok(())
}

/// Retain only exact FP32 Add outputs reported by a compiler lowering pass.
/// The caller supplies provenance; tensor names/prefixes never select policy.
/// Unchanged graphs should use `lower`, preserving the previous policy.
pub(super) fn lower_with_retained_values(
    model: &mut ModelProto,
    retained_values: &BTreeSet<String>,
) -> Result<Report> {
    lower_with_policy_and_retained_values(model, true, retained_values, false)
}

/// Keep the normalization inputs and a wider output frontier in FP32 for a
/// shape that has already been screened for the long attention rewrite.
pub(super) fn lower_with_attention_guard(
    model: &mut ModelProto,
    retained_values: &BTreeSet<String>,
) -> Result<Report> {
    lower_with_policy_and_retained_values(model, true, retained_values, true)
}

fn lower_with_policy(model: &mut ModelProto, preserve_outputs: bool) -> Result<Report> {
    lower_with_policy_and_retained_values(model, preserve_outputs, &BTreeSet::new(), false)
}

fn lower_with_policy_and_retained_values(
    model: &mut ModelProto,
    preserve_outputs: bool,
    retained_values: &BTreeSet<String>,
    guard_long_attention: bool,
) -> Result<Report> {
    let mut report = Report::default();
    if let Err(reason) = preflight(model) {
        report.reasons.push(reason);
        return Ok(report);
    }
    let Some(source) = model.graph.as_ref() else {
        report.reasons.push("model has no graph".into());
        return Ok(report);
    };
    // Work transactionally. In particular, a late type/storage problem must not
    // leave an arbitrary user's graph partly rewritten.
    let mut graph = source.clone();
    if let Err(reason) = lower_graph(
        &mut graph,
        &mut report,
        preserve_outputs,
        retained_values,
        guard_long_attention,
    ) {
        return Ok(Report {
            reasons: vec![reason],
            ..Report::default()
        });
    }
    if report.converted_nodes == 0 {
        report
            .reasons
            .push("no eligible FP32 operator islands".into());
    } else {
        model.graph = MessageField::some(graph);
    }
    Ok(report)
}

fn preflight(model: &ModelProto) -> std::result::Result<(), String> {
    if !model.functions.is_empty() || !model.training_info.is_empty() {
        return Err("local functions or training graphs retain original precision".into());
    }
    let versions = model
        .opset_import
        .iter()
        .filter(|entry| entry.domain.is_empty() || entry.domain == "ai.onnx")
        .map(|entry| entry.version)
        .collect::<Vec<_>>();
    if versions.len() != 1 || !(9..=23).contains(&versions[0]) {
        return Err("FP16 preparation supports one standard ONNX opset in 9..=23".into());
    }
    let graph = model.graph.as_ref().ok_or("model has no graph")?;
    if !graph.sparse_initializer.is_empty() || !graph.quantization_annotation.is_empty() {
        return Err(
            "sparse initializers or quantization annotations retain original precision".into(),
        );
    }
    if graph
        .input
        .iter()
        .chain(&graph.output)
        .any(|v| dtype(v).is_none())
    {
        return Err("non-tensor or untyped public IO retains original precision".into());
    }
    for tensor in &graph.initializer {
        if tensor.data_type == FLOAT {
            float_values(tensor)?;
        }
    }
    for node in &graph.node {
        if !node.overload.is_empty() || matches!(node.op_type.as_str(), "If" | "Loop" | "Scan") {
            return Err("control flow or overloaded operators retain original precision".into());
        }
        for attr in &node.attribute {
            if attr.g.is_some() || !attr.graphs.is_empty() {
                return Err("nested graphs retain original precision".into());
            }
            if attr.sparse_tensor.is_some()
                || !attr.sparse_tensors.is_empty()
                || attr.tp.is_some()
                || !attr.type_protos.is_empty()
                || !attr.tensors.is_empty()
                || !attr.ref_attr_name.is_empty()
            {
                return Err(
                    "sparse, type-valued or referenced attributes retain original precision".into(),
                );
            }
            if let Some(tensor) = attr.t.as_ref() {
                if !matches!(node.op_type.as_str(), "Constant" | "ConstantOfShape")
                    || attr.name != "value"
                {
                    return Err(format!(
                        "unsupported tensor attribute on {} retains original precision",
                        node.op_type
                    ));
                }
                if tensor.data_type == FLOAT {
                    float_values(tensor)?;
                }
            }
        }
    }
    Ok(())
}

fn lower_graph(
    graph: &mut GraphProto,
    report: &mut Report,
    preserve_outputs: bool,
    retained_values: &BTreeSet<String>,
    guard_long_attention: bool,
) -> std::result::Result<(), String> {
    let mut types = BTreeMap::new();
    for value in graph
        .input
        .iter()
        .chain(&graph.output)
        .chain(&graph.value_info)
    {
        if let Some(kind) = dtype(value)
            && let Some(previous) = types.insert(value.name.clone(), kind)
            && previous != kind
        {
            return Err(format!("conflicting type metadata for {}", value.name));
        }
    }
    for tensor in &graph.initializer {
        if let Some(previous) = types.insert(tensor.name.clone(), tensor.data_type)
            && previous != tensor.data_type
        {
            return Err(format!("conflicting initializer type for {}", tensor.name));
        }
    }
    for node in &graph.node {
        for (index, kind) in infer_outputs(node, &types).into_iter().enumerate() {
            if let Some(kind) = kind
                && let Some(name) = node.output.get(index)
                && !name.is_empty()
                && let Some(previous) = types.insert(name.clone(), kind)
                && previous != kind
            {
                return Err(format!("conflicting inferred type for {name}"));
            }
        }
    }
    let controls = control_cones(graph, &types);
    let probability_reductions = probability_reductions(graph);
    let compiler_retained_adds = compiler_retained_adds(graph, &types, retained_values)?;
    let retained_interior = if guard_long_attention {
        precision_frontier(
            graph,
            graph
                .node
                .iter()
                .filter(|node| standard(node) && node.op_type == "LayerNormalization")
                .filter_map(|node| node.input.first().map(String::as_str))
                .collect(),
        )
    } else {
        BTreeSet::new()
    };
    let extra_projections = if guard_long_attention { 2 } else { 0 };
    let frontier = if preserve_outputs {
        precision_frontier_with_projections(
            graph,
            graph.output.iter().map(|v| v.name.as_str()).collect(),
            extra_projections,
        )
    } else {
        BTreeSet::new()
    };
    // A rounded phase can change a periodic function by order one even when
    // both the input and frequency fit in FP16. Protect the argument arithmetic,
    // not just the trig operation: casting an already rounded phase back to
    // FP32 cannot recover it. Stop at the same generic compute boundaries used
    // for public output heads; this does not identify a model or position code.
    let trigonometry = precision_frontier(
        graph,
        graph
            .node
            .iter()
            .filter(|node| standard(node) && matches!(node.op_type.as_str(), "Sin" | "Cos" | "Tan"))
            .flat_map(|node| node.output.iter().map(String::as_str))
            .collect(),
    );
    let mut names = Names::new(graph);
    let inputs = graph
        .input
        .iter()
        .map(|v| v.name.clone())
        .collect::<BTreeSet<_>>();
    let initializers = graph
        .initializer
        .iter()
        .map(|t| (t.name.clone(), t.clone()))
        .collect::<BTreeMap<_, _>>();
    let mut unsafe_values = BTreeSet::new();
    for tensor in &graph.initializer {
        if tensor.data_type == FLOAT && out_of_range(&float_values(tensor)?) {
            unsafe_values.insert(tensor.name.clone());
        }
    }
    let mut aliases: BTreeMap<String, String> = BTreeMap::new();
    let mut nodes = Vec::new();
    for (node_index, mut node) in std::mem::take(&mut graph.node).into_iter().enumerate() {
        let unsafe_input = node.input.iter().any(|name| unsafe_values.contains(name));
        let unsafe_constant = constant_values(&node)?.is_some_and(|v| out_of_range(&v));
        let unsafe_attr = node.attribute.iter().any(|attr| {
            attr.type_.value() == AttributeType::FLOAT as i32 && outside(attr.f)
                || attr.type_.value() == AttributeType::FLOATS as i32 && out_of_range(&attr.floats)
        });
        // Keep large finite mask/scale constants and their dependent arithmetic
        // in FP32. A mathematically bounded activation can end that island, but
        // is itself evaluated in FP32 before a later FP16 boundary.
        let bounded =
            standard(&node) && matches!(node.op_type.as_str(), "Softmax" | "Sigmoid" | "Tanh");
        let unsafe_output = (unsafe_input || unsafe_constant || unsafe_attr) && !bounded;
        if unsafe_output {
            for output in &node.output {
                if types.get(output) == Some(&FLOAT) {
                    unsafe_values.insert(output.clone());
                }
            }
        }
        let data = data_inputs(&node);
        let outputs = half_outputs(&node);
        let eligible = data.is_some()
            && !controls.contains(&node_index)
            && !probability_reductions.contains(&node_index)
            && !compiler_retained_adds.contains(&node_index)
            && !retained_interior.contains(&node_index)
            && !frontier.contains(&node_index)
            && !trigonometry.contains(&node_index)
            && !unsafe_input
            && !unsafe_constant
            && !unsafe_attr
            && data.as_ref().is_some_and(|indices| {
                indices.iter().all(|&index| {
                    node.input
                        .get(index)
                        .is_none_or(|name| name.is_empty() || types.get(name) == Some(&FLOAT))
                })
            })
            && !outputs.is_empty()
            && outputs.iter().all(|&index| {
                node.output
                    .get(index)
                    .is_some_and(|name| name.is_empty() || types.get(name) == Some(&FLOAT))
            });
        if !eligible {
            let operator = if standard(&node) {
                node.op_type.clone()
            } else {
                format!("{}::{}", node.domain, node.op_type)
            };
            *report.retained_operators.entry(operator).or_default() += 1;
            nodes.push(node);
            continue;
        }
        for index in data.unwrap_or_default() {
            let Some(input) = node.input.get_mut(index) else {
                continue;
            };
            if input.is_empty() {
                continue;
            }
            let half_name = if let Some(alias) = aliases.get(input) {
                alias.clone()
            } else {
                let alias = names.fresh("half");
                // Overridable graph-input initializers are runtime values, not
                // immutable weights. Always cast those rather than duplicate.
                if let Some(original) = initializers.get(input)
                    && !inputs.contains(input)
                {
                    let mut converted = original.clone();
                    convert_tensor(&mut converted)?;
                    converted.name.clone_from(&alias);
                    graph.initializer.push(converted);
                    report.converted_initializers += 1;
                } else {
                    nodes.push(cast(input, &alias, FLOAT16, &mut names));
                    report.inserted_casts += 1;
                }
                aliases.insert(input.clone(), alias.clone());
                alias
            };
            *input = half_name;
        }
        let mut restore = Vec::new();
        for index in outputs {
            let output = &mut node.output[index];
            if output.is_empty() {
                continue;
            }
            let original = output.clone();
            let alias = names.fresh("half");
            aliases.insert(original.clone(), alias.clone());
            *output = alias.clone();
            restore.push(cast(&alias, &original, FLOAT, &mut names));
        }
        report.converted_nodes += 1;
        report.inserted_casts += restore.len();
        nodes.push(node);
        // Original value names remain available to every non-lowered consumer
        // and public output. FP16 consumers use aliases and bypass these casts;
        // ordinary dead-code elimination removes unused restoration casts.
        nodes.extend(restore);
    }
    if !unsafe_values.is_empty() {
        report.reasons.push(
            "out-of-range finite constants and dependent arithmetic retained as FP32 islands"
                .into(),
        );
    }
    if report
        .retained_operators
        .keys()
        .any(|name| name.contains("::"))
    {
        report.reasons.push("custom operators retained as opaque original-precision islands; only declared tensor metadata is used at their boundaries".into());
    }
    if !compiler_retained_adds.is_empty() {
        report.reasons.push("compiler-origin FP32 residual Add outputs retained; preexisting Add/normalization paths use the prior precision policy".into());
    }
    if !controls.is_empty() {
        report.reasons.push("shape/control producer cones retained at original precision; Shape/Size stop value-dependency traversal".into());
    }
    if !frontier.is_empty() {
        report.reasons.push("public output producer frontier retained at original precision through the nearest compute operator".into());
    }
    if !trigonometry.is_empty() {
        report.reasons.push("trigonometric operations and their argument producer frontier retained at original precision to avoid phase quantization".into());
    }
    if !probability_reductions.is_empty() {
        report.reasons.push("probability-weighted MatMul with dynamic values retained at original precision alongside Softmax".into());
    }
    graph.node = nodes;
    Ok(())
}

/// Keep probability-weighted sums in source precision. This follows operator
/// semantics rather than a particular attention export. Static projections
/// remain eligible for normal precision lowering.
fn probability_reductions(graph: &GraphProto) -> BTreeSet<usize> {
    let probabilities = graph
        .node
        .iter()
        .filter(|node| standard(node) && node.op_type == "Softmax")
        .flat_map(|node| node.output.iter().map(String::as_str))
        .collect::<BTreeSet<_>>();
    let inputs = graph
        .input
        .iter()
        .map(|value| value.name.as_str())
        .collect::<BTreeSet<_>>();
    let constants = graph
        .initializer
        .iter()
        .map(|tensor| tensor.name.as_str())
        .chain(
            graph
                .node
                .iter()
                .filter(|node| standard(node) && node.op_type == "Constant")
                .flat_map(|node| node.output.iter().map(String::as_str)),
        )
        .filter(|name| !inputs.contains(name))
        .collect::<BTreeSet<_>>();
    graph
        .node
        .iter()
        .enumerate()
        .filter_map(|(index, node)| {
            (standard(node)
                && node.op_type == "MatMul"
                && node.input.len() == 2
                && probabilities.contains(node.input[0].as_str())
                && !constants.contains(node.input[1].as_str()))
            .then_some(index)
        })
        .collect()
}

/// Validate compiler-origin obligations against exact unique Add producers.
/// No graph search through LayerNormalization or Add ancestors is performed.
fn compiler_retained_adds(
    graph: &GraphProto,
    types: &BTreeMap<String, i32>,
    retained_values: &BTreeSet<String>,
) -> std::result::Result<BTreeSet<usize>, String> {
    let mut result = BTreeSet::new();
    for name in retained_values {
        let mut producers = graph
            .node
            .iter()
            .enumerate()
            .filter(|(_, node)| node.output.iter().any(|output| output == name));
        let Some((index, node)) = producers.next() else {
            return Err(format!("compiler-retained value {name} has no producer"));
        };
        if producers.next().is_some()
            || !standard(node)
            || node.op_type != "Add"
            || !node.overload.is_empty()
            || !node.attribute.is_empty()
            || node.input.len() != 2
            || node.output.len() != 1
            || types.get(name) != Some(&FLOAT)
        {
            return Err(format!(
                "compiler-retained value {name} is not a unique FP32 Add output"
            ));
        }
        result.insert(index);
    }
    Ok(result)
}

/// Preserve output projections and their arithmetic/structural tails uniformly.
/// This uses standard operator semantics, never task/output names. Stop at the
/// first compute/reduction operator or opaque operation; earlier layers can still
/// form FP16 islands. Shape/Size read structure rather than data precision.
fn precision_frontier<'a>(graph: &'a GraphProto, roots: Vec<&'a str>) -> BTreeSet<usize> {
    precision_frontier_with_projections(graph, roots, 0)
}

fn precision_frontier_with_projections<'a>(
    graph: &'a GraphProto,
    roots: Vec<&'a str>,
    extra_projections: usize,
) -> BTreeSet<usize> {
    let producers = graph
        .node
        .iter()
        .enumerate()
        .flat_map(|(i, node)| {
            node.output
                .iter()
                .filter(|name| !name.is_empty())
                .map(move |name| (name.as_str(), i))
        })
        .collect::<BTreeMap<_, _>>();
    let mut result = BTreeMap::new();
    let mut pending = roots
        .into_iter()
        .map(|name| (name, extra_projections))
        .collect::<Vec<_>>();
    while let Some((name, remaining)) = pending.pop() {
        let Some(&index) = producers.get(name) else {
            continue;
        };
        if result.get(&index).is_some_and(|seen| *seen >= remaining) {
            continue;
        }
        result.insert(index, remaining);
        let node = &graph.node[index];
        if !standard(node) {
            continue;
        }
        let pointwise_or_layout = matches!(
            node.op_type.as_str(),
            "Add"
                | "Sub"
                | "Mul"
                | "Div"
                | "Pow"
                | "Sqrt"
                | "Reciprocal"
                | "Exp"
                | "Log"
                | "Softmax"
                | "LogSoftmax"
                | "Sigmoid"
                | "Tanh"
                | "Sin"
                | "Cos"
                | "Tan"
                | "Relu"
                | "Clip"
                | "Identity"
                | "Cast"
                | "CastLike"
                | "Transpose"
                | "Reshape"
                | "Flatten"
                | "Slice"
                | "Gather"
                | "GatherElements"
                | "GatherND"
                | "Concat"
                | "Split"
                | "Squeeze"
                | "Unsqueeze"
                | "Expand"
                | "Tile"
                | "Pad"
                | "Resize"
                | "DepthToSpace"
                | "SpaceToDepth"
                | "ArgMax"
                | "ArgMin"
                | "TopK"
                | "Equal"
                | "Greater"
                | "Less"
                | "GreaterOrEqual"
                | "LessOrEqual"
                | "Where"
        );
        let next = match node.op_type.as_str() {
            _ if pointwise_or_layout => Some(remaining),
            "Conv" | "ConvTranspose" | "MatMul" | "Gemm" => remaining.checked_sub(1),
            _ => None,
        };
        if let Some(next) = next {
            pending.extend(
                node.input
                    .iter()
                    .filter(|name| !name.is_empty())
                    .map(|name| (name.as_str(), next)),
            );
        }
    }
    result.into_keys().collect()
}

fn dtype(value: &ValueInfoProto) -> Option<i32> {
    match value.type_.as_ref()?.value.as_ref()? {
        type_proto::Value::TensorType(tensor) if tensor.elem_type > 0 => Some(tensor.elem_type),
        _ => None,
    }
}

/// Precision changes to shape/axis/index controls can alter structure even when
/// their final tensor dtype stays correct. Retain their producer cones, including
/// opaque operators. Shape/Size depend on tensor structure rather than values,
/// so protecting them need not force the model's data computation back to FP32.
fn control_cones(graph: &GraphProto, types: &BTreeMap<String, i32>) -> BTreeSet<usize> {
    let producers = graph
        .node
        .iter()
        .enumerate()
        .flat_map(|(index, node)| {
            node.output
                .iter()
                .filter(|name| !name.is_empty())
                .map(move |name| (name.as_str(), index))
        })
        .collect::<BTreeMap<_, _>>();
    let mut pending = Vec::new();
    for node in &graph.node {
        let controls = if standard(node) {
            match node.op_type.as_str() {
                "Resize" | "Upsample" | "Slice" | "Squeeze" | "Unsqueeze" | "Split" => {
                    (1..node.input.len()).collect::<Vec<_>>()
                }
                "Reshape" | "Expand" | "Tile" | "TopK" | "OneHot" | "CumSum" => vec![1],
                "Pad" => vec![1, 3],
                "ConstantOfShape" | "NonZero" => vec![0],
                "Compress" => vec![1],
                // Index/condition VALUES select data without setting output
                // shape. If the selected result is itself a shape control,
                // backward traversal still protects the whole producer cone.
                "Gather" | "GatherElements" | "GatherND" | "Where" => Vec::new(),
                "Range" => (0..node.input.len()).collect(),
                _ => data_inputs(node).map_or_else(Vec::new, |data| {
                    (0..node.input.len())
                        .filter(|index| !data.contains(index))
                        .collect()
                }),
            }
        } else {
            Vec::new()
        };
        pending.extend(
            controls
                .into_iter()
                .filter_map(|index| node.input.get(index))
                .filter(|name| !name.is_empty())
                .map(String::as_str),
        );
        // Integer/bool slots on unknown operators may control shape or indexing.
        // Do not assume any custom operator's float inputs are ordinary data;
        // when its output enters a known control cone, traversal below follows
        // every input, regardless of dtype or operator name.
        if !standard(node) || infer_outputs(node, types).iter().all(Option::is_none) {
            pending.extend(
                node.input
                    .iter()
                    .filter(|name| {
                        types
                            .get(*name)
                            .is_some_and(|kind| matches!(*kind, 2..=7 | 9 | 12 | 13))
                    })
                    .map(String::as_str),
            );
        }
    }
    let mut protected = BTreeSet::new();
    while let Some(name) = pending.pop() {
        let Some(&index) = producers.get(name) else {
            continue;
        };
        if !protected.insert(index) {
            continue;
        }
        let node = &graph.node[index];
        if !(standard(node) && matches!(node.op_type.as_str(), "Shape" | "Size")) {
            pending.extend(
                node.input
                    .iter()
                    .filter(|name| !name.is_empty())
                    .map(String::as_str),
            );
        }
    }
    protected
}

fn infer_outputs(node: &NodeProto, types: &BTreeMap<String, i32>) -> Vec<Option<i32>> {
    if !standard(node) {
        return vec![None; node.output.len()];
    }
    let input = |index| {
        node.input
            .get(index)
            .and_then(|name| types.get(name))
            .copied()
    };
    let first = match node.op_type.as_str() {
        "Constant" => constant_dtype(node),
        "ConstantOfShape" => Some(
            node.attribute
                .iter()
                .find_map(|a| a.t.as_ref())
                .map_or(FLOAT, |t| t.data_type),
        ),
        "Cast" => node
            .attribute
            .iter()
            .find(|a| a.name == "to")
            .and_then(|a| i32::try_from(a.i).ok()),
        "CastLike" => input(1),
        "Shape" | "Size" | "NonZero" | "ArgMax" | "ArgMin" => Some(INT64),
        "Equal" | "Greater" | "GreaterOrEqual" | "Less" | "LessOrEqual" | "And" | "Or" | "Xor"
        | "Not" | "IsInf" | "IsNaN" => Some(BOOL),
        "Where" => input(1),
        "Range" | "Dropout" | "LayerNormalization" | "BatchNormalization" | "Pow" | "Softmax"
        | "LogSoftmax" => input(0),
        _ if data_inputs(node).is_some() => input(0),
        _ => None,
    };
    node.output
        .iter()
        .enumerate()
        .map(|(index, _)| match (node.op_type.as_str(), index) {
            ("TopK" | "MaxPool", 1) => Some(INT64),
            ("Dropout", 1) => Some(BOOL),
            ("LayerNormalization", 1 | 2) => Some(
                node.attribute
                    .iter()
                    .find(|a| a.name == "stash_type")
                    .map_or(FLOAT, |a| a.i as i32),
            ),
            (_, 0) => first,
            ("Split", _) => first,
            _ => None,
        })
        .collect()
}

/// Only entries whose floating data inputs share T are listed. Shape, axes,
/// indices, Resize ROI/scales and other schema control inputs stay untouched.
/// Cast's declared target and integer conversions are intentionally unchanged.
fn data_inputs(node: &NodeProto) -> Option<Vec<usize>> {
    if !standard(node) {
        return None;
    }
    match node.op_type.as_str() {
        // Keep original constant values available byte-exact to FP32 and
        // control consumers. FP16 data consumers get separate Cast aliases;
        // constant folding can materialize half copies without replacing the
        // original source value. Initializers already follow this copy policy.
        "Constant" | "ConstantOfShape" => None,
        "Abs" | "Acos" | "Acosh" | "Asin" | "Asinh" | "Atan" | "Atanh" | "AveragePool" | "Ceil"
        | "Cos" | "Cosh" | "Elu" | "Erf" | "Exp" | "Flatten" | "Floor" | "GlobalAveragePool"
        | "GlobalMaxPool" | "HardSigmoid" | "HardSwish" | "Identity" | "LeakyRelu" | "Log"
        | "MaxPool" | "Neg" | "Reciprocal" | "Relu" | "Round" | "Selu" | "Sigmoid" | "Sign"
        | "Sin" | "Sinh" | "Softplus" | "Softsign" | "Sqrt" | "Tan" | "Tanh" | "Transpose"
        | "Gather" | "GatherElements" | "GatherND" | "Reshape" | "Resize" | "Slice" | "Split"
        | "Squeeze" | "Unsqueeze" | "Tile" | "Expand" | "TopK" | "ReduceL1" | "ReduceL2"
        | "ReduceLogSum" | "ReduceLogSumExp" | "ReduceMax" | "ReduceMean" | "ReduceMin"
        | "ReduceProd" | "ReduceSum" | "ReduceSumSquare" => Some(vec![0]),
        "Add" | "Sub" | "Mul" | "Div" | "MatMul" | "PRelu" | "Pow" => Some(vec![0, 1]),
        "Conv" | "ConvTranspose" | "Gemm" => Some((0..node.input.len()).collect()),
        // Keep normalization, including its accumulation/statistics, in FP32.
        // Full native fusion still avoids unsafe primitive mixed-precision
        // patterns. Core ML has no separate ONNX stash_type precision control;
        // FP16 normalization changed a registered CLIP ranking decision.
        "Concat" | "Max" | "Min" | "Sum" | "Mean" | "Clip" => Some((0..node.input.len()).collect()),
        "Where" => Some(vec![1, 2]),
        "Pad" => Some(vec![0, 2]),
        // Mixed-type Pow exponents fail the all-FLOAT eligibility check and
        // retain the original operator; equal FLOAT inputs can both be lowered.
        _ => None,
    }
}

fn half_outputs(node: &NodeProto) -> Vec<usize> {
    match node.op_type.as_str() {
        "TopK" | "MaxPool" | "LayerNormalization" => vec![0],
        _ => (0..node.output.len()).collect(),
    }
}

fn standard(node: &NodeProto) -> bool {
    node.domain.is_empty() || node.domain == "ai.onnx"
}

fn outside(value: f32) -> bool {
    value.is_finite() && value.abs() > 65504.0
}
fn out_of_range(values: &[f32]) -> bool {
    values.iter().copied().any(outside)
}

pub(super) fn float_values(tensor: &TensorProto) -> std::result::Result<Vec<f32>, String> {
    if tensor.data_type != FLOAT {
        return Ok(Vec::new());
    }
    if tensor.segment.is_some() || tensor.data_location.value() == 1 {
        return Err(
            "unembedded external or segmented FP32 tensor retains original precision".into(),
        );
    }
    let count = tensor
        .dims
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
        .ok_or("invalid FP32 tensor dimensions")?;
    let values = if tensor.raw_data.is_empty() {
        tensor.float_data.clone()
    } else {
        if !tensor.float_data.is_empty() || !tensor.raw_data.len().is_multiple_of(4) {
            return Err("unsupported FP32 tensor storage retains original precision".into());
        }
        tensor
            .raw_data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect()
    };
    if values.len() != count
        || !tensor.int32_data.is_empty()
        || !tensor.int64_data.is_empty()
        || !tensor.double_data.is_empty()
        || !tensor.uint64_data.is_empty()
        || !tensor.string_data.is_empty()
    {
        return Err("FP32 tensor storage does not match its declared shape/type".into());
    }
    Ok(values)
}

pub(super) fn convert_tensor(tensor: &mut TensorProto) -> std::result::Result<(), String> {
    let values = float_values(tensor)?;
    if tensor.data_type != FLOAT || out_of_range(&values) {
        return Err("tensor cannot safely become FP16 without clamping".into());
    }
    tensor.raw_data = values
        .into_iter()
        .flat_map(|v| f16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    tensor.float_data.clear();
    tensor.data_type = FLOAT16;
    // Inactive external metadata need not survive on the newly encoded copy.
    tensor.external_data.clear();
    Ok(())
}

fn constant_dtype(node: &NodeProto) -> Option<i32> {
    if !standard(node) {
        return None;
    }
    node.attribute.iter().find_map(|a| match a.name.as_str() {
        "value" => a.t.as_ref().map(|t| t.data_type),
        "value_float" | "value_floats" => Some(FLOAT),
        "value_int" | "value_ints" => Some(INT64),
        "value_string" | "value_strings" => Some(8),
        _ => None,
    })
}

fn constant_tensor(node: &NodeProto) -> std::result::Result<Option<TensorProto>, String> {
    if !standard(node) || node.op_type != "Constant" {
        return Ok(None);
    }
    if node.attribute.len() != 1 {
        return Err("unsupported Constant attributes retain original precision".into());
    }
    let attr = &node.attribute[0];
    Ok(match attr.name.as_str() {
        "value" => attr.t.as_ref().cloned(),
        "value_float" => Some(TensorProto {
            data_type: FLOAT,
            float_data: vec![attr.f],
            ..Default::default()
        }),
        "value_floats" => Some(TensorProto {
            data_type: FLOAT,
            dims: vec![attr.floats.len() as i64],
            float_data: attr.floats.clone(),
            ..Default::default()
        }),
        _ => None,
    })
}

fn constant_values(node: &NodeProto) -> std::result::Result<Option<Vec<f32>>, String> {
    let tensor = if standard(node) && node.op_type == "ConstantOfShape" {
        node.attribute.iter().find_map(|a| a.t.as_ref()).cloned()
    } else {
        constant_tensor(node)?
    };
    tensor
        .filter(|t| t.data_type == FLOAT)
        .map(|t| float_values(&t))
        .transpose()
}

#[cfg(test)]
fn tensor_attribute(tensor: TensorProto) -> AttributeProto {
    AttributeProto {
        name: "value".into(),
        type_: EnumOrUnknown::new(AttributeType::TENSOR),
        t: MessageField::some(tensor),
        ..Default::default()
    }
}

fn cast(input: &str, output: &str, to: i32, names: &mut Names) -> NodeProto {
    NodeProto {
        name: names.fresh("cast"),
        op_type: "Cast".into(),
        input: vec![input.into()],
        output: vec![output.into()],
        attribute: vec![AttributeProto {
            name: "to".into(),
            i: i64::from(to),
            type_: EnumOrUnknown::new(AttributeType::INT),
            ..Default::default()
        }],
        ..Default::default()
    }
}

struct Names {
    used: BTreeSet<String>,
    next: usize,
}
impl Names {
    fn new(graph: &GraphProto) -> Self {
        let mut used = graph
            .input
            .iter()
            .chain(&graph.output)
            .chain(&graph.value_info)
            .map(|v| v.name.clone())
            .collect::<BTreeSet<_>>();
        used.extend(graph.initializer.iter().map(|t| t.name.clone()));
        for node in &graph.node {
            used.insert(node.name.clone());
            used.extend(node.input.iter().chain(&node.output).cloned());
        }
        Self { used, next: 0 }
    }
    fn fresh(&mut self, kind: &str) -> String {
        loop {
            let name = format!("__mesh_ane_precision_{kind}_{}", self.next);
            self.next += 1;
            if self.used.insert(name.clone()) {
                return name;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Exercise the FP16 island primitive independently of the default output
    // policy. The default policy has dedicated projection and runtime tests.
    fn lower(model: &mut ModelProto) -> Result<Report> {
        super::lower_with_policy(model, false)
    }

    #[test]
    fn default_policy_keeps_output_projection_but_lowers_internal_compute() {
        let mut m = model(
            vec![
                node("MatMul", &["x", "inside"], &["hidden"]),
                node("Relu", &["hidden"], &["activated"]),
                node("MatMul", &["activated", "projection"], &["projected"]),
                node("Add", &["projected", "bias"], &["y"]),
            ],
            vec![value("x", FLOAT)],
            vec![value("y", FLOAT)],
        );
        let graph = m.graph.as_mut().unwrap();
        graph.initializer.extend([
            TensorProto {
                name: "inside".into(),
                dims: vec![2, 2],
                data_type: FLOAT,
                float_data: vec![0.25; 4],
                ..Default::default()
            },
            TensorProto {
                name: "projection".into(),
                dims: vec![2, 2],
                data_type: FLOAT,
                float_data: vec![0.1; 4],
                ..Default::default()
            },
            floats("bias", vec![0.01, 0.02]),
        ]);
        let reference = m.clone();
        let report = super::lower(&mut m).unwrap();
        assert_eq!(report.converted_nodes, 2);
        let graph = m.graph.as_ref().unwrap();
        assert_eq!(graph.output, reference.graph.as_ref().unwrap().output);
        assert!(graph.node.iter().any(|n| n.op_type == "MatMul"
            && n.input == ["activated", "projection"]
            && n.output == ["projected"]));
        assert!(
            graph.node.iter().any(|n| n.op_type == "Add"
                && n.output == ["y"]
                && n.input == ["projected", "bias"])
        );
        assert!(
            graph
                .node
                .iter()
                .any(|n| n.op_type == "MatMul" && n.output != ["hidden"])
        );
    }

    #[test]
    fn periodic_argument_arithmetic_keeps_phase_precision() -> Result<()> {
        use ort::value::Tensor;
        use protobuf::Message;

        for operator in ["Sin", "Cos", "Tan"] {
            let phase = node("Mul", &["x", "frequency"], &["phase"]);
            let periodic = node(operator, &["phase"], &["periodic"]);
            let mut original = model(
                vec![
                    phase.clone(),
                    periodic.clone(),
                    node("MatMul", &["periodic", "weights"], &["hidden"]),
                    node("Relu", &["hidden"], &["activated"]),
                    node("MatMul", &["activated", "weights"], &["y"]),
                ],
                vec![shaped("x", FLOAT, &[1, 4])],
                vec![shaped("y", FLOAT, &[1, 4])],
            );
            original.graph.as_mut().unwrap().initializer.extend([
                floats("frequency", vec![51_471.855; 4]),
                TensorProto {
                    name: "weights".into(),
                    dims: vec![4, 4],
                    data_type: FLOAT,
                    float_data: vec![
                        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
                    ],
                    ..Default::default()
                },
            ]);
            let mut prepared = original.clone();
            let report = super::lower(&mut prepared)?;
            assert_eq!(report.converted_nodes, 2);
            let graph = prepared.graph.as_ref().unwrap();
            assert!(graph.node.contains(&phase) && graph.node.contains(&periodic));
            let x = vec![0.123_456_f32, 0.575_449_6, 0.91, 0.751_234];
            let evaluate = |model: &ModelProto| -> Result<Vec<f32>> {
                let mut session = crate::execution::cpu_session_builder()?
                    .with_intra_threads(1)
                    .map_err(ort::Error::<()>::from)?
                    .commit_from_memory(&model.write_to_bytes()?)?;
                let input = Tensor::from_array(([1, 4], x.clone()))?;
                let values = session.run(ort::inputs![input])?;
                Ok(values[0].try_extract_tensor::<f32>()?.1.to_vec())
            };
            let reference = evaluate(&original)?;
            let candidate = evaluate(&prepared)?;
            for (a, b) in reference.iter().zip(&candidate) {
                assert!(
                    (a - b).abs() <= 0.001 * (1. + a.abs()),
                    "{operator}: {a} vs {b}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn normalization_statistics_keep_original_precision_and_public_tensor_types() -> Result<()> {
        use ort::value::Tensor;
        use protobuf::Message;

        let mut original = model(
            vec![
                node("Relu", &["x"], &["activated"]),
                node(
                    "LayerNormalization",
                    &["activated", "scale", "bias"],
                    &["y", "mean", "inv_std"],
                ),
            ],
            vec![shaped("x", FLOAT, &[2, 4])],
            vec![
                shaped("y", FLOAT, &[2, 4]),
                shaped("mean", FLOAT, &[2, 1]),
                shaped("inv_std", FLOAT, &[2, 1]),
            ],
        );
        original
            .graph
            .as_mut()
            .unwrap()
            .initializer
            .extend([floats("scale", vec![1.; 4]), floats("bias", vec![0.; 4])]);
        let mut prepared = original.clone();
        assert_eq!(lower(&mut prepared)?.converted_nodes, 1);
        let graph = prepared.graph.as_ref().unwrap();
        assert_eq!(graph.input, original.graph.as_ref().unwrap().input);
        assert_eq!(graph.output, original.graph.as_ref().unwrap().output);
        let norm = graph
            .node
            .iter()
            .find(|n| n.op_type == "LayerNormalization")
            .unwrap();
        assert_eq!(&norm.output[1..], &["mean", "inv_std"]);
        let x = vec![-2_f32, -1., 1., 2., 1., 1., 1., 1.];
        let evaluate = |model: &ModelProto| -> Result<Vec<Vec<f32>>> {
            let mut session = crate::execution::cpu_session_builder()?
                .with_intra_threads(1)
                .map_err(ort::Error::<()>::from)?
                .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level1)
                .map_err(ort::Error::<()>::from)?
                .commit_from_memory(&model.write_to_bytes()?)?;
            let input = Tensor::from_array(([2, 4], x.clone()))?;
            let values = session.run(ort::inputs![input])?;
            ["y", "mean", "inv_std"]
                .iter()
                .map(|name| Ok(values[*name].try_extract_tensor::<f32>()?.1.to_vec()))
                .collect()
        };
        let reference = evaluate(&original)?;
        let actual = evaluate(&prepared)?;
        for (a, b) in reference.iter().flatten().zip(actual.iter().flatten()) {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() < 0.002,
                "{a} vs {b}"
            );
        }
        Ok(())
    }
    use onnx_protobuf::{
        OperatorSetIdProto, TensorShapeProto, TypeProto,
        tensor_shape_proto::{Dimension, dimension},
    };

    fn value(name: &str, kind: i32) -> ValueInfoProto {
        shaped(name, kind, &[2])
    }
    fn shaped(name: &str, kind: i32, dimensions: &[i64]) -> ValueInfoProto {
        ValueInfoProto {
            name: name.into(),
            type_: MessageField::some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: kind,
                    shape: MessageField::some(TensorShapeProto {
                        dim: dimensions
                            .iter()
                            .map(|&size| Dimension {
                                value: Some(dimension::Value::DimValue(size)),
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
    fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> NodeProto {
        NodeProto {
            op_type: op.into(),
            input: inputs.iter().map(|s| (*s).into()).collect(),
            output: outputs.iter().map(|s| (*s).into()).collect(),
            ..Default::default()
        }
    }
    fn model(
        nodes: Vec<NodeProto>,
        inputs: Vec<ValueInfoProto>,
        outputs: Vec<ValueInfoProto>,
    ) -> ModelProto {
        ModelProto {
            ir_version: 8,
            opset_import: vec![OperatorSetIdProto {
                version: 17,
                ..Default::default()
            }],
            graph: MessageField::some(GraphProto {
                input: inputs,
                output: outputs,
                node: nodes,
                ..Default::default()
            }),
            ..Default::default()
        }
    }
    fn floats(name: &str, values: Vec<f32>) -> TensorProto {
        TensorProto {
            name: name.into(),
            dims: vec![values.len() as i64],
            data_type: FLOAT,
            float_data: values,
            ..Default::default()
        }
    }

    #[test]
    fn preserves_public_float_and_integer_io_and_all_outputs() {
        let mut m = model(
            vec![
                node("Gather", &["weights", "ids"], &["features"]),
                node("Add", &["features", "x"], &["y"]),
                node("Shape", &["y"], &["shape"]),
            ],
            vec![value("ids", INT64), value("x", FLOAT)],
            vec![value("y", FLOAT), value("shape", INT64)],
        );
        m.graph
            .as_mut()
            .unwrap()
            .initializer
            .push(floats("weights", vec![1.0, 2.0]));
        let original = m.clone();
        let report = lower(&mut m).unwrap();
        assert_eq!(report.converted_nodes, 2);
        let g = m.graph.as_ref().unwrap();
        assert_eq!(g.input, original.graph.as_ref().unwrap().input);
        assert_eq!(g.output, original.graph.as_ref().unwrap().output);
        assert_eq!(
            g.node.iter().find(|n| n.op_type == "Gather").unwrap().input[1],
            "ids"
        );
        assert_eq!(
            g.node.iter().find(|n| n.op_type == "Shape").unwrap().output,
            ["shape"]
        );
        assert!(
            g.initializer
                .iter()
                .any(|t| t.name == "weights" && t.data_type == FLOAT)
        );
        assert!(g.initializer.iter().any(|t| t.data_type == FLOAT16));
    }

    #[test]
    fn cast_targets_and_constant_of_shape_integer_control_are_preserved() {
        let mut explicit_cast = node("Cast", &["ids"], &["as_float"]);
        explicit_cast.attribute.push(AttributeProto {
            name: "to".into(),
            i: i64::from(FLOAT),
            type_: EnumOrUnknown::new(AttributeType::INT),
            ..Default::default()
        });
        let mut fill = node("ConstantOfShape", &["dims"], &["zeros"]);
        fill.attribute.push(tensor_attribute(floats("", vec![0.0])));
        let mut m = model(
            vec![
                explicit_cast,
                fill,
                node("Add", &["as_float", "zeros"], &["y"]),
            ],
            vec![value("ids", INT64), value("dims", INT64)],
            vec![value("y", FLOAT)],
        );
        assert_eq!(lower(&mut m).unwrap().converted_nodes, 1);
        let g = m.graph.as_ref().unwrap();
        let cast = g
            .node
            .iter()
            .find(|n| n.input == ["ids"] && n.op_type == "Cast")
            .unwrap();
        assert_eq!(cast.attribute[0].i, i64::from(FLOAT));
        let fill = g
            .node
            .iter()
            .find(|n| n.op_type == "ConstantOfShape")
            .unwrap();
        assert_eq!(fill.input, ["dims"]);
        assert_eq!(fill.attribute[0].t.as_ref().unwrap().data_type, FLOAT);
        assert!(g.node.iter().any(|n| n.op_type == "Cast"
            && n.input == ["zeros"]
            && n.attribute[0].i == i64::from(FLOAT16)));
        let mut integer = model(
            vec![node("ConstantOfShape", &["dims"], &["integers"])],
            vec![value("dims", INT64)],
            vec![value("integers", INT64)],
        );
        integer.graph.as_mut().unwrap().node[0]
            .attribute
            .push(tensor_attribute(TensorProto {
                data_type: INT64,
                dims: vec![1],
                int64_data: vec![7],
                ..Default::default()
            }));
        let original = integer.clone();
        assert_eq!(lower(&mut integer).unwrap().converted_nodes, 0);
        assert_eq!(integer, original);
    }

    #[test]
    fn identity_alias_and_generated_names_do_not_collide() {
        let mut identity = model(vec![], vec![value("x", FLOAT)], vec![value("x", FLOAT)]);
        let original = identity.clone();
        assert_eq!(lower(&mut identity).unwrap().converted_nodes, 0);
        assert_eq!(identity, original);
        let mut m = model(
            vec![node("Identity", &["__mesh_ane_precision_half_0"], &["y"])],
            vec![value("__mesh_ane_precision_half_0", FLOAT)],
            vec![value("y", FLOAT)],
        );
        assert_eq!(lower(&mut m).unwrap().converted_nodes, 1);
        let g = m.graph.as_ref().unwrap();
        let all = g.node.iter().flat_map(|n| &n.output).collect::<Vec<_>>();
        assert_eq!(
            all.len(),
            all.iter().copied().collect::<BTreeSet<_>>().len()
        );
        assert!(
            !all.iter()
                .any(|name| name.as_str() == "__mesh_ane_precision_half_0")
        );
    }

    #[test]
    fn resize_scales_and_roi_keep_fp32_schema_types() {
        let mut m = model(
            vec![node("Resize", &["x", "roi", "scales", ""], &["y"])],
            vec![
                value("x", FLOAT),
                value("roi", FLOAT),
                value("scales", FLOAT),
            ],
            vec![value("y", FLOAT)],
        );
        assert_eq!(lower(&mut m).unwrap().converted_nodes, 1);
        let resize = m
            .graph
            .as_ref()
            .unwrap()
            .node
            .iter()
            .find(|n| n.op_type == "Resize")
            .unwrap();
        assert_ne!(resize.input[0], "x");
        assert_eq!(&resize.input[1..], ["roi", "scales", ""]);
    }

    #[test]
    fn nested_custom_and_sparse_graphs_are_transactionally_unchanged() {
        let base = model(
            vec![node("Relu", &["x"], &["y"])],
            vec![value("x", FLOAT)],
            vec![value("y", FLOAT)],
        );
        let mut nested = base.clone();
        nested.graph.as_mut().unwrap().node[0]
            .attribute
            .push(AttributeProto {
                name: "body".into(),
                g: MessageField::some(GraphProto::default()),
                ..Default::default()
            });
        let original = nested.clone();
        let report = lower(&mut nested).unwrap();
        assert_eq!(report.converted_nodes, 0);
        assert!(report.reasons[0].contains("nested"));
        assert_eq!(nested, original);
        let mut custom = base.clone();
        custom.graph.as_mut().unwrap().node[0].domain = "example.custom".into();
        let original = custom.clone();
        assert_eq!(lower(&mut custom).unwrap().converted_nodes, 0);
        assert_eq!(custom, original);
        let mut sparse = base;
        sparse
            .graph
            .as_mut()
            .unwrap()
            .sparse_initializer
            .push(Default::default());
        let original = sparse.clone();
        assert_eq!(lower(&mut sparse).unwrap().converted_nodes, 0);
        assert_eq!(sparse, original);
    }

    #[test]
    fn large_finite_masks_remain_fp32_until_bounded_output() {
        let mut m = model(
            vec![
                node("Add", &["x", "mask"], &["masked"]),
                node("Softmax", &["masked"], &["probabilities"]),
                node("MatMul", &["probabilities", "weights"], &["y"]),
            ],
            vec![value("x", FLOAT)],
            vec![value("y", FLOAT)],
        );
        m.graph.as_mut().unwrap().initializer.extend([
            floats("mask", vec![0.0, f32::MIN]),
            floats("weights", vec![1.0, 2.0]),
        ]);
        let report = lower(&mut m).unwrap();
        assert_eq!(report.converted_nodes, 1);
        let g = m.graph.as_ref().unwrap();
        assert_eq!(
            g.node.iter().find(|n| n.op_type == "Add").unwrap().input,
            ["x", "mask"]
        );
        assert_eq!(
            g.node
                .iter()
                .find(|n| n.op_type == "Softmax")
                .unwrap()
                .input,
            ["masked"]
        );
        assert!(
            g.initializer
                .iter()
                .find(|t| t.name == "mask")
                .unwrap()
                .float_data
                .contains(&f32::MIN)
        );
        assert!(report.reasons.iter().any(|r| r.contains("out-of-range")));
    }

    #[test]
    fn fp32_probabilities_keep_dynamic_reductions_and_allow_static_projections() {
        for overridable in [false, true] {
            let mut m = model(
                vec![
                    node("Softmax", &["x"], &["probabilities"]),
                    node("MatMul", &["probabilities", "values"], &["weighted"]),
                    node("MatMul", &["probabilities", "projection"], &["projected"]),
                ],
                vec![value("x", FLOAT), value("values", FLOAT)],
                vec![value("weighted", FLOAT), value("projected", FLOAT)],
            );
            m.graph
                .as_mut()
                .unwrap()
                .initializer
                .push(floats("projection", vec![1.0, 2.0]));
            if overridable {
                m.graph
                    .as_mut()
                    .unwrap()
                    .initializer
                    .push(floats("values", vec![3.0, 4.0]));
            }
            let report = lower(&mut m).unwrap();
            assert_eq!(report.converted_nodes, 1);
            let graph = m.graph.as_ref().unwrap();
            let weighted = graph
                .node
                .iter()
                .find(|node| node.output == ["weighted"])
                .unwrap();
            assert_eq!(weighted.op_type, "MatMul");
            assert_eq!(weighted.input, ["probabilities", "values"]);
            let projection = graph
                .node
                .iter()
                .find(|node| node.op_type == "MatMul" && node.output != ["weighted"])
                .unwrap();
            assert_ne!(projection.input[0], "probabilities");
            assert!(
                graph
                    .node
                    .iter()
                    .any(|node| node.op_type == "Cast" && node.input == ["probabilities"])
            );
        }
    }

    #[test]
    fn half_constants_preserve_nonfinite_sentinels_and_reject_overflow() {
        let mut t = floats(
            "mask",
            vec![f32::NEG_INFINITY, f32::INFINITY, f32::NAN, -0.0],
        );
        convert_tensor(&mut t).unwrap();
        let values = t
            .raw_data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16::from_bits(u16::from_le_bytes(*b)).to_f32())
            .collect::<Vec<_>>();
        assert_eq!(values[0], f32::NEG_INFINITY);
        assert_eq!(values[1], f32::INFINITY);
        assert!(values[2].is_nan());
        assert!(values[3].is_sign_negative());
        let mut large = floats("large", vec![65505.0]);
        let original = large.clone();
        assert!(convert_tensor(&mut large).is_err());
        assert_eq!(large, original);
    }

    #[test]
    fn pow_and_log_softmax_propagate_types_without_value_info() {
        let mut m = model(
            vec![
                node("Pow", &["x", "exponent"], &["squared"]),
                node("LogSoftmax", &["squared"], &["log_probabilities"]),
                node("Relu", &["log_probabilities"], &["y"]),
            ],
            vec![value("x", FLOAT)],
            vec![value("y", FLOAT)],
        );
        m.graph
            .as_mut()
            .unwrap()
            .initializer
            .push(floats("exponent", vec![2.0]));
        assert!(m.graph.as_ref().unwrap().value_info.is_empty());
        let report = lower(&mut m).unwrap();
        assert_eq!(report.converted_nodes, 2);
        assert_eq!(report.retained_operators.get("LogSoftmax"), Some(&1));
        let g = m.graph.as_ref().unwrap();
        assert_eq!(
            g.node
                .iter()
                .find(|n| n.op_type == "LogSoftmax")
                .unwrap()
                .input,
            ["squared"]
        );
        // A separately typed integer exponent is legal in newer Pow versions;
        // preserve it rather than forcing both operands into the same type.
        let mut mixed = model(
            vec![
                node("Pow", &["x", "exponent"], &["p"]),
                node("Relu", &["p"], &["y"]),
            ],
            vec![value("x", FLOAT), value("exponent", INT64)],
            vec![value("y", FLOAT)],
        );
        let report = lower(&mut mixed).unwrap();
        assert_eq!(report.converted_nodes, 1);
        assert_eq!(report.retained_operators.get("Pow"), Some(&1));
    }

    #[test]
    fn custom_operator_is_opaque_between_typed_standard_islands() {
        let mut opaque = node("Relu", &["before"], &["after"]);
        opaque.domain = "example.custom".into();
        let mut m = model(
            vec![
                node("Relu", &["x"], &["before"]),
                opaque.clone(),
                node("Relu", &["after"], &["y"]),
            ],
            vec![value("x", FLOAT)],
            vec![value("y", FLOAT)],
        );
        m.graph
            .as_mut()
            .unwrap()
            .value_info
            .push(value("after", FLOAT));
        let report = lower(&mut m).unwrap();
        assert_eq!(report.converted_nodes, 2);
        assert_eq!(
            report.retained_operators.get("example.custom::Relu"),
            Some(&1)
        );
        let g = m.graph.as_ref().unwrap();
        assert_eq!(
            g.node.iter().find(|n| n.domain == "example.custom"),
            Some(&opaque)
        );
        assert!(
            report
                .reasons
                .iter()
                .any(|reason| reason.contains("opaque"))
        );
        // No custom-domain operator may borrow semantics from an identically
        // named standard operator when inferring unknown output types.
        m = model(
            vec![
                {
                    let mut n = node("Softmax", &["x"], &["unknown"]);
                    n.domain = "example.custom".into();
                    n
                },
                node("Relu", &["unknown"], &["intermediate"]),
            ],
            vec![value("x", FLOAT)],
            vec![value("x", FLOAT)],
        );
        let original = m.clone();
        assert_eq!(lower(&mut m).unwrap().converted_nodes, 0);
        assert_eq!(m, original);
    }

    #[test]
    fn constant_resize_scales_remain_byte_exact() {
        let mut scales = node("Constant", &[], &["scales"]);
        scales
            .attribute
            .push(tensor_attribute(floats("", vec![1.0, 1.0, 0.1, 0.1])));
        let mut m = model(
            vec![scales.clone(), node("Resize", &["x", "", "scales"], &["y"])],
            vec![shaped("x", FLOAT, &[1, 1, 1000, 1000])],
            vec![shaped("y", FLOAT, &[1, 1, 100, 100])],
        );
        assert_eq!(lower(&mut m).unwrap().converted_nodes, 1);
        let g = m.graph.as_ref().unwrap();
        assert!(g.node.contains(&scales));
        let resize = g.node.iter().find(|n| n.op_type == "Resize").unwrap();
        assert_eq!(resize.input[2], "scales");
        assert!(
            !g.node
                .iter()
                .any(|n| n.op_type == "Cast" && n.input == ["scales"])
        );
    }

    #[test]
    fn range_step_and_float_to_integer_shape_cones_keep_original_values() {
        let constant = |name: &str, values: Vec<f32>| {
            let mut n = node("Constant", &[], &[name]);
            n.attribute.push(tensor_attribute(floats("", values)));
            n
        };
        let base = constant("base", vec![0.1]);
        let delta = constant("delta", vec![0.0]);
        let step = node("Add", &["base", "delta"], &["step"]);
        let mut m = model(
            vec![
                base.clone(),
                delta.clone(),
                constant("start", vec![0.0]),
                constant("limit", vec![1.0]),
                step.clone(),
                node("Range", &["start", "limit", "step"], &["positions"]),
                node("Relu", &["x"], &["y"]),
            ],
            vec![value("x", FLOAT)],
            vec![value("y", FLOAT), shaped("positions", FLOAT, &[10])],
        );
        assert_eq!(lower(&mut m).unwrap().converted_nodes, 1);
        let g = m.graph.as_ref().unwrap();
        assert!(g.node.contains(&base) && g.node.contains(&delta) && g.node.contains(&step));
        assert_eq!(
            g.node.iter().find(|n| n.op_type == "Range").unwrap().input,
            ["start", "limit", "step"]
        );

        let base = constant("base", vec![1.0, 1.0, 223.99, 223.99]);
        let delta = constant("delta", vec![0.0, 0.0, 0.005, 0.005]);
        let shape_sum = node("Add", &["base", "delta"], &["float_shape"]);
        let mut to_integer = node("Cast", &["float_shape"], &["sizes"]);
        to_integer.attribute.push(AttributeProto {
            name: "to".into(),
            i: i64::from(INT64),
            type_: EnumOrUnknown::new(AttributeType::INT),
            ..Default::default()
        });
        let mut m = model(
            vec![
                base.clone(),
                delta.clone(),
                shape_sum.clone(),
                to_integer.clone(),
                node("Resize", &["x", "", "", "sizes"], &["y"]),
            ],
            vec![shaped("x", FLOAT, &[1, 1, 224, 224])],
            vec![shaped("y", FLOAT, &[1, 1, 223, 223])],
        );
        assert_eq!(lower(&mut m).unwrap().converted_nodes, 1);
        let g = m.graph.as_ref().unwrap();
        assert!(
            g.node.contains(&base)
                && g.node.contains(&delta)
                && g.node.contains(&shape_sum)
                && g.node.contains(&to_integer)
        );
        assert_eq!(
            g.node.iter().find(|n| n.op_type == "Resize").unwrap().input[3],
            "sizes"
        );
    }

    #[test]
    fn unknown_operator_in_shape_control_cone_protects_all_ancestors() {
        let source = node("Add", &["a", "b"], &["control_source"]);
        let mut opaque = node("UnknownScaleBuilder", &["control_source"], &["scales"]);
        opaque.domain = "example.custom".into();
        let mut m = model(
            vec![
                source.clone(),
                opaque.clone(),
                node("Resize", &["x", "", "scales"], &["y"]),
            ],
            vec![
                value("a", FLOAT),
                value("b", FLOAT),
                shaped("x", FLOAT, &[1, 1, 8, 8]),
            ],
            vec![shaped("y", FLOAT, &[1, 1, 4, 4])],
        );
        m.graph
            .as_mut()
            .unwrap()
            .value_info
            .push(shaped("scales", FLOAT, &[4]));
        assert_eq!(lower(&mut m).unwrap().converted_nodes, 1);
        let g = m.graph.as_ref().unwrap();
        assert!(g.node.contains(&source) && g.node.contains(&opaque));
    }

    #[test]
    fn selection_indices_only_protect_data_when_result_controls_structure() {
        let mut m = model(
            vec![
                node("Relu", &["x"], &["features"]),
                node("ArgMax", &["features"], &["indices"]),
                node("Gather", &["weights", "indices"], &["y"]),
            ],
            vec![value("x", FLOAT)],
            vec![value("y", FLOAT)],
        );
        m.graph
            .as_mut()
            .unwrap()
            .initializer
            .push(floats("weights", vec![1.0, 2.0]));
        assert_eq!(lower(&mut m).unwrap().converted_nodes, 2);

        let arithmetic = node("Add", &["a", "b"], &["candidate_shapes"]);
        let gather = node("Gather", &["candidate_shapes", "index"], &["float_shape"]);
        let mut cast_shape = node("Cast", &["float_shape"], &["shape"]);
        cast_shape.attribute.push(AttributeProto {
            name: "to".into(),
            i: i64::from(INT64),
            type_: EnumOrUnknown::new(AttributeType::INT),
            ..Default::default()
        });
        let mut m = model(
            vec![
                arithmetic.clone(),
                gather.clone(),
                cast_shape.clone(),
                node("Reshape", &["x", "shape"], &["y"]),
            ],
            vec![
                value("x", FLOAT),
                value("a", FLOAT),
                value("b", FLOAT),
                value("index", INT64),
            ],
            vec![value("y", FLOAT)],
        );
        assert_eq!(lower(&mut m).unwrap().converted_nodes, 1);
        let g = m.graph.as_ref().unwrap();
        assert!(
            g.node.contains(&arithmetic)
                && g.node.contains(&gather)
                && g.node.contains(&cast_shape)
        );
    }
}
