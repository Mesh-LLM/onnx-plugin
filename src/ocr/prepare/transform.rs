use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result, ensure};
use onnx_protobuf::{
    AttributeProto, GraphProto, NodeProto, ValueInfoProto, attribute_proto::AttributeType,
    type_proto,
};
use protobuf::EnumOrUnknown;

use super::tensor::{self, FLOAT, FLOAT16};

const PREFIX: &str = "__mesh_ane_";

/// The adapter consumes only these outputs. Drop auxiliary TopK/blank logits
/// before partitioning so they cannot be fused into a needed Core ML partition.
pub(super) fn prune_recognizer(graph: &mut GraphProto) -> Result<()> {
    let required = ["ids", "conf", "lengths"];
    ensure!(
        required
            .iter()
            .all(|name| graph.output.iter().any(|output| output.name == *name)),
        "Indra recognizer output contract changed"
    );
    graph
        .output
        .retain(|output| required.contains(&output.name.as_str()));
    let mut live = graph
        .output
        .iter()
        .map(|output| output.name.clone())
        .collect::<BTreeSet<_>>();
    let mut nodes = Vec::new();
    for node in std::mem::take(&mut graph.node).into_iter().rev() {
        if node.output.iter().any(|output| live.contains(output)) {
            live.extend(node.input.iter().cloned());
            nodes.push(node);
        }
    }
    nodes.reverse();
    graph.node = nodes;
    graph
        .initializer
        .retain(|tensor| live.contains(&tensor.name));
    graph.value_info.retain(|value| live.contains(&value.name));
    Ok(())
}

pub(super) fn float16(graph: &mut GraphProto) -> Result<()> {
    ensure!(
        graph.sparse_initializer.is_empty(),
        "sparse tensors are not supported for Indra ANE preparation"
    );
    ensure!(
        graph
            .node
            .iter()
            .all(|node| node.domain.is_empty() || node.domain == "ai.onnx"),
        "custom operators are not supported for Indra ANE preparation"
    );
    ensure!(
        graph
            .node
            .iter()
            .flat_map(|node| node.input.iter().chain(&node.output))
            .all(|name| !name.starts_with(PREFIX)),
        "reserved ANE tensor namespace is already in use"
    );
    decompose_hardswish(graph)?;
    for tensor in &mut graph.initializer {
        tensor::convert(tensor)?;
    }
    let mut renames = BTreeMap::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for (index, input) in graph.input.iter().enumerate() {
        if element_type(input) == Some(FLOAT) {
            let name = format!("{PREFIX}input_{index}");
            renames.insert(input.name.clone(), name.clone());
            inputs.push(cast(&input.name, &name, FLOAT16));
            let mut value = input.clone();
            value.name = name;
            set_half(&mut value);
            graph.value_info.push(value);
        }
    }
    for (index, output) in graph.output.iter().enumerate() {
        if element_type(output) == Some(FLOAT) {
            let name = format!("{PREFIX}output_{index}");
            ensure!(
                !renames.contains_key(&output.name),
                "identity graph output is not supported for Indra ANE preparation"
            );
            renames.insert(output.name.clone(), name.clone());
            outputs.push(cast(&name, &output.name, FLOAT));
            let mut value = output.clone();
            value.name = name;
            set_half(&mut value);
            graph.value_info.push(value);
        }
    }
    for value in &mut graph.value_info {
        if let Some(name) = renames.get(&value.name) {
            value.name.clone_from(name);
        }
        set_half(value);
    }
    for node in &mut graph.node {
        for name in node.input.iter_mut().chain(&mut node.output) {
            if let Some(replacement) = renames.get(name) {
                name.clone_from(replacement);
            }
        }
        for attribute in &mut node.attribute {
            ensure!(
                attribute.g.is_none()
                    && attribute.graphs.is_empty()
                    && attribute.sparse_tensor.is_none()
                    && attribute.sparse_tensors.is_empty(),
                "nested or sparse ONNX graphs are not supported for Indra ANE preparation"
            );
            if let Some(value) = attribute.t.as_mut() {
                tensor::convert(value)?;
            }
            for value in &mut attribute.tensors {
                tensor::convert(value)?;
            }
            if node.op_type == "Cast" && attribute.name == "to" && attribute.i == i64::from(FLOAT) {
                attribute.i = i64::from(FLOAT16);
            }
            ensure!(
                node.op_type != "Constant"
                    || !matches!(attribute.name.as_str(), "value_float" | "value_floats"),
                "untyped float Constants are not supported for Indra ANE preparation"
            );
        }
    }
    inputs.append(&mut graph.node);
    inputs.extend(outputs);
    graph.node = inputs;
    Ok(())
}

fn element_type(value: &ValueInfoProto) -> Option<i32> {
    match value.type_.as_ref()?.value.as_ref()? {
        type_proto::Value::TensorType(tensor) => Some(tensor.elem_type),
        _ => None,
    }
}

fn set_half(value: &mut ValueInfoProto) {
    if let Some(type_proto::Value::TensorType(tensor)) =
        value.type_.as_mut().and_then(|ty| ty.value.as_mut())
        && tensor.elem_type == FLOAT
    {
        tensor.elem_type = FLOAT16;
    }
}

fn cast(input: &str, output: &str, to: i32) -> NodeProto {
    NodeProto {
        op_type: "Cast".into(),
        name: format!("{PREFIX}cast_{output}"),
        input: vec![input.into()],
        output: vec![output.into()],
        attribute: vec![AttributeProto {
            name: "to".into(),
            i: i64::from(to),
            type_: EnumOrUnknown::new(AttributeType::INT),
            ..AttributeProto::default()
        }],
        ..NodeProto::default()
    }
}

fn operation(op: &str, input: Vec<String>, output: String) -> NodeProto {
    NodeProto {
        op_type: op.into(),
        name: output.clone(),
        input,
        output: vec![output],
        ..NodeProto::default()
    }
}

fn decompose_hardswish(graph: &mut GraphProto) -> Result<()> {
    let mut nodes = Vec::new();
    for (index, node) in std::mem::take(&mut graph.node).into_iter().enumerate() {
        if node.op_type != "HardSwish" {
            nodes.push(node);
            continue;
        }
        ensure!(
            node.input.len() == 1 && node.output.len() == 1 && node.attribute.is_empty(),
            "unexpected HardSwish definition"
        );
        let x = node.input.first().context("HardSwish input missing")?;
        let stem = format!("{PREFIX}hswish_{index}");
        let (three, zero, six) = (
            format!("{stem}_three"),
            format!("{stem}_zero"),
            format!("{stem}_six"),
        );
        graph.initializer.extend([
            tensor::scalar(three.clone(), 3.0),
            tensor::scalar(zero.clone(), 0.0),
            tensor::scalar(six.clone(), 6.0),
        ]);
        let (add, clip, mul) = (
            format!("{stem}_add"),
            format!("{stem}_clip"),
            format!("{stem}_mul"),
        );
        nodes.extend([
            operation("Add", vec![x.clone(), three], add.clone()),
            operation("Clip", vec![add, zero, six.clone()], clip.clone()),
            operation("Mul", vec![x.clone(), clip], mul.clone()),
            operation("Div", vec![mul, six], node.output[0].clone()),
        ]);
    }
    graph.node = nodes;
    Ok(())
}
