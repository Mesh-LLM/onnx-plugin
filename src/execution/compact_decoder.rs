//! Add the compact encoder's log multiplicities to decoder cross attention.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result};
use onnx_protobuf::{
    GraphProto, ModelProto, NodeProto, TensorShapeProto, TypeProto, ValueInfoProto,
    attribute_proto::AttributeType,
    tensor_shape_proto::{Dimension, dimension},
    type_proto,
};
use protobuf::{Message, MessageField};

#[cfg(test)]
mod tests;

pub const LOG_MULTIPLICITY: &str = "__runtime_encoded_position_log_multiplicity";

pub mod cached_step;
pub mod prompt;

/// The caller binds every cached key/value pair to representations of the
/// same compact encoder rows as the multiplicity input.
pub fn prepare(
    source: &[u8],
    hidden: &str,
    cache_pairs: &[(&str, &str)],
) -> Result<Option<Vec<u8>>> {
    let mut model = ModelProto::parse_from_bytes(source).context("parse decoder ONNX")?;
    if !model.functions.is_empty()
        || !model.training_info.is_empty()
        || cache_pairs.is_empty()
        || !model
            .opset_import
            .iter()
            .any(|op| (op.domain.is_empty() || op.domain == "ai.onnx") && op.version >= 13)
    {
        return Ok(None);
    }
    let Some(root) = model.graph.as_mut() else {
        return Ok(None);
    };
    let Some(()) = prepare_graph(root, hidden, cache_pairs) else {
        return Ok(None);
    };
    Ok(Some(model.write_to_bytes()?))
}

fn prepare_graph(root: &mut GraphProto, hidden: &str, cache_pairs: &[(&str, &str)]) -> Option<()> {
    if !root.sparse_initializer.is_empty() || !root.quantization_annotation.is_empty() {
        return None;
    }
    let signature: BTreeMap<_, _> = root
        .input
        .iter()
        .map(|port| (port.name.as_str(), port))
        .collect();
    if signature.contains_key(LOG_MULTIPLICITY)
        || tensor_shape(signature.get(hidden)?).map(|shape| shape.len()) != Some(3)
    {
        return None;
    }
    let mut declared = BTreeSet::new();
    for &(key, value) in cache_pairs {
        let shape = tensor_shape(signature.get(key)?)?;
        if shape.len() != 4
            || tensor_shape(signature.get(value)?)? != shape
            || !declared.insert(key)
            || !declared.insert(value)
        {
            return None;
        }
    }
    let [selector] = root.node.as_mut_slice() else {
        return None;
    };
    if selector.op_type != "If" || !standard(selector) || selector.attribute.len() != 2 {
        return None;
    }
    let [condition] = selector.input.as_slice() else {
        return None;
    };
    if signature
        .get(condition.as_str())?
        .type_
        .as_ref()?
        .tensor_type()
        .elem_type
        != 9
    {
        return None;
    }
    let outer_weights: BTreeSet<_> = root
        .initializer
        .iter()
        .map(|weight| weight.name.as_str())
        .collect();
    let outer_names: BTreeSet<_> = signature
        .keys()
        .copied()
        .chain(outer_weights.iter().copied())
        .chain(selector.output.iter().map(String::as_str))
        .collect();
    if outer_names.contains(LOG_MULTIPLICITY) {
        return None;
    }
    let mut seen = BTreeSet::new();
    for branch in &mut selector.attribute {
        let cached = match branch.name.as_str() {
            "then_branch" => true,
            "else_branch" => false,
            _ => return None,
        };
        if !seen.insert(cached) || branch.type_.enum_value() != Ok(AttributeType::GRAPH) {
            return None;
        }
        let graph = branch.g.as_mut()?;
        if graph.output.len() != selector.output.len() {
            return None;
        }
        let sites = branches(
            graph,
            hidden,
            cache_pairs,
            cached,
            &outer_weights,
            &outer_names,
        )?;
        let original = std::mem::take(&mut graph.node);
        for (at, mut node) in original.into_iter().enumerate() {
            if sites.contains(&at) {
                let name = format!("{LOG_MULTIPLICITY}_{at}");
                let previous = std::mem::replace(&mut node.input[0], name.clone());
                graph.node.push(NodeProto {
                    op_type: "Add".into(),
                    input: vec![previous, LOG_MULTIPLICITY.into()],
                    output: vec![name],
                    ..Default::default()
                });
            }
            graph.node.push(node);
        }
    }
    root.input.push(ValueInfoProto {
        name: LOG_MULTIPLICITY.into(),
        type_: MessageField::some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: 1,
                shape: MessageField::some(TensorShapeProto {
                    dim: vec![
                        Dimension {
                            value: Some(dimension::Value::DimValue(1)),
                            ..Default::default()
                        },
                        Dimension {
                            value: Some(dimension::Value::DimValue(1)),
                            ..Default::default()
                        },
                        Dimension::default(),
                    ],
                    ..Default::default()
                }),
                ..Default::default()
            })),
            ..Default::default()
        }),
        ..Default::default()
    });
    Some(())
}

fn branches(
    graph: &GraphProto,
    hidden: &str,
    cache_pairs: &[(&str, &str)],
    cached: bool,
    outer_weights: &BTreeSet<&str>,
    outer_names: &BTreeSet<&str>,
) -> Option<BTreeSet<usize>> {
    if !graph.input.is_empty()
        || !graph.sparse_initializer.is_empty()
        || !graph.quantization_annotation.is_empty()
    {
        return None;
    }
    let mut weights = outer_weights.clone();
    let mut producers = BTreeMap::new();
    let mut consumers = BTreeMap::<_, Vec<_>>::new();
    for tensor in &graph.initializer {
        if outer_names.contains(tensor.name.as_str()) || tensor.name.starts_with(LOG_MULTIPLICITY) {
            return None;
        }
        weights.insert(tensor.name.as_str());
    }
    for node in &graph.node {
        if !standard(node)
            || node
                .attribute
                .iter()
                .any(|attr| attr.g.is_some() || !attr.graphs.is_empty())
        {
            return None;
        }
        for output in &node.output {
            if output.starts_with(LOG_MULTIPLICITY)
                || producers.insert(output.as_str(), node).is_some()
            {
                return None;
            }
            if node.op_type == "Constant" {
                weights.insert(output.as_str());
            }
        }
        for input in &node.input {
            consumers.entry(input.as_str()).or_default().push(node);
        }
    }
    let origin = |value| projection_source(value, &producers, &weights);
    let mut sites = BTreeSet::new();
    let mut pairs = BTreeSet::new();
    for (at, node) in graph
        .node
        .iter()
        .enumerate()
        .filter(|(_, node)| node.op_type == "Softmax")
    {
        let [input] = node.input.as_slice() else {
            return None;
        };
        let [output] = node.output.as_slice() else {
            return None;
        };
        let Some(score) = producers
            .get(input.as_str())
            .filter(|node| node.op_type == "MatMul")
        else {
            continue;
        };
        let [_, key] = score.input.as_slice() else {
            return None;
        };
        let [context] = consumers.get(output.as_str())?.as_slice() else {
            return None;
        };
        let [probability, value] = context.input.as_slice() else {
            return None;
        };
        if context.op_type != "MatMul" || probability != output {
            return None;
        }
        let (Some(key_root), Some(value_root)) = (origin(key), origin(value)) else {
            continue;
        };
        if cached {
            if !cache_pairs.contains(&(key_root, value_root)) {
                continue;
            }
            if !pairs.insert((key_root, value_root)) {
                return None;
            }
        } else if key_root != hidden || value_root != hidden {
            continue;
        }
        let transpose = producers.get(key.as_str())?;
        if transpose.op_type != "Transpose"
            || !transpose
                .attribute
                .iter()
                .any(|attr| attr.name == "perm" && attr.ints == [0, 2, 1])
            || !node
                .attribute
                .iter()
                .any(|attr| attr.name == "axis" && matches!(attr.i, -1 | 2))
            || outer_names.contains(format!("{LOG_MULTIPLICITY}_{at}").as_str())
        {
            return None;
        }
        sites.insert(at);
    }
    (sites.len() == cache_pairs.len()).then_some(sites)
}

fn projection_source<'a>(
    mut value: &'a str,
    producers: &BTreeMap<&'a str, &'a NodeProto>,
    weights: &BTreeSet<&str>,
) -> Option<&'a str> {
    for _ in 0..=producers.len() {
        let Some(node) = producers.get(value) else {
            return Some(value);
        };
        value = match (node.op_type.as_str(), node.input.as_slice()) {
            ("Reshape" | "Transpose" | "Cast" | "Identity", [input, ..]) => input,
            ("MatMul" | "Add", [input, weight]) if weights.contains(weight.as_str()) => input,
            ("Add", [weight, input]) if weights.contains(weight.as_str()) => input,
            _ => return None,
        };
    }
    None
}

fn standard(node: &NodeProto) -> bool {
    (node.domain.is_empty() || node.domain == "ai.onnx") && node.overload.is_empty()
}

fn tensor_shape(port: &ValueInfoProto) -> Option<&[Dimension]> {
    let tensor = port.type_.as_ref()?.tensor_type();
    (tensor.elem_type == 1).then_some(tensor.shape.as_ref()?.dim.as_slice())
}
