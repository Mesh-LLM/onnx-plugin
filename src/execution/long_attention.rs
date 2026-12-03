//! Shape-gated mixed-precision rewrite for long, unmasked attention regions.

use anyhow::{Context, Result};
use onnx_protobuf::{GraphProto, ModelProto, NodeProto, TensorProto, TypeProto, ValueInfoProto};
use ort::{
    session::builder::GraphOptimizationLevel,
    value::{TensorElementType, ValueType},
};
use protobuf::{Message, MessageField};
use std::collections::{BTreeMap, BTreeSet};

const FLOAT: i32 = 1;
const FLOAT16: i32 = 10;
const MIN_SEQUENCE: i64 = 512;

struct Candidate {
    softmax: usize,
    context: usize,
    scores: String,
    values: String,
    axis: i64,
}

fn standard(node: &NodeProto, name: &str) -> bool {
    (node.domain.is_empty() || node.domain == "ai.onnx") && node.op_type == name
}

fn integer(node: &NodeProto, name: &str) -> Option<i64> {
    node.attribute
        .iter()
        .find(|attribute| {
            attribute.name == name
                && attribute.type_.enum_value().ok()
                    == Some(onnx_protobuf::attribute_proto::AttributeType::INT)
        })
        .map(|attribute| attribute.i)
}

fn float_cast(node: &NodeProto) -> Option<&str> {
    if standard(node, "Cast") && integer(node, "to") == Some(i64::from(FLOAT)) {
        match node.input.as_slice() {
            [source] if !source.is_empty() => return Some(source),
            _ => {}
        }
    }
    None
}

fn scalar_positive(tensor: &TensorProto) -> bool {
    if tensor.dims.iter().any(|dimension| *dimension != 1) {
        return false;
    }
    let value = match (tensor.data_type, tensor.raw_data.as_slice()) {
        (FLOAT, [a, b, c, d]) => Some(f32::from_le_bytes([*a, *b, *c, *d])),
        (FLOAT16, [a, b]) => Some(half::f16::from_bits(u16::from_le_bytes([*a, *b])).to_f32()),
        (FLOAT, []) => match tensor.float_data.as_slice() {
            [value] => Some(*value),
            _ => None,
        },
        (FLOAT16, []) => match tensor.int32_data.as_slice() {
            [value] => u16::try_from(*value)
                .ok()
                .map(|n| half::f16::from_bits(n).to_f32()),
            _ => None,
        },
        _ => None,
    };
    value.is_some_and(|value| value.is_finite() && value > 0.0)
}

fn candidates(model: &ModelProto) -> Vec<Candidate> {
    let Some(graph) = model.graph.as_ref() else {
        return Vec::new();
    };
    if !model.functions.is_empty() || !model.training_info.is_empty() {
        return Vec::new();
    }
    if !model
        .opset_import
        .iter()
        .any(|opset| (opset.domain.is_empty() || opset.domain == "ai.onnx") && opset.version >= 13)
    {
        return Vec::new();
    }

    let public_inputs: BTreeSet<_> = graph
        .input
        .iter()
        .map(|value| value.name.as_str())
        .collect();
    let public_outputs: BTreeSet<_> = graph
        .output
        .iter()
        .map(|value| value.name.as_str())
        .collect();
    let initializers: BTreeMap<_, _> = graph
        .initializer
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();
    let mut producers = BTreeMap::new();
    let mut consumers: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (index, node) in graph.node.iter().enumerate() {
        if node
            .attribute
            .iter()
            .any(|attr| attr.g.is_some() || !attr.graphs.is_empty())
        {
            return Vec::new();
        }
        for output in node.output.iter().filter(|s| !s.is_empty()) {
            if producers.insert(output.as_str(), node).is_some() {
                return Vec::new();
            }
        }
        for input in node.input.iter().filter(|s| !s.is_empty()) {
            consumers.entry(input.as_str()).or_default().push(index);
        }
    }

    let positive_scalar = |name: &str| {
        if public_inputs.contains(name) {
            return false;
        }
        initializers
            .get(name)
            .copied()
            .or_else(|| {
                let node = producers.get(name)?;
                if !standard(node, "Constant") {
                    return None;
                }
                node.attribute
                    .iter()
                    .find(|attr| attr.name == "value")?
                    .t
                    .as_ref()
            })
            .is_some_and(scalar_positive)
    };

    graph
        .node
        .iter()
        .enumerate()
        .filter_map(|(softmax, soft)| {
            if !standard(soft, "Softmax") {
                return None;
            }
            let ([score_input], [probability]) = (soft.input.as_slice(), soft.output.as_slice())
            else {
                return None;
            };
            if public_outputs.contains(probability.as_str()) {
                return None;
            }
            let [context] = consumers.get(probability.as_str())?.as_slice() else {
                return None;
            };
            let context_node = &graph.node[*context];
            if !standard(context_node, "MatMul") || context_node.output.len() != 1 {
                return None;
            }
            let [lhs, rhs] = context_node.input.as_slice() else {
                return None;
            };
            if lhs != probability {
                return None;
            }
            let scores = float_cast(producers.get(score_input.as_str())?)?;
            let values = float_cast(producers.get(rhs.as_str())?)?;
            let mut source = *producers.get(scores)?;
            if standard(source, "Mul") {
                let [a, b] = source.input.as_slice() else {
                    return None;
                };
                source = if positive_scalar(a) {
                    *producers.get(b.as_str())?
                } else if positive_scalar(b) {
                    *producers.get(a.as_str())?
                } else {
                    return None;
                };
            }
            if !standard(source, "MatMul") {
                return None;
            }
            Some(Candidate {
                softmax,
                context: *context,
                scores: scores.to_owned(),
                values: values.to_owned(),
                axis: integer(soft, "axis").unwrap_or(-1),
            })
        })
        .collect()
}

pub(super) fn has_candidates(model: &ModelProto) -> bool {
    !candidates(model).is_empty()
}

fn output(name: &str) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_owned(),
        type_: MessageField::some(TypeProto {
            value: Some(onnx_protobuf::type_proto::Value::TensorType(
                onnx_protobuf::type_proto::Tensor {
                    elem_type: FLOAT16,
                    ..Default::default()
                },
            )),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn probe(
    model: &mut ModelProto,
    list: &[Candidate],
    dimensions: &[(String, i64)],
) -> Result<BTreeMap<String, Vec<i64>>> {
    let graph = model
        .graph
        .as_mut()
        .context("missing ONNX graph for attention shapes")?;
    let public = graph.output.len();
    let mut seen: BTreeSet<_> = graph
        .output
        .iter()
        .map(|value| value.name.clone())
        .collect();
    for name in list.iter().flat_map(|item| [&item.scores, &item.values]) {
        if seen.insert(name.clone()) {
            graph.output.push(output(name));
        }
    }
    let serialized = model.write_to_bytes();
    model
        .graph
        .as_mut()
        .context("missing ONNX graph after shape probe")?
        .output
        .truncate(public);
    let bytes = serialized?;
    let mut builder = super::cpu_session_builder()?
        .with_optimization_level(GraphOptimizationLevel::Level1)
        .map_err(ort::Error::<()>::from)?
        .with_intra_threads(1)
        .map_err(ort::Error::<()>::from)?;
    for (name, size) in dimensions {
        builder = builder
            .with_dimension_override(name, *size)
            .map_err(ort::Error::<()>::from)?;
    }
    let metadata = builder
        .commit_from_memory(&bytes)
        .context("infer concrete attention dimensions")?;
    Ok(metadata
        .outputs()
        .iter()
        .filter_map(|value| {
            let ValueType::Tensor {
                ty: TensorElementType::Float16,
                shape,
                ..
            } = value.dtype()
            else {
                return None;
            };
            Some((value.name().to_owned(), shape.to_vec()))
        })
        .collect())
}

fn fits(item: &Candidate, shapes: &BTreeMap<String, Vec<i64>>) -> bool {
    let (Some(scores), Some(values)) = (shapes.get(&item.scores), shapes.get(&item.values)) else {
        return false;
    };
    let rank = scores.len();
    if !(rank == 3 || rank == 4) || values.len() != rank {
        return false;
    }
    let last_axis = i64::try_from(rank - 1).ok();
    (item.axis == -1 || Some(item.axis) == last_axis)
        && scores.iter().chain(values).all(|size| *size > 0)
        && scores[rank - 2] >= MIN_SEQUENCE
        && scores[rank - 1] >= MIN_SEQUENCE
        && values[rank - 2] == scores[rank - 1]
        && scores[..rank - 2] == values[..rank - 2]
}

fn unique(stem: &str, names: &mut BTreeSet<String>) -> String {
    if names.insert(stem.to_owned()) {
        return stem.to_owned();
    }
    for index in 1u64.. {
        let name = format!("{stem}_{index}");
        if names.insert(name.clone()) {
            return name;
        }
    }
    unreachable!("finite graph cannot use every generated name")
}

fn rewrite_graph(graph: &mut GraphProto, chosen: &[Candidate]) {
    let mut names: BTreeSet<_> = graph
        .node
        .iter()
        .flat_map(|node| node.input.iter().chain(&node.output))
        .chain(
            graph
                .input
                .iter()
                .chain(&graph.output)
                .chain(&graph.value_info)
                .map(|v| &v.name),
        )
        .chain(graph.initializer.iter().map(|v| &v.name))
        .cloned()
        .collect();
    let mut replacements = BTreeMap::new();
    let mut remove_values = BTreeSet::new();
    for item in chosen {
        let soft = &graph.node[item.softmax];
        let context = &graph.node[item.context];
        let mut new_soft = soft.clone();
        let mut new_context = context.clone();
        let name = unique(&format!("{}__half_probability", soft.output[0]), &mut names);
        let value = unique(&format!("{}__half_context", context.output[0]), &mut names);
        new_soft.input[0] = item.scores.clone();
        new_soft.output[0] = name.clone();
        new_context.input[0] = name;
        new_context.input[1] = item.values.clone();
        new_context.output[0] = value.clone();
        let restore = NodeProto {
            op_type: "Cast".to_owned(),
            input: vec![value],
            output: context.output.clone(),
            attribute: vec![onnx_protobuf::AttributeProto {
                name: "to".to_owned(),
                type_: protobuf::EnumOrUnknown::new(
                    onnx_protobuf::attribute_proto::AttributeType::INT,
                ),
                i: i64::from(FLOAT),
                ..Default::default()
            }],
            ..Default::default()
        };
        remove_values.insert(soft.output[0].clone());
        replacements.insert(item.softmax, vec![new_soft]);
        replacements.insert(item.context, vec![new_context, restore]);
    }
    let mut rewritten = Vec::with_capacity(graph.node.len() + chosen.len());
    for (index, node) in std::mem::take(&mut graph.node).into_iter().enumerate() {
        if let Some(replacement) = replacements.remove(&index) {
            rewritten.extend(replacement);
        } else {
            rewritten.push(node);
        }
    }
    graph.node = rewritten;
    graph
        .value_info
        .retain(|info| !remove_values.contains(&info.name));
}

fn fitting_candidates(
    model: &mut ModelProto,
    dimensions: &[(String, i64)],
) -> Result<Vec<Candidate>> {
    let mut list = candidates(model);
    if !list.is_empty() {
        let shapes = probe(model, &list, dimensions)?;
        list.retain(|item| fits(item, &shapes));
    }
    Ok(list)
}

fn softmax_outputs(graph: &GraphProto, sites: &[Candidate]) -> Vec<String> {
    sites
        .iter()
        .map(|site| graph.node[site.softmax].output[0].clone())
        .collect()
}

pub(super) fn eligible_outputs(
    model: &mut ModelProto,
    dimensions: &[(String, i64)],
) -> Result<Vec<String>> {
    let sites = fitting_candidates(model, dimensions)?;
    Ok(model
        .graph
        .as_ref()
        .map_or_else(Vec::new, |graph| softmax_outputs(graph, &sites)))
}

pub(super) fn lower(
    model: &mut ModelProto,
    dimensions: &[(String, i64)],
    expected_outputs: &[String],
) -> Result<bool> {
    let sites = fitting_candidates(model, dimensions)?;
    let Some(graph) = model.graph.as_mut() else {
        return Ok(false);
    };
    if sites.is_empty() || softmax_outputs(graph, &sites) != expected_outputs {
        return Ok(false);
    }
    rewrite_graph(graph, &sites);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(op_type: &str, input: &[&str], output: &str) -> NodeProto {
        NodeProto {
            op_type: op_type.into(),
            input: input.iter().map(|value| (*value).into()).collect(),
            output: vec![output.into()],
            ..Default::default()
        }
    }

    fn widening_cast(input: &str, output: &str) -> NodeProto {
        let mut cast = node("Cast", &[input], output);
        cast.attribute.push(onnx_protobuf::AttributeProto {
            name: "to".into(),
            type_: protobuf::EnumOrUnknown::new(onnx_protobuf::attribute_proto::AttributeType::INT),
            i: i64::from(FLOAT),
            ..Default::default()
        });
        cast
    }

    fn model(masked: bool) -> ModelProto {
        let mut nodes = vec![node("MatMul", &["q", "k"], "scores_half")];
        let scores = if masked {
            nodes.push(node("Add", &["scores_half", "mask"], "masked"));
            "masked"
        } else {
            "scores_half"
        };
        nodes.extend([
            widening_cast(scores, "scores_float"),
            widening_cast("values_half", "values_float"),
            node("Softmax", &["scores_float"], "probability"),
            node("MatMul", &["probability", "values_float"], "context"),
        ]);
        ModelProto {
            graph: MessageField::some(GraphProto {
                node: nodes,
                output: vec![ValueInfoProto {
                    name: "context".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            opset_import: vec![onnx_protobuf::OperatorSetIdProto {
                version: 17,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn masked_shared_and_short_attention_are_not_rewritten() {
        assert!(!has_candidates(&model(true)));
        let mut shared = model(false);
        shared.graph.as_mut().unwrap().node.push(node(
            "Identity",
            &["probability"],
            "also_uses_probability",
        ));
        assert!(!has_candidates(&shared));

        let list = candidates(&model(false));
        assert_eq!(list.len(), 1);
        let mut shapes = BTreeMap::from([
            ("scores_half".into(), vec![6, 511, 512]),
            ("values_half".into(), vec![6, 512, 64]),
        ]);
        assert!(!fits(&list[0], &shapes));
        shapes.insert("scores_half".into(), vec![6, 512, 512]);
        assert!(fits(&list[0], &shapes));
        shapes.insert("scores_half".into(), vec![6, -1, 512]);
        assert!(!fits(&list[0], &shapes));
    }

    #[test]
    fn rewritten_context_preserves_original_output_with_a_widening_cast() {
        let mut prepared = model(false);
        let list = candidates(&prepared);
        let graph = prepared.graph.as_mut().unwrap();
        rewrite_graph(graph, &list);
        let softmax = &graph.node[3];
        let context = &graph.node[4];
        let restore = &graph.node[5];
        assert_eq!(softmax.input, ["scores_half"]);
        assert_eq!(context.input[0], softmax.output[0]);
        assert_eq!(context.input[1], "values_half");
        assert_eq!(restore.input, context.output);
        assert_eq!(restore.output, ["context"]);
        assert_eq!(integer(restore, "to"), Some(i64::from(FLOAT)));
        assert_eq!(graph.output[0].name, "context");
    }
}
