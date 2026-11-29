//! Same-dtype constant-RHS MatMul expressed as a pointwise convolution.
//!
//! This pass runs after precision selection. It neither changes a tensor's
//! dtype nor rounds weights, and does not use a model, task, or filename.
//! Leading dimensions are restored from the actual input shape. Inputs with
//! zero-sized dimensions are routed to the immutable original CPU graph before
//! candidate execution by Graph::run; unproven internal empty shapes are skipped.
//! Same-dtype pointwise corridors retain a packed layout until a source-layout
//! consumer or public output requires restoration.
//! Parallel projections of the same actual input may share a convolution when
//! all RHS values are immutable graph initializers with the same dtype and K.
use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use onnx_protobuf::{
    AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto,
    attribute_proto::AttributeType, tensor_shape_proto::dimension, type_proto,
};
use protobuf::EnumOrUnknown;

const FLOAT: i32 = 1;
const INT64: i32 = 7;
const FLOAT16: i32 = 10;
const MAX_RANK: usize = 8;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Dim {
    Fixed(i64),
    Symbol(String),
    Positive,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Tensor {
    kind: i32,
    dims: Vec<Dim>,
    // This fact must originate in a guarded public input, a positive-size
    // constant, or a supported producer's successful-operation semantics.
    proven_nonempty: bool,
}

/// Preserve every original initializer, public declaration and output name.
/// Constant-foldable weight layout nodes leave source/external bytes unchanged.
/// Unknown contracts, overridable weights, functions and nested graphs are
/// retained rather than assigned guessed shape semantics.
pub(super) fn lower_constant_matmul(model: &mut ModelProto) -> Result<usize> {
    lower_with_restorations(model, &[]).map(|(count, _)| count)
}

/// Remove only unused exact restoration Casts reported by this compilation's
/// precision pass. The model/graph preflight must pass before any pruning.
pub(super) fn lower_with_restorations(
    model: &mut ModelProto,
    restorations: &[super::precision::RestorationCast],
) -> Result<(usize, usize)> {
    let versions = model
        .opset_import
        .iter()
        .filter(|opset| opset.domain.is_empty() || opset.domain == "ai.onnx")
        .collect::<Vec<_>>();
    if versions.len() != 1
        || !(11..=23).contains(&versions[0].version)
        || !model.functions.is_empty()
        || !model.training_info.is_empty()
    {
        return Ok((0, 0));
    }
    let domain = versions[0].domain.clone();
    let version = versions[0].version;
    let Some(graph) = model.graph.as_mut() else {
        return Ok((0, 0));
    };
    if !graph.sparse_initializer.is_empty()
        || !graph.quantization_annotation.is_empty()
        || graph.node.iter().any(|node| {
            !node.overload.is_empty()
                || matches!(node.op_type.as_str(), "If" | "Loop" | "Scan")
                || node
                    .attribute
                    .iter()
                    .any(|a| a.g.is_some() || !a.graphs.is_empty())
        })
    {
        return Ok((0, 0));
    }
    let Some(types) = super::normalize::infer_types(graph) else {
        return Ok((0, 0));
    };
    let Some((tensors, constants, positive_symbols)) = contracts(graph, &types, version) else {
        return Ok((0, 0));
    };
    let removed_restorations = remove_dead_restorations(graph, restorations, &types);
    let groups = projection_groups(graph, &tensors, &constants, &positive_symbols);
    let later_members = groups
        .values()
        .flat_map(|group| group.members.iter().skip(1).map(|(index, _, _)| *index))
        .collect::<BTreeSet<_>>();
    let mut names = Names::new(graph);
    let mut nodes = Vec::with_capacity(graph.node.len());
    let mut weight_kernels = BTreeMap::new();
    let mut layouts = Layouts {
        original: graph
            .input
            .iter()
            .map(|value| value.name.clone())
            .chain(graph.initializer.iter().map(|value| value.name.clone()))
            .collect(),
        ..Default::default()
    };
    let mut count = 0;
    for (index, original) in std::mem::take(&mut graph.node).into_iter().enumerate() {
        if later_members.contains(&index) {
            continue;
        }
        let mut builder = Builder {
            names: &mut names,
            domain: &domain,
            nodes: &mut nodes,
            initializers: &mut graph.initializer,
            weight_kernels: &mut weight_kernels,
        };
        if let Some(group) = groups.get(&index) {
            let left = &tensors[&original.input[0]];
            let input = layouts.pack(&original.input[0], left, group.hidden, &mut builder);
            let weights = builder.node(
                "Concat",
                group
                    .members
                    .iter()
                    .map(|(_, node, _)| node.input[1].clone())
                    .collect(),
                vec![int_attribute("axis", 1)],
            );
            let combined = NodeProto {
                input: vec![original.input[0].clone(), weights],
                ..Default::default()
            };
            let (combined, _) = expand_kernel(
                &combined,
                &input.value,
                group.hidden,
                group.output,
                &mut builder,
            );
            let axis = builder.ints("projection_axis", &[1]);
            let mut offset = 0;
            for (_, source, width) in &group.members {
                // The complete positive-width sum was checked before the group
                // was accepted; every prefix is bounded by that sum.
                let end = offset + *width;
                let start = builder.ints("projection_start", &[offset]);
                let stop = builder.ints("projection_end", &[end]);
                let compute_index = builder.nodes.len();
                let value = builder.node(
                    "Slice",
                    vec![combined.clone(), start, stop, axis.clone()],
                    vec![],
                );
                layouts.packed.insert(
                    source.output[0].clone(),
                    Packed {
                        value,
                        channels: *width,
                        source: Some((source.clone(), compute_index)),
                        ..input.clone()
                    },
                );
                offset = end;
                count += 1;
            }
        } else if let Some((hidden, output)) =
            matmul_contract(&original, &tensors, &constants, &positive_symbols)
        {
            layouts.restore(&original.input[1], &mut builder);
            let left = &tensors[&original.input[0]];
            let input = layouts.pack(&original.input[0], left, hidden, &mut builder);
            let (value, compute_index) =
                expand_kernel(&original, &input.value, hidden, output, &mut builder);
            layouts.packed.insert(
                original.output[0].clone(),
                Packed {
                    value,
                    channels: output,
                    source: Some((original, compute_index)),
                    ..input
                },
            );
            count += 1;
        } else if let Some(plan) = layouts.pointwise(&original, &tensors, &constants) {
            layouts.propagate(original, plan, &tensors, &mut builder);
        } else {
            for name in &original.input {
                layouts.restore(name, &mut builder);
            }
            layouts.original.extend(original.output.iter().cloned());
            builder.nodes.push(original);
        }
    }
    let mut builder = Builder {
        names: &mut names,
        domain: &domain,
        nodes: &mut nodes,
        initializers: &mut graph.initializer,
        weight_kernels: &mut weight_kernels,
    };
    for value in &graph.output {
        layouts.restore(&value.name, &mut builder);
    }
    // Intermediate metadata is not an execution demand. Drop only declarations
    // whose old logical name was replaced by a packed-only producer; keep all
    // public contracts and declarations of materialized original-layout values.
    graph.value_info.retain(|value| {
        !layouts.packed.contains_key(&value.name) || layouts.original.contains(&value.name)
    });
    for (name, packed) in &layouts.packed {
        if !layouts.original.contains(name)
            && let Some((source, index)) = &packed.source
        {
            builder.nodes[*index].name.clone_from(&source.name);
            builder.nodes[*index]
                .doc_string
                .clone_from(&source.doc_string);
            builder.nodes[*index]
                .metadata_props
                .clone_from(&source.metadata_props);
        }
    }
    graph.node = nodes;
    Ok((count, removed_restorations))
}

fn remove_dead_restorations(
    graph: &mut GraphProto,
    restorations: &[super::precision::RestorationCast],
    types: &BTreeMap<String, i32>,
) -> usize {
    let expected = restorations
        .iter()
        .filter_map(|record| {
            let node = record.node();
            if node.op_type == "Cast"
                && node.domain.is_empty()
                && node.input.len() == 1
                && node.output.len() == 1
                && !node.output[0].is_empty()
                && node.attribute.len() == 1
                && attribute_int(node, "to", 0) == Some(i64::from(FLOAT))
                && types.get(&node.input[0]) == Some(&FLOAT16)
                && types.get(&node.output[0]) == Some(&FLOAT)
            {
                Some((node.output[0].as_str(), node))
            } else {
                None
            }
        })
        .collect::<BTreeMap<_, _>>();
    let used = graph
        .node
        .iter()
        .flat_map(|node| node.input.iter().map(String::as_str))
        .chain(graph.output.iter().map(|value| value.name.as_str()))
        .chain(graph.input.iter().map(|value| value.name.as_str()))
        .chain(graph.initializer.iter().map(|value| value.name.as_str()))
        .collect::<BTreeSet<_>>();
    let mut definitions = BTreeMap::new();
    for name in graph.node.iter().flat_map(|node| &node.output) {
        *definitions.entry(name.as_str()).or_insert(0_usize) += 1;
    }
    let removed = expected
        .iter()
        .filter_map(|(name, node)| {
            if !used.contains(name)
                && definitions.get(name) == Some(&1)
                && graph.node.iter().any(|actual| actual == *node)
            {
                Some((*name).to_owned())
            } else {
                None
            }
        })
        .collect::<BTreeSet<_>>();
    graph.node.retain(|node| {
        node.output
            .first()
            .is_none_or(|name| !removed.contains(name))
    });
    graph
        .value_info
        .retain(|value| !removed.contains(&value.name));
    removed.len()
}

fn standard(node: &NodeProto) -> bool {
    node.domain.is_empty() || node.domain == "ai.onnx"
}

fn tensor(value: &ValueInfoProto) -> Option<Tensor> {
    let type_proto::Value::TensorType(value) = value.type_.as_ref()?.value.as_ref()? else {
        return None;
    };
    let shape = value.shape.as_ref()?;
    Some(Tensor {
        kind: value.elem_type,
        dims: shape
            .dim
            .iter()
            .map(|dim| match &dim.value {
                Some(dimension::Value::DimValue(n)) if *n >= 0 => Dim::Fixed(*n),
                Some(dimension::Value::DimParam(name)) if !name.is_empty() => {
                    Dim::Symbol(name.clone())
                }
                _ => Dim::Unknown,
            })
            .collect(),
        proven_nonempty: false,
    })
}

fn positive(dim: &Dim, symbols: &BTreeSet<String>) -> bool {
    match dim {
        Dim::Fixed(n) => *n > 0,
        Dim::Symbol(name) => symbols.contains(name),
        Dim::Positive => true,
        Dim::Unknown => false,
    }
}

fn nonempty(value: &Tensor, _symbols: &BTreeSet<String>) -> bool {
    value.proven_nonempty
}

fn merge_dim(left: &Dim, right: &Dim) -> Option<Dim> {
    match (left, right) {
        (Dim::Fixed(a), Dim::Fixed(b)) if a != b => None,
        (Dim::Fixed(n), _) | (_, Dim::Fixed(n)) => Some(Dim::Fixed(*n)),
        (Dim::Symbol(name), _) | (_, Dim::Symbol(name)) => Some(Dim::Symbol(name.clone())),
        (Dim::Positive, _) | (_, Dim::Positive) => Some(Dim::Positive),
        _ => Some(Dim::Unknown),
    }
}

fn record(map: &mut BTreeMap<String, Tensor>, name: &str, value: Tensor) -> Option<()> {
    if name.is_empty() {
        return None;
    }
    let value = if let Some(old) = map.get(name) {
        if old.kind != value.kind || old.dims.len() != value.dims.len() {
            return None;
        }
        Tensor {
            kind: value.kind,
            dims: old
                .dims
                .iter()
                .zip(&value.dims)
                .map(|(a, b)| merge_dim(a, b))
                .collect::<Option<_>>()?,
            proven_nonempty: old.proven_nonempty || value.proven_nonempty,
        }
    } else {
        value
    };
    if value.proven_nonempty && value.dims.contains(&Dim::Fixed(0)) {
        return None;
    }
    map.insert(name.into(), value);
    Some(())
}

fn integer_values(tensor: &TensorProto) -> Option<Vec<Dim>> {
    if tensor.data_type != INT64 || tensor.data_location.value() != 0 || tensor.dims.len() > 1 {
        return None;
    }
    let count = tensor.dims.iter().try_fold(1_usize, |size, dim| {
        size.checked_mul(usize::try_from(*dim).ok()?)
    })?;
    let values = if tensor.raw_data.is_empty() {
        tensor.int64_data.clone()
    } else {
        if tensor.raw_data.len() != count.checked_mul(8)? {
            return None;
        }
        tensor
            .raw_data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| i64::from_le_bytes(*bytes))
            .collect()
    };
    (values.len() == count).then(|| values.into_iter().map(Dim::Fixed).collect())
}

fn constant_tensor(node: &NodeProto) -> Option<&TensorProto> {
    if !standard(node)
        || node.op_type != "Constant"
        || !node.input.is_empty()
        || node.output.len() != 1
    {
        return None;
    }
    let [attribute] = node.attribute.as_slice() else {
        return None;
    };
    if attribute.name != "value"
        || attribute.type_.enum_value().ok() != Some(AttributeType::TENSOR)
        || !attribute.ref_attr_name.is_empty()
    {
        return None;
    }
    attribute.t.as_ref()
}

type Contracts = (BTreeMap<String, Tensor>, BTreeSet<String>, BTreeSet<String>);

/// A bounded forward proof of rank and dimensions through standard operators.
/// Integer shape values are tracked only through explicit shape/layout ops.
/// No rank is borrowed from an opaque/custom operator's spelling.
fn contracts(graph: &GraphProto, types: &BTreeMap<String, i32>, version: i64) -> Option<Contracts> {
    let mut tensors = BTreeMap::new();
    let mut integers = BTreeMap::new();
    let mut constants = BTreeSet::new();
    let inputs = graph
        .input
        .iter()
        .map(|v| v.name.clone())
        .collect::<BTreeSet<_>>();
    let mut symbols = BTreeSet::new();
    for input in &graph.input {
        if let Some(mut value) = tensor(input) {
            for dim in &mut value.dims {
                match dim {
                    Dim::Symbol(name) => {
                        symbols.insert(name.clone());
                    }
                    Dim::Unknown => *dim = Dim::Positive,
                    _ => {}
                }
            }
            value.proven_nonempty = !value.dims.contains(&Dim::Fixed(0));
            record(&mut tensors, &input.name, value)?;
        }
    }
    // Output/value_info annotations must not narrow a symbolic public input or
    // an inferred intermediate. Only forward operator semantics prove shapes.
    for value in &graph.initializer {
        if inputs.contains(&value.name) {
            continue;
        }
        if value.dims.iter().any(|dim| *dim < 0) {
            return None;
        }
        record(
            &mut tensors,
            &value.name,
            Tensor {
                kind: value.data_type,
                dims: value.dims.iter().copied().map(Dim::Fixed).collect(),
                proven_nonempty: value.dims.iter().all(|dim| *dim > 0),
            },
        )?;
        if !inputs.contains(&value.name) {
            constants.insert(value.name.clone());
            if let Some(data) = integer_values(value) {
                integers.insert(value.name.clone(), data);
            }
        }
    }
    for node in &graph.node {
        if !standard(node) || !node.overload.is_empty() {
            continue;
        }
        if let Some(value) = constant_tensor(node) {
            let name = &node.output[0];
            record(
                &mut tensors,
                name,
                Tensor {
                    kind: value.data_type,
                    dims: value.dims.iter().copied().map(Dim::Fixed).collect(),
                    proven_nonempty: value.dims.iter().all(|dim| *dim > 0),
                },
            )?;
            if !inputs.contains(name) {
                constants.insert(name.clone());
                if let Some(data) = integer_values(value) {
                    integers.insert(name.clone(), data);
                }
            }
        }
        let Some(output_name) = node.output.first().filter(|name| !name.is_empty()) else {
            continue;
        };
        if let Some(value) = infer(node, &tensors, &integers, &symbols, version) {
            record(&mut tensors, output_name, value)?;
        }
        if types.get(output_name) == Some(&INT64)
            && tensors
                .get(output_name)
                .is_some_and(|value| value.dims.len() <= 1)
            && let Some(values) = infer_integers(node, &tensors, &integers)
        {
            integers.insert(output_name.clone(), values);
        }
        if node.output.len() == 1
            && matches!(
                node.op_type.as_str(),
                "Identity" | "Cast" | "Transpose" | "Reshape"
            )
            && !node.input.is_empty()
            && node.input.iter().all(|name| constants.contains(name))
            && !inputs.contains(output_name)
        {
            constants.insert(output_name.clone());
        }
    }
    Some((tensors, constants, symbols))
}

fn attribute_int(node: &NodeProto, name: &str, default: i64) -> Option<i64> {
    match node
        .attribute
        .iter()
        .find(|attribute| attribute.name == name)
    {
        None => Some(default),
        Some(value)
            if value.type_.enum_value().ok() == Some(AttributeType::INT)
                && value.ref_attr_name.is_empty() =>
        {
            Some(value.i)
        }
        _ => None,
    }
}

fn attribute_ints(node: &NodeProto, name: &str) -> Option<Vec<i64>> {
    let value = node
        .attribute
        .iter()
        .find(|attribute| attribute.name == name)?;
    (value.type_.enum_value().ok() == Some(AttributeType::INTS) && value.ref_attr_name.is_empty())
        .then(|| value.ints.clone())
}

fn fixed(values: &[Dim]) -> Option<Vec<i64>> {
    values
        .iter()
        .map(|dim| match dim {
            Dim::Fixed(n) => Some(*n),
            _ => None,
        })
        .collect()
}

fn vector_values<'a>(
    name: &str,
    tensors: &BTreeMap<String, Tensor>,
    integers: &'a BTreeMap<String, Vec<Dim>>,
) -> Option<&'a [Dim]> {
    let value = tensors.get(name)?;
    if value.kind != INT64 || value.dims.len() != 1 {
        return None;
    }
    integers.get(name).map(Vec::as_slice)
}

fn axis(value: i64, rank: usize) -> Option<usize> {
    let rank = i64::try_from(rank).ok()?;
    let value = if value < 0 {
        value.checked_add(rank)?
    } else {
        value
    };
    (0..rank)
        .contains(&value)
        .then(|| usize::try_from(value).ok())
        .flatten()
}

fn broadcast(left: &[Dim], right: &[Dim], symbols: &BTreeSet<String>) -> Option<Vec<Dim>> {
    let rank = left.len().max(right.len());
    let one = Dim::Fixed(1);
    (0..rank)
        .map(|index| {
            let from_end = rank - index;
            let a = left.len().checked_sub(from_end).map_or(&one, |i| &left[i]);
            let b = right
                .len()
                .checked_sub(from_end)
                .map_or(&one, |i| &right[i]);
            match (a, b) {
                (Dim::Fixed(1), value) | (value, Dim::Fixed(1)) => Some(value.clone()),
                (Dim::Fixed(a), Dim::Fixed(b)) => (*a == *b).then_some(Dim::Fixed(*a)),
                (Dim::Fixed(n), _) | (_, Dim::Fixed(n)) if *n > 1 => Some(Dim::Fixed(*n)),
                _ if a == b => Some(a.clone()),
                _ if positive(a, symbols) && positive(b, symbols) => Some(Dim::Positive),
                _ => Some(Dim::Unknown),
            }
        })
        .collect()
}

fn infer(
    node: &NodeProto,
    tensors: &BTreeMap<String, Tensor>,
    integers: &BTreeMap<String, Vec<Dim>>,
    symbols: &BTreeSet<String>,
    version: i64,
) -> Option<Tensor> {
    let input = |index: usize| tensors.get(node.input.get(index)?);
    let first = input(0)?;
    let mut output = first.clone();
    match node.op_type.as_str() {
        "Identity" | "Relu" | "Erf" | "Tanh" | "Sigmoid" | "Gelu" | "Sqrt" | "Exp" | "Log"
        | "Neg" | "Abs" | "Softmax" | "LogSoftmax" | "Clip" | "LayerNormalization" => {}
        "Cast" => output.kind = i32::try_from(attribute_int(node, "to", 0)?).ok()?,
        "Add" | "Sub" | "Mul" | "Div" | "Pow" => {
            let right = input(1)?;
            if first.kind != right.kind {
                return None;
            }
            output.dims = broadcast(&first.dims, &right.dims, symbols)?;
            output.proven_nonempty = first.proven_nonempty && right.proven_nonempty;
        }
        "MatMul" => {
            let right = input(1)?;
            if first.kind != right.kind || first.dims.is_empty() || right.dims.is_empty() {
                return None;
            }
            let mut left_dims = first.dims.clone();
            let mut right_dims = right.dims.clone();
            let left_vector = left_dims.len() == 1;
            let right_vector = right_dims.len() == 1;
            if left_vector {
                left_dims.insert(0, Dim::Fixed(1));
            }
            if right_vector {
                right_dims.push(Dim::Fixed(1));
            }
            if let (Dim::Fixed(a), Dim::Fixed(b)) = (
                &left_dims[left_dims.len() - 1],
                &right_dims[right_dims.len() - 2],
            ) && a != b
            {
                return None;
            }
            output.dims = broadcast(
                &left_dims[..left_dims.len() - 2],
                &right_dims[..right_dims.len() - 2],
                symbols,
            )?;
            if !left_vector {
                output.dims.push(left_dims[left_dims.len() - 2].clone());
            }
            if !right_vector {
                output.dims.push(right_dims[right_dims.len() - 1].clone());
            }
            output.proven_nonempty = first.proven_nonempty && right.proven_nonempty;
        }
        "Gather" => {
            let indices = input(1)?;
            let at = axis(attribute_int(node, "axis", 0)?, first.dims.len())?;
            output.dims = first.dims[..at]
                .iter()
                .chain(&indices.dims)
                .chain(&first.dims[at + 1..])
                .cloned()
                .collect();
            output.proven_nonempty = first.proven_nonempty && indices.proven_nonempty;
        }
        "Transpose" => {
            let permutation = attribute_ints(node, "perm").unwrap_or_else(|| {
                (0..first.dims.len())
                    .rev()
                    .map(|i| i64::try_from(i).unwrap_or(i64::MAX))
                    .collect()
            });
            let order = permutation
                .iter()
                .map(|value| usize::try_from(*value).ok())
                .collect::<Option<Vec<_>>>()?;
            if order.len() != first.dims.len()
                || order.iter().copied().collect::<BTreeSet<_>>() != (0..first.dims.len()).collect()
            {
                return None;
            }
            output.dims = order.into_iter().map(|i| first.dims[i].clone()).collect();
        }
        "Reshape" => {
            let shape = vector_values(node.input.get(1)?, tensors, integers)?;
            if shape.is_empty() {
                output.dims.clear();
                return Some(output);
            }
            let allowzero = attribute_int(node, "allowzero", 0)?;
            if allowzero != 0 || shape.iter().filter(|d| **d == Dim::Fixed(-1)).count() > 1 {
                return None;
            }
            output.dims = shape
                .iter()
                .enumerate()
                .map(|(index, dim)| match dim {
                    Dim::Fixed(0) => first.dims.get(index).cloned(),
                    Dim::Fixed(-1) if nonempty(first, symbols) => Some(Dim::Positive),
                    Dim::Fixed(n) if *n < 0 => None,
                    _ => Some(dim.clone()),
                })
                .collect::<Option<_>>()?;
        }
        "Unsqueeze" | "Squeeze" => {
            let axes = if version < 13 {
                attribute_ints(node, "axes")?
            } else {
                fixed(vector_values(node.input.get(1)?, tensors, integers)?)?
            };
            if node.op_type == "Unsqueeze" {
                let rank = first.dims.len().checked_add(axes.len())?;
                let axes = axes
                    .into_iter()
                    .map(|value| axis(value, rank))
                    .collect::<Option<BTreeSet<_>>>()?;
                if rank != first.dims.len() + axes.len() {
                    return None;
                }
                let mut original = first.dims.iter();
                output.dims = (0..rank)
                    .map(|index| {
                        if axes.contains(&index) {
                            Some(Dim::Fixed(1))
                        } else {
                            original.next().cloned()
                        }
                    })
                    .collect::<Option<_>>()?;
            } else {
                let axes = axes
                    .into_iter()
                    .map(|value| axis(value, first.dims.len()))
                    .collect::<Option<BTreeSet<_>>>()?;
                if axes
                    .iter()
                    .any(|index| matches!(first.dims[*index], Dim::Fixed(n) if n != 1))
                {
                    return None;
                }
                output.dims = first
                    .dims
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !axes.contains(i))
                    .map(|(_, dim)| dim.clone())
                    .collect();
            }
        }
        "ReduceMean" | "ReduceSum" | "ReduceMax" | "ReduceMin" | "ReduceProd" => {
            let axes = if let Some(name) = node.input.get(1) {
                fixed(vector_values(name, tensors, integers)?)?
            } else {
                attribute_ints(node, "axes").unwrap_or_else(|| {
                    (0..first.dims.len())
                        .filter_map(|i| i64::try_from(i).ok())
                        .collect()
                })
            };
            // Empty axes have version/operator-specific noop semantics. Retain
            // their unknown shape rather than borrowing one interpretation.
            if axes.is_empty() {
                return None;
            }
            let axes = axes
                .into_iter()
                .map(|value| axis(value, first.dims.len()))
                .collect::<Option<BTreeSet<_>>>()?;
            let keep = attribute_int(node, "keepdims", 1)?;
            if !matches!(keep, 0 | 1) || !nonempty(first, symbols) {
                return None;
            }
            output.dims = first
                .dims
                .iter()
                .enumerate()
                .filter_map(|(index, dim)| {
                    if axes.contains(&index) {
                        (keep == 1).then_some(Dim::Fixed(1))
                    } else {
                        Some(dim.clone())
                    }
                })
                .collect();
        }
        "Shape" if node.attribute.is_empty() => {
            output.kind = INT64;
            output.dims = vec![Dim::Fixed(i64::try_from(first.dims.len()).ok()?)];
            output.proven_nonempty = !first.dims.is_empty();
        }
        "Concat" => {
            let at = axis(attribute_int(node, "axis", 0)?, first.dims.len())?;
            let values = node
                .input
                .iter()
                .map(|name| tensors.get(name))
                .collect::<Option<Vec<_>>>()?;
            if values
                .iter()
                .any(|v| v.kind != first.kind || v.dims.len() != first.dims.len())
            {
                return None;
            }
            output.proven_nonempty = values.iter().any(|value| value.proven_nonempty);
            for (index, dim) in output.dims.iter_mut().enumerate() {
                if index == at {
                    *dim = values
                        .iter()
                        .try_fold(0_i64, |sum, value| match value.dims[index] {
                            Dim::Fixed(n) => sum.checked_add(n),
                            _ => None,
                        })
                        .map_or_else(
                            || {
                                if values.iter().any(|v| positive(&v.dims[index], symbols)) {
                                    Dim::Positive
                                } else {
                                    Dim::Unknown
                                }
                            },
                            Dim::Fixed,
                        );
                } else {
                    for value in &values {
                        *dim = merge_dim(dim, &value.dims[index])?;
                    }
                }
            }
        }
        "Slice" => {
            let starts = fixed(vector_values(node.input.get(1)?, tensors, integers)?)?;
            let ends = vector_values(node.input.get(2)?, tensors, integers)?;
            let axes = if let Some(name) = node.input.get(3) {
                fixed(vector_values(name, tensors, integers)?)?
            } else {
                (0..starts.len())
                    .map(|i| i64::try_from(i).ok())
                    .collect::<Option<_>>()?
            };
            let steps = if let Some(name) = node.input.get(4) {
                fixed(vector_values(name, tensors, integers)?)?
            } else {
                vec![1; starts.len()]
            };
            if starts.len() != ends.len()
                || starts.len() != axes.len()
                || starts.len() != steps.len()
            {
                return None;
            }
            let mut seen = BTreeSet::new();
            for ((start, end), (at, step)) in starts.iter().zip(ends).zip(axes.iter().zip(steps)) {
                let at = axis(*at, first.dims.len())?;
                if !seen.insert(at) || *start < 0 || step <= 0 {
                    return None;
                }
                output.dims[at] = match (&first.dims[at], end) {
                    (Dim::Fixed(size), Dim::Fixed(end)) if *end >= 0 => {
                        let distance = (*end).min(*size).checked_sub((*start).min(*size))?.max(0);
                        Dim::Fixed(distance.checked_add(step - 1)?.checked_div(step)?)
                    }
                    (size, end)
                        if *start == 0 && positive(size, symbols) && positive(end, symbols) =>
                    {
                        Dim::Positive
                    }
                    _ => Dim::Unknown,
                };
            }
            output.proven_nonempty =
                first.proven_nonempty && output.dims.iter().all(|dim| positive(dim, symbols));
        }
        _ => return None,
    }
    Some(output)
}

fn infer_integers(
    node: &NodeProto,
    tensors: &BTreeMap<String, Tensor>,
    values: &BTreeMap<String, Vec<Dim>>,
) -> Option<Vec<Dim>> {
    let first = || values.get(node.input.first()?);
    match node.op_type.as_str() {
        "Shape" if node.attribute.is_empty() => {
            let input = tensors.get(node.input.first()?)?;
            Some(
                input
                    .dims
                    .iter()
                    .map(|dim| {
                        if !input.proven_nonempty {
                            Dim::Unknown
                        } else {
                            match dim {
                                Dim::Fixed(n) => Dim::Fixed(*n),
                                _ => Dim::Positive,
                            }
                        }
                    })
                    .collect(),
            )
        }
        "Identity" | "Unsqueeze" | "Squeeze" => first().cloned(),
        "Cast" if tensors.get(node.input.first()?)?.kind == INT64 => first().cloned(),
        "Gather" if attribute_int(node, "axis", 0)? == 0 => {
            // Gathering a row from rank-two data returns the whole row, not
            // the flattened scalar at that index. This proof handles vectors.
            let data = vector_values(node.input.first()?, tensors, values)?;
            if tensors.get(node.input.get(1)?)?.dims.len() > 1 {
                return None;
            }
            fixed(values.get(node.input.get(1)?)?)?
                .iter()
                .map(|index| {
                    let index = axis(*index, data.len())?;
                    data.get(index).cloned()
                })
                .collect()
        }
        "Concat" if attribute_int(node, "axis", 0)? == 0 => {
            let mut result = Vec::new();
            for name in &node.input {
                result.extend(vector_values(name, tensors, values)?.iter().cloned());
            }
            Some(result)
        }
        _ => None,
    }
}

fn matmul_contract(
    node: &NodeProto,
    tensors: &BTreeMap<String, Tensor>,
    constants: &BTreeSet<String>,
    symbols: &BTreeSet<String>,
) -> Option<(i64, i64)> {
    if !standard(node)
        || node.op_type != "MatMul"
        || !node.attribute.is_empty()
        || node.input.len() != 2
        || node.output.len() != 1
        || node.input.iter().any(String::is_empty)
        || node.output[0].is_empty()
        || !constants.contains(&node.input[1])
    {
        return None;
    }
    let left = tensors.get(&node.input[0])?;
    let right = tensors.get(&node.input[1])?;
    if !(2..=MAX_RANK).contains(&left.dims.len())
        || right.dims.len() != 2
        || left.kind != right.kind
        || !matches!(left.kind, FLOAT | FLOAT16)
        || !nonempty(left, symbols)
    {
        return None;
    }
    let [Dim::Fixed(hidden), Dim::Fixed(output)] = right.dims.as_slice() else {
        return None;
    };
    if *hidden <= 0 || *output <= 0 || left.dims.last() != Some(&Dim::Fixed(*hidden)) {
        return None;
    }
    Some((*hidden, *output))
}

struct ProjectionGroup {
    hidden: i64,
    output: i64,
    members: Vec<(usize, NodeProto, i64)>,
}

/// Only initializer RHS values can move before their original MatMul. Constant
/// expressions produced by earlier/later nodes retain their original ordering.
fn projection_groups(
    graph: &GraphProto,
    tensors: &BTreeMap<String, Tensor>,
    constants: &BTreeSet<String>,
    symbols: &BTreeSet<String>,
) -> BTreeMap<usize, ProjectionGroup> {
    let inputs = graph
        .input
        .iter()
        .map(|value| value.name.as_str())
        .collect::<BTreeSet<_>>();
    let weights = graph
        .initializer
        .iter()
        .filter(|value| !inputs.contains(value.name.as_str()))
        .map(|value| value.name.as_str())
        .collect::<BTreeSet<_>>();
    let mut defined = graph
        .input
        .iter()
        .map(|value| value.name.clone())
        .chain(graph.initializer.iter().map(|value| value.name.clone()))
        .collect::<BTreeSet<_>>();
    let mut candidates = BTreeMap::<(String, i32, i64), Vec<(usize, NodeProto, i64)>>::new();
    for (index, node) in graph.node.iter().enumerate() {
        if let Some((hidden, output)) = matmul_contract(node, tensors, constants, symbols)
            && weights.contains(node.input[1].as_str())
            && defined.contains(&node.input[0])
        {
            let kind = tensors[&node.input[0]].kind;
            candidates
                .entry((node.input[0].clone(), kind, hidden))
                .or_default()
                .push((index, node.clone(), output));
        }
        defined.extend(node.output.iter().cloned());
    }
    candidates
        .into_iter()
        .filter_map(|((_, _, hidden), members)| {
            if members.len() < 2 {
                return None;
            }
            let output = members
                .iter()
                .try_fold(0_i64, |total, (_, _, width)| total.checked_add(*width))?;
            Some((
                members[0].0,
                ProjectionGroup {
                    hidden,
                    output,
                    members,
                },
            ))
        })
        .collect()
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
            .map(|value| value.name.clone())
            .collect::<BTreeSet<_>>();
        used.extend(graph.initializer.iter().map(|value| value.name.clone()));
        for node in &graph.node {
            used.insert(node.name.clone());
            used.extend(node.input.iter().chain(&node.output).cloned());
        }
        Self { used, next: 0 }
    }
    fn fresh(&mut self, role: &str) -> String {
        loop {
            let name = format!("__mesh_ane_linear_{role}_{}", self.next);
            self.next += 1;
            if self.used.insert(name.clone()) {
                return name;
            }
        }
    }
}

struct Builder<'a> {
    names: &'a mut Names,
    domain: &'a str,
    nodes: &'a mut Vec<NodeProto>,
    initializers: &'a mut Vec<TensorProto>,
    weight_kernels: &'a mut BTreeMap<String, String>,
}
impl Builder<'_> {
    fn ints(&mut self, role: &str, values: &[i64]) -> String {
        let name = self.names.fresh(role);
        self.initializers.push(TensorProto {
            name: name.clone(),
            data_type: INT64,
            dims: vec![i64::try_from(values.len()).expect("generated shape rank is bounded")],
            int64_data: values.to_vec(),
            ..Default::default()
        });
        name
    }
    fn node(&mut self, kind: &str, inputs: Vec<String>, attributes: Vec<AttributeProto>) -> String {
        let output = self.names.fresh(kind);
        self.nodes.push(NodeProto {
            op_type: kind.into(),
            domain: self.domain.into(),
            name: self.names.fresh("node"),
            input: inputs,
            output: vec![output.clone()],
            attribute: attributes,
            ..Default::default()
        });
        output
    }
}
fn ints_attribute(name: &str, values: &[i64]) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        ints: values.to_vec(),
        type_: EnumOrUnknown::new(AttributeType::INTS),
        ..Default::default()
    }
}
fn int_attribute(name: &str, value: i64) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        i: value,
        type_: EnumOrUnknown::new(AttributeType::INT),
        ..Default::default()
    }
}

fn expand_kernel(
    original: &NodeProto,
    input: &str,
    hidden: i64,
    output: i64,
    builder: &mut Builder<'_>,
) -> (String, usize) {
    let weights = if let Some(kernel) = builder.weight_kernels.get(&original.input[1]) {
        kernel.clone()
    } else {
        let weights = builder.node(
            "Transpose",
            vec![original.input[1].clone()],
            vec![ints_attribute("perm", &[1, 0])],
        );
        let weights_shape = builder.ints("weights_shape", &[output, hidden, 1, 1]);
        let weights = builder.node("Reshape", vec![weights, weights_shape], vec![]);
        builder
            .weight_kernels
            .insert(original.input[1].clone(), weights.clone());
        weights
    };
    let index = builder.nodes.len();
    let convolution = builder.node(
        "Conv",
        vec![input.into(), weights],
        vec![
            ints_attribute("kernel_shape", &[1, 1]),
            ints_attribute("strides", &[1, 1]),
            ints_attribute("dilations", &[1, 1]),
            ints_attribute("pads", &[0, 0, 0, 0]),
            int_attribute("group", 1),
        ],
    );
    (convolution, index)
}

#[derive(Clone)]
struct Packed {
    value: String,
    // Shape(anchor)[..-1] is the unchanged logical leading shape. Anchor is
    // always an existing original-layout value, never a deferred restoration.
    anchor: String,
    rank: usize,
    kind: i32,
    channels: i64,
    source: Option<(NodeProto, usize)>,
}

#[derive(Default)]
struct Layouts {
    packed: BTreeMap<String, Packed>,
    original: BTreeSet<String>,
    leading: BTreeMap<String, String>,
    broadcasts: BTreeMap<String, String>,
}

impl Layouts {
    fn pack(
        &mut self,
        name: &str,
        tensor: &Tensor,
        channels: i64,
        builder: &mut Builder<'_>,
    ) -> Packed {
        if let Some(packed) = self.packed.get(name) {
            return packed.clone();
        }
        let matrix_shape = builder.ints("matrix_shape", &[-1, channels]);
        let flat = builder.node("Reshape", vec![name.into(), matrix_shape], vec![]);
        let transposed = builder.node(
            "Transpose",
            vec![flat],
            vec![ints_attribute("perm", &[1, 0])],
        );
        let shape = builder.ints("input_shape", &[1, channels, 1, -1]);
        let value = builder.node("Reshape", vec![transposed, shape], vec![]);
        let packed = Packed {
            value,
            anchor: name.into(),
            rank: tensor.dims.len(),
            kind: tensor.kind,
            channels,
            source: None,
        };
        self.packed.insert(name.into(), packed.clone());
        packed
    }

    fn restore(&mut self, name: &str, builder: &mut Builder<'_>) {
        if self.original.contains(name) {
            return;
        }
        let Some(packed) = self.packed.get(name) else {
            return;
        };
        let leading = if let Some(leading) = self.leading.get(&packed.anchor) {
            leading.clone()
        } else {
            let shape = builder.node("Shape", vec![packed.anchor.clone()], vec![]);
            let start = builder.ints("leading_start", &[0]);
            let end = builder.ints("leading_end", &[-1]);
            let axis = builder.ints("leading_axis", &[0]);
            let leading = builder.node("Slice", vec![shape, start, end, axis], vec![]);
            self.leading.insert(packed.anchor.clone(), leading.clone());
            leading
        };
        let channels_shape = builder.ints("channels_shape", &[packed.channels, -1]);
        let channels = builder.node(
            "Reshape",
            vec![packed.value.clone(), channels_shape],
            vec![],
        );
        let matrix = builder.node(
            "Transpose",
            vec![channels],
            vec![ints_attribute("perm", &[1, 0])],
        );
        let last = builder.ints("output_width", &[packed.channels]);
        let shape = builder.node(
            "Concat",
            vec![leading, last],
            vec![int_attribute("axis", 0)],
        );
        let mut restored = NodeProto {
            op_type: "Reshape".into(),
            domain: builder.domain.into(),
            name: builder.names.fresh("restore"),
            input: vec![matrix, shape],
            output: vec![name.into()],
            ..Default::default()
        };
        if let Some((source, _)) = &packed.source {
            restored.name.clone_from(&source.name);
            restored.doc_string.clone_from(&source.doc_string);
            restored.metadata_props.clone_from(&source.metadata_props);
        }
        builder.nodes.push(restored);
        self.original.insert(name.into());
    }

    fn pointwise(
        &self,
        node: &NodeProto,
        tensors: &BTreeMap<String, Tensor>,
        constants: &BTreeSet<String>,
    ) -> Option<Packed> {
        let arity = match node.op_type.as_str() {
            "Identity" | "Relu" | "Erf" | "Tanh" | "Sigmoid" | "Sqrt" | "Exp" | "Log" | "Neg"
            | "Abs" => 1,
            "Add" | "Sub" | "Mul" | "Div" | "Pow" => 2,
            _ => return None,
        };
        if !standard(node)
            || !node.attribute.is_empty()
            || node.input.len() != arity
            || node.output.len() != 1
            || node.output[0].is_empty()
        {
            return None;
        }
        let mut plan = node
            .input
            .iter()
            .find_map(|name| self.packed.get(name))?
            .clone();
        let mut channels = plan.channels;
        for name in &node.input {
            let tensor = tensors.get(name)?;
            if tensor.kind != plan.kind {
                return None;
            }
            let width = if let Some(packed) = self.packed.get(name) {
                if packed.anchor != plan.anchor
                    || packed.rank != plan.rank
                    || packed.kind != plan.kind
                {
                    return None;
                }
                packed.channels
            } else {
                if !constants.contains(name)
                    || tensor.dims.len() > plan.rank
                    || tensor
                        .dims
                        .iter()
                        .rev()
                        .skip(1)
                        .any(|dim| *dim != Dim::Fixed(1))
                {
                    return None;
                }
                match tensor.dims.last() {
                    None => 1,
                    Some(Dim::Fixed(width)) if *width > 0 => *width,
                    _ => return None,
                }
            };
            if channels != width && channels != 1 && width != 1 {
                return None;
            }
            channels = channels.max(width);
        }
        let output = tensors.get(&node.output[0])?;
        if output.kind != plan.kind
            || !output.proven_nonempty
            || output.dims.len() != plan.rank
            || output.dims.last() != Some(&Dim::Fixed(channels))
        {
            return None;
        }
        plan.channels = channels;
        plan.source = None;
        Some(plan)
    }

    fn propagate(
        &mut self,
        mut node: NodeProto,
        mut plan: Packed,
        tensors: &BTreeMap<String, Tensor>,
        builder: &mut Builder<'_>,
    ) {
        for name in &mut node.input {
            *name = if let Some(packed) = self.packed.get(name.as_str()) {
                packed.value.clone()
            } else if let Some(broadcast) = self.broadcasts.get(name.as_str()) {
                broadcast.clone()
            } else {
                let width = match tensors[name.as_str()].dims.last() {
                    Some(Dim::Fixed(width)) => *width,
                    _ => 1,
                };
                let shape = builder.ints("channel_broadcast", &[1, width, 1, 1]);
                let broadcast = builder.node("Reshape", vec![name.clone(), shape], vec![]);
                self.broadcasts.insert(name.clone(), broadcast.clone());
                broadcast
            };
        }
        let output = node.output[0].clone();
        plan.value = builder.names.fresh("pointwise");
        node.output[0].clone_from(&plan.value);
        builder.nodes.push(node);
        self.packed.insert(output, plan);
    }
}

#[cfg(test)]
mod tests;
