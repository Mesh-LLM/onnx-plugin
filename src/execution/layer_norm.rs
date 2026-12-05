//! Conservative recognition of full FP32, last-axis layer normalization.
//!
//! This module does not select a device or mutate source files. A fused node's
//! registration is not evidence of CPU placement or Neural Engine execution.
use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use onnx_protobuf::{
    AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, TypeProto, ValueInfoProto,
    attribute_proto::AttributeType, tensor_shape_proto::dimension, type_proto,
};
use protobuf::{EnumOrUnknown, MessageField};

const FLOAT: i32 = 1;
const INT64: i32 = 7;

type Shape = Vec<Option<i64>>;

/// Fuse only an exact, validated FP32 normalization decomposition. All original
/// initializers, public IO and other nodes remain unchanged. Dead statistics can
/// be removed later by ordinary graph optimization.
///
/// The graph must already be a valid ONNX graph: same-T arithmetic constraints
/// allow its FP32 Scale initializer to prove the local computation's dtype even
/// when intermediate value_info is absent. Contradictory explicit types reject
/// the match. A separate shape proof prevents broadcast-expanding Scale values
/// from being mistaken for a LayerNormalization scale.
///
/// The standard ONNX domain is intentional: ORT's original contrib
/// LayerNormalization was registered there at version 1, not in com.microsoft.
/// See ORT contrib_ops/cpu/layer_norm.cc and core/graph/contrib_ops/contrib_defs.cc.
/// For opset >=17 this is the standard ONNX operator. Placement must be checked
/// separately by the caller; this transformation alone does not force CPU use.
/// At older opsets the result is an ORT-specific cached graph, not a portable
/// ONNX export. The original model and its opset imports remain unchanged.
pub(super) fn fuse_float32_layer_norm(model: &mut ModelProto) -> Result<usize> {
    let (replacements, _) = float32_layer_norms(model);
    if replacements.is_empty() {
        return Ok(0);
    }
    let count = replacements.len();
    let graph = model.graph.as_mut().expect("graph checked above");
    for (position, matched) in replacements {
        let node = &mut graph.node[position];
        node.op_type = "LayerNormalization".into();
        node.domain.clear();
        node.input = vec![matched.input, matched.scale];
        node.attribute = vec![
            integer_attribute("axis", -1),
            AttributeProto {
                name: "epsilon".into(),
                f: matched.epsilon,
                type_: EnumOrUnknown::new(AttributeType::FLOAT),
                ..Default::default()
            },
            integer_attribute("stash_type", i64::from(FLOAT)),
        ];
        let output = &node.output[0];
        if !graph
            .input
            .iter()
            .chain(&graph.output)
            .chain(&graph.value_info)
            .any(|value| value.name == *output)
        {
            graph.value_info.push(float_hint(output));
        }
    }
    Ok(count)
}

pub(super) fn float32_layer_norms(model: &ModelProto) -> (Vec<(usize, Matched)>, i64) {
    let Some(version) = supported(model) else {
        return (Vec::new(), 0);
    };
    let Some(graph) = model.graph.as_ref() else {
        return (Vec::new(), version);
    };
    let Some(index) = Index::new(graph) else {
        return (Vec::new(), version);
    };
    let shapes = infer_shapes(graph, &index);
    let trailing_dimensions = infer_trailing_dimensions(graph, &shapes);
    let patterns = graph
        .node
        .iter()
        .enumerate()
        .filter_map(|(position, node)| {
            match_pattern(node, &index, &trailing_dimensions, version)
                .map(|matched| (position, matched))
        })
        .collect();
    (patterns, version)
}

fn supported(model: &ModelProto) -> Option<i64> {
    if !model.functions.is_empty() || !model.training_info.is_empty() {
        return None;
    }
    let mut versions = model
        .opset_import
        .iter()
        .filter(|entry| entry.domain.is_empty() || entry.domain == "ai.onnx");
    let version = versions.next()?.version;
    if versions.next().is_some() || !(9..=23).contains(&version) {
        return None;
    }
    let graph = model.graph.as_ref()?;
    if !graph.sparse_initializer.is_empty() || !graph.quantization_annotation.is_empty() {
        return None;
    }
    if graph.node.iter().any(|node| {
        !node.overload.is_empty()
            || node.attribute.iter().any(|attr| {
                attr.g.is_some()
                    || !attr.graphs.is_empty()
                    || attr.sparse_tensor.is_some()
                    || !attr.sparse_tensors.is_empty()
                    || !attr.ref_attr_name.is_empty()
            })
    }) {
        return None;
    }
    Some(version)
}

struct Index<'a> {
    producers: BTreeMap<&'a str, &'a NodeProto>,
    initializers: BTreeMap<&'a str, &'a TensorProto>,
    inputs: BTreeSet<&'a str>,
    input_shapes: BTreeMap<&'a str, Shape>,
    types: BTreeMap<&'a str, i32>,
}

impl<'a> Index<'a> {
    fn new(graph: &'a GraphProto) -> Option<Self> {
        let inputs = graph
            .input
            .iter()
            .map(|value| value.name.as_str())
            .collect::<BTreeSet<_>>();
        if inputs.len() != graph.input.len() || inputs.contains("") {
            return None;
        }
        let mut result = Self {
            producers: BTreeMap::new(),
            initializers: BTreeMap::new(),
            inputs,
            input_shapes: graph
                .input
                .iter()
                .filter_map(|value| declared_shape(value).map(|shape| (value.name.as_str(), shape)))
                .collect(),
            types: BTreeMap::new(),
        };
        for value in graph
            .input
            .iter()
            .chain(&graph.output)
            .chain(&graph.value_info)
        {
            if let Some(kind) = dtype(value) {
                result.record_type(&value.name, kind)?;
            }
        }
        for tensor in &graph.initializer {
            if tensor.name.is_empty() || result.initializers.insert(&tensor.name, tensor).is_some()
            {
                return None;
            }
            result.record_type(&tensor.name, tensor.data_type)?;
        }
        for node in &graph.node {
            for output in node.output.iter().filter(|name| !name.is_empty()) {
                if result.inputs.contains(output.as_str())
                    || result.initializers.contains_key(output.as_str())
                    || result.producers.insert(output, node).is_some()
                {
                    return None;
                }
            }
        }
        Some(result)
    }

    fn record_type(&mut self, name: &'a str, kind: i32) -> Option<()> {
        if kind <= 0 {
            return None;
        }
        if self
            .types
            .insert(name, kind)
            .is_some_and(|previous| previous != kind)
        {
            return None;
        }
        Some(())
    }

    fn producer(&self, name: &str, op: &str, inputs: usize) -> Option<&'a NodeProto> {
        let node = *self.producers.get(name)?;
        (plain(node, op, inputs) && node.output[0] == name).then_some(node)
    }

    fn scale_initializer(&self, name: &str) -> Option<(&'a TensorProto, &'a str)> {
        let mut current = name;
        let mut visited = BTreeSet::new();
        loop {
            if !visited.insert(current) {
                return None;
            }
            if let Some(tensor) = self.initializers.get(current) {
                return Some((tensor, tensor.name.as_str()));
            }
            let alias = self.producer(current, "Identity", 1)?;
            if !alias.attribute.is_empty() {
                return None;
            }
            current = &alias.input[0];
        }
    }

    fn constant(&self, name: &str) -> Option<&'a TensorProto> {
        // An initializer that is also a graph input is runtime-overridable.
        if self.inputs.contains(name) {
            return None;
        }
        if let Some(tensor) = self.initializers.get(name) {
            return Some(tensor);
        }
        let node = self.producer(name, "Constant", 0)?;
        if node.attribute.len() != 1 {
            return None;
        }
        let attr = &node.attribute[0];
        (attr.name == "value" && attr.type_.value() == AttributeType::TENSOR as i32)
            .then(|| attr.t.as_ref())
            .flatten()
    }

    fn float_scalar(&self, name: &str) -> Option<f32> {
        let tensor = self.constant(name)?;
        if !scalar_shape(tensor) || tensor.data_type != FLOAT || !inline_storage(tensor) {
            return None;
        }
        if tensor.raw_data.len() == 4 && tensor.float_data.is_empty() {
            Some(f32::from_le_bytes(
                tensor.raw_data.as_slice().try_into().ok()?,
            ))
        } else if tensor.raw_data.is_empty() && tensor.float_data.len() == 1 {
            Some(tensor.float_data[0])
        } else {
            None
        }
    }

    fn integers(&self, name: &str) -> Option<Vec<i64>> {
        let tensor = self.constant(name)?;
        if tensor.data_type != INT64 || !inline_storage(tensor) {
            return None;
        }
        let count = tensor.dims.iter().try_fold(1usize, |count, &dim| {
            count.checked_mul(usize::try_from(dim).ok()?)
        })?;
        if !tensor.raw_data.is_empty()
            && tensor.int64_data.is_empty()
            && tensor.raw_data.len() == count.checked_mul(8)?
        {
            Some(
                tensor
                    .raw_data
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|chunk| i64::from_le_bytes(*chunk))
                    .collect(),
            )
        } else if tensor.raw_data.is_empty() && tensor.int64_data.len() == count {
            Some(tensor.int64_data.clone())
        } else {
            None
        }
    }

    fn exponent_two(&self, name: &str, version: i64) -> bool {
        self.float_scalar(name) == Some(2.0)
            || (version >= 12
                && self.constant(name).is_some_and(scalar_shape)
                && self.integers(name).as_deref() == Some(&[2]))
    }

    fn mean(&self, name: &str, version: i64) -> Option<&'a NodeProto> {
        let node = *self.producers.get(name)?;
        let expected_inputs = if version < 18 { 1 } else { 2 };
        if !plain(node, "ReduceMean", expected_inputs) || node.output[0] != name {
            return None;
        }
        let mut seen = BTreeSet::new();
        for attr in &node.attribute {
            if !seen.insert(attr.name.as_str()) {
                return None;
            }
            match attr.name.as_str() {
                "axes"
                    if version < 18
                        && attr.type_.value() == AttributeType::INTS as i32
                        && attr.ints == [-1] => {}
                "keepdims" if attr.type_.value() == AttributeType::INT as i32 && attr.i == 1 => (),
                "noop_with_empty_axes"
                    if version >= 18
                        && attr.type_.value() == AttributeType::INT as i32
                        && attr.i == 0 => {}
                _ => return None,
            }
        }
        if version < 18 {
            seen.contains("axes").then_some(node)
        } else {
            let tensor = self.constant(&node.input[1])?;
            (tensor.dims == [1] && self.integers(&node.input[1]).as_deref() == Some(&[-1]))
                .then_some(node)
        }
    }
}

pub(super) struct Matched {
    pub input: String,
    pub scale: String,
    pub immutable_scale: Option<String>,
    pub epsilon: f32,
}

fn match_pattern(
    node: &NodeProto,
    index: &Index<'_>,
    trailing_dimensions: &BTreeMap<String, i64>,
    version: i64,
) -> Option<Matched> {
    if !pure(node, "Mul", 2) {
        return None;
    }
    for (normalized, scale) in [
        (&node.input[0], &node.input[1]),
        (&node.input[1], &node.input[0]),
    ] {
        let Some((gamma, gamma_name)) = index.scale_initializer(scale) else {
            continue;
        };
        if gamma.data_type != FLOAT || gamma.dims.len() != 1 || gamma.dims[0] <= 0 {
            continue;
        }
        let Some(div) = index
            .producer(normalized, "Div", 2)
            .filter(|n| n.attribute.is_empty())
        else {
            continue;
        };
        let Some(centered) = index
            .producer(&div.input[0], "Sub", 2)
            .filter(|n| n.attribute.is_empty())
        else {
            continue;
        };
        let x = &centered.input[0];
        let Some(mean) = index.mean(&centered.input[1], version) else {
            continue;
        };
        if mean.input[0] != *x {
            continue;
        }
        let Some(sqrt) = index
            .producer(&div.input[1], "Sqrt", 1)
            .filter(|n| n.attribute.is_empty())
        else {
            continue;
        };
        let Some(add) = index
            .producer(&sqrt.input[0], "Add", 2)
            .filter(|n| n.attribute.is_empty())
        else {
            continue;
        };
        for (variance, epsilon) in [
            (&add.input[0], &add.input[1]),
            (&add.input[1], &add.input[0]),
        ] {
            let Some(epsilon) = index
                .float_scalar(epsilon)
                .filter(|eps| eps.is_finite() && *eps > 0.0)
            else {
                continue;
            };
            let Some(variance) = index.mean(variance, version) else {
                continue;
            };
            let Some(square) = index.producers.get(variance.input[0].as_str()).copied() else {
                continue;
            };
            if !(pure(square, "Mul", 2)
                && square.input[0] == div.input[0]
                && square.input[1] == div.input[0]
                || pure(square, "Pow", 2)
                    && square.input[0] == div.input[0]
                    && index.exponent_two(&square.input[1], version))
            {
                continue;
            }
            let locals = [
                x.as_str(),
                scale.as_str(),
                node.output[0].as_str(),
                normalized.as_str(),
                centered.output[0].as_str(),
                mean.output[0].as_str(),
                square.output[0].as_str(),
                variance.output[0].as_str(),
                sqrt.output[0].as_str(),
                add.output[0].as_str(),
            ];
            if locals
                .iter()
                .any(|name| index.types.get(name).is_some_and(|kind| *kind != FLOAT))
            {
                continue;
            }
            // Mul alone allows Scale to enlarge a last dimension of 1. LN does
            // not, so require a proven, matching normalized dimension.
            if trailing_dimensions.get(x) != Some(&gamma.dims[0]) {
                continue;
            }
            // Overridable gamma must retain its original rank/extent contract.
            if index.inputs.contains(gamma_name)
                && !index
                    .input_shapes
                    .get(gamma_name)
                    .is_some_and(|shape| shape.as_slice() == [Some(gamma.dims[0])])
            {
                continue;
            }
            return Some(Matched {
                input: x.clone(),
                scale: scale.clone(),
                immutable_scale: (!index.inputs.contains(gamma_name)).then(|| gamma_name.into()),
                epsilon,
            });
        }
    }
    None
}

fn standard(node: &NodeProto) -> bool {
    node.domain.is_empty() || node.domain == "ai.onnx"
}
fn plain(node: &NodeProto, op: &str, inputs: usize) -> bool {
    standard(node)
        && node.overload.is_empty()
        && node.op_type == op
        && node.input.len() == inputs
        && node.output.len() == 1
        && !node.output[0].is_empty()
        && node.input.iter().all(|name| !name.is_empty())
}
fn pure(node: &NodeProto, op: &str, inputs: usize) -> bool {
    plain(node, op, inputs) && node.attribute.is_empty()
}
fn inline_storage(tensor: &TensorProto) -> bool {
    tensor.segment.is_none()
        && tensor.external_data.is_empty()
        && tensor.data_location.value() == 0
        && tensor.int32_data.is_empty()
        && tensor.string_data.is_empty()
        && tensor.double_data.is_empty()
        && tensor.uint64_data.is_empty()
        && (tensor.data_type == FLOAT && tensor.int64_data.is_empty()
            || tensor.data_type == INT64 && tensor.float_data.is_empty())
}
fn scalar_shape(tensor: &TensorProto) -> bool {
    // A rank-one single value broadcasts across every non-scalar LN input.
    // Higher-rank all-one tensors could enlarge the original graph's rank.
    tensor.dims.is_empty() || tensor.dims == [1]
}
fn dtype(value: &ValueInfoProto) -> Option<i32> {
    match value.type_.as_ref()?.value.as_ref()? {
        type_proto::Value::TensorType(tensor) if tensor.elem_type > 0 => Some(tensor.elem_type),
        _ => None,
    }
}
fn integer_attribute(name: &str, value: i64) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        i: value,
        type_: EnumOrUnknown::new(AttributeType::INT),
        ..Default::default()
    }
}
fn float_hint(name: &str) -> ValueInfoProto {
    ValueInfoProto {
        name: name.into(),
        type_: MessageField::some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: FLOAT,
                ..Default::default()
            })),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn declared_shape(value: &ValueInfoProto) -> Option<Shape> {
    match value.type_.as_ref()?.value.as_ref()? {
        type_proto::Value::TensorType(tensor) => Some(
            tensor
                .shape
                .as_ref()?
                .dim
                .iter()
                .map(|dim| match dim.value.as_ref() {
                    Some(dimension::Value::DimValue(value)) if *value >= 0 => Some(*value),
                    _ => None,
                })
                .collect(),
        ),
        _ => None,
    }
}

/// Partial shape inference using only standard operator semantics. Unknown axes,
/// dimensions and unsupported producers remain unknown, never guessed from Scale.
fn infer_shapes(graph: &GraphProto, index: &Index<'_>) -> BTreeMap<String, Shape> {
    let mut shapes = BTreeMap::new();
    for value in graph
        .input
        .iter()
        .chain(&graph.output)
        .chain(&graph.value_info)
    {
        if let Some(shape) = declared_shape(value) {
            shapes.insert(value.name.clone(), shape);
        }
    }
    for tensor in &graph.initializer {
        shapes
            .entry(tensor.name.clone())
            .or_insert_with(|| tensor.dims.iter().map(|&dim| Some(dim)).collect());
    }
    for node in &graph.node {
        if !standard(node) || !node.overload.is_empty() || node.output.is_empty() {
            continue;
        }
        let input = |position: usize| {
            node.input
                .get(position)
                .and_then(|name| shapes.get(name))
                .cloned()
        };
        let attr_i = |name: &str, default: i64| {
            node.attribute
                .iter()
                .find(|attr| attr.name == name)
                .map_or(Some(default), |attr| {
                    (attr.type_.value() == AttributeType::INT as i32).then_some(attr.i)
                })
        };
        let shape = match node.op_type.as_str() {
            "Constant" => node
                .output
                .first()
                .and_then(|name| index.constant(name))
                .map(|tensor| tensor.dims.iter().map(|&dim| Some(dim)).collect()),
            "Add" | "Sub" | "Mul" | "Div" | "Pow" => broadcast(input(0), input(1)),
            "Identity" | "Cast" | "Relu" | "Gelu" | "Erf" | "Sqrt" | "Tanh" | "Sigmoid"
            | "Softmax" | "LayerNormalization" => input(0),
            "MatMul" => input(0).zip(input(1)).and_then(|(left, right)| {
                if left.len() < 2 || right.len() < 2 {
                    return None;
                }
                let mut batch = broadcast(
                    Some(left[..left.len() - 2].to_vec()),
                    Some(right[..right.len() - 2].to_vec()),
                )?;
                batch.push(left[left.len() - 2]);
                batch.push(right[right.len() - 1]);
                Some(batch)
            }),
            "Gemm" => input(0).zip(input(1)).and_then(|(left, right)| {
                if left.len() != 2 || right.len() != 2 {
                    return None;
                }
                let a = attr_i("transA", 0)?;
                let b = attr_i("transB", 0)?;
                if ![0, 1].contains(&a) || ![0, 1].contains(&b) {
                    return None;
                }
                Some(vec![
                    left[usize::try_from(a).ok()?],
                    right[usize::try_from(1 - b).ok()?],
                ])
            }),
            "Conv" => input(0).zip(input(1)).and_then(|(data, weight)| {
                if data.len() < 3 || data.len() != weight.len() {
                    return None;
                }
                let mut result = vec![None; data.len()];
                result[0] = data[0];
                result[1] = weight[0];
                Some(result)
            }),
            "Transpose" => input(0).and_then(|data| {
                let perm = match node.attribute.iter().find(|attr| attr.name == "perm") {
                    Some(attr) if attr.type_.value() == AttributeType::INTS as i32 => {
                        attr.ints.clone()
                    }
                    Some(_) => return None,
                    None => (0..i64::try_from(data.len()).ok()?).rev().collect(),
                };
                if perm.len() != data.len()
                    || perm.iter().collect::<BTreeSet<_>>().len() != data.len()
                {
                    return None;
                }
                perm.iter()
                    .map(|&axis| data.get(usize::try_from(axis).ok()?).copied())
                    .collect()
            }),
            "Gather" => input(0).zip(input(1)).and_then(|(data, indices)| {
                let rank = i64::try_from(data.len()).ok()?;
                let axis = attr_i("axis", 0)?;
                let axis = usize::try_from(if axis < 0 {
                    axis.checked_add(rank)?
                } else {
                    axis
                })
                .ok()?;
                if axis >= data.len() {
                    return None;
                }
                Some(
                    data[..axis]
                        .iter()
                        .chain(&indices)
                        .chain(&data[axis + 1..])
                        .copied()
                        .collect(),
                )
            }),
            "Reshape" => node
                .input
                .get(1)
                .and_then(|name| index.integers(name))
                .and_then(|target| {
                    let data = input(0);
                    let allowzero = attr_i("allowzero", 0)?;
                    target
                        .iter()
                        .enumerate()
                        .map(|(position, &dim)| match dim {
                            value if value > 0 => Some(Some(value)),
                            0 if allowzero == 0 => Some(
                                data.as_ref()
                                    .and_then(|shape| shape.get(position))
                                    .copied()
                                    .flatten(),
                            ),
                            0 if allowzero == 1 => Some(Some(0)),
                            -1 => Some(None),
                            _ => None,
                        })
                        .collect()
                }),
            "ReduceMean" => input(0).and_then(|mut data| {
                let axes = match node.attribute.iter().find(|attr| attr.name == "axes") {
                    Some(attr) if attr.type_.value() == AttributeType::INTS as i32 => {
                        attr.ints.clone()
                    }
                    Some(_) => return None,
                    None => index.integers(node.input.get(1)?)?,
                };
                if axes != [-1] || attr_i("keepdims", 1)? != 1 {
                    return None;
                }
                *data.last_mut()? = Some(1);
                Some(data)
            }),
            "Unsqueeze" => input(0).and_then(|data| {
                let axes = match node.attribute.iter().find(|attr| attr.name == "axes") {
                    Some(attr) if attr.type_.value() == AttributeType::INTS as i32 => {
                        attr.ints.clone()
                    }
                    Some(_) => return None,
                    None => index.integers(node.input.get(1)?)?,
                };
                let rank = data.len().checked_add(axes.len())?;
                let rank_i = i64::try_from(rank).ok()?;
                let axes = axes
                    .into_iter()
                    .map(|axis| {
                        let axis = if axis < 0 {
                            axis.checked_add(rank_i)?
                        } else {
                            axis
                        };
                        (axis < rank_i)
                            .then(|| usize::try_from(axis).ok())
                            .flatten()
                    })
                    .collect::<Option<BTreeSet<_>>>()?;
                if axes.len() != rank - data.len() {
                    return None;
                }
                let mut dimensions = data.into_iter();
                (0..rank)
                    .map(|axis| {
                        if axes.contains(&axis) {
                            Some(Some(1))
                        } else {
                            dimensions.next()
                        }
                    })
                    .collect()
            }),
            _ => None,
        };
        if let Some(shape) = shape {
            shapes.entry(node.output[0].clone()).or_insert(shape);
        }
    }
    shapes
}

fn broadcast(left: Option<Shape>, right: Option<Shape>) -> Option<Shape> {
    let (left, right) = (left?, right?);
    let rank = left.len().max(right.len());
    (0..rank)
        .map(|offset| {
            let a = left
                .len()
                .checked_sub(offset + 1)
                .map_or(Some(1), |index| left[index]);
            let b = right
                .len()
                .checked_sub(offset + 1)
                .map_or(Some(1), |index| right[index]);
            match (a, b) {
                (Some(a), Some(b)) if a == b => Some(Some(a)),
                (Some(1), b) => Some(b),
                (a, Some(1)) => Some(a),
                (Some(_), Some(_)) => None,
                (Some(dim), None) | (None, Some(dim)) => Some(Some(dim)),
                (None, None) => Some(None),
            }
        })
        .collect::<Option<Vec<_>>>()
        .map(|mut shape| {
            shape.reverse();
            shape
        })
}

/// A trailing extent is useful even when dynamic shape computation has hidden
/// the tensor's rank. Keep these facts separate from full shapes: an Add with a
/// vector of width D > 1 proves a width D result for every valid broadcast, but
/// cannot establish the result's rank or any of its other dimensions.
///
/// As with full shape inference, these rules use a valid standard ONNX graph's
/// schema constraints. They propagate dimension facts only, never tensor dtype
/// guesses or semantics borrowed from identically named custom operators.
fn infer_trailing_dimensions(
    graph: &GraphProto,
    shapes: &BTreeMap<String, Shape>,
) -> BTreeMap<String, i64> {
    let mut dimensions = shapes
        .iter()
        .filter_map(|(name, shape)| {
            shape
                .last()
                .copied()
                .flatten()
                .map(|dimension| (name.clone(), dimension))
        })
        .collect::<BTreeMap<_, _>>();
    for node in &graph.node {
        if !standard(node)
            || !node.overload.is_empty()
            || node.output.is_empty()
            || node.output[0].is_empty()
        {
            continue;
        }
        let input = |position: usize| {
            node.input
                .get(position)
                .and_then(|name| dimensions.get(name))
                .copied()
        };
        let dimension = match node.op_type.as_str() {
            "Add" | "Sub" | "Mul" | "Div" | "Pow" if pure(node, &node.op_type, 2) => {
                broadcast_trailing(input(0), input(1))
            }
            "Identity" if pure(node, "Identity", 1) => input(0),
            "Cast" | "CastLike" | "Relu" | "Gelu" | "Erf" | "Sqrt" | "Tanh" | "Sigmoid"
            | "Softmax" | "LayerNormalization" | "Abs" | "Neg" | "Reciprocal" | "Exp" | "Log"
            | "Floor" | "Ceil" | "Clip" => input(0),
            "MatMul" if pure(node, "MatMul", 2) => {
                // Matrix RHS guarantees its final dimension survives even if
                // the LHS is an unranked tensor or a rank-one vector. A known
                // scalar LHS is invalid and provides no usable proof.
                node.input
                    .get(1)
                    .and_then(|name| shapes.get(name))
                    .filter(|right| right.len() >= 2)
                    .filter(|_| {
                        !node
                            .input
                            .first()
                            .and_then(|name| shapes.get(name))
                            .is_some_and(Vec::is_empty)
                    })
                    .and_then(|right| right.last())
                    .copied()
                    .flatten()
            }
            "Gemm" if (2..=3).contains(&node.input.len()) => {
                let trans_b = node
                    .attribute
                    .iter()
                    .find(|attribute| attribute.name == "transB")
                    .map_or(Some(0), |attribute| {
                        (attribute.type_.value() == AttributeType::INT as i32
                            && [0, 1].contains(&attribute.i))
                        .then_some(attribute.i)
                    });
                node.input
                    .get(1)
                    .and_then(|name| shapes.get(name))
                    .filter(|right| right.len() == 2)
                    .zip(trans_b)
                    .and_then(|(right, trans_b)| {
                        right
                            .get(usize::try_from(1 - trans_b).ok()?)
                            .copied()
                            .flatten()
                    })
            }
            "Transpose" => {
                // An explicit valid permutation establishes which source axis
                // is last without turning a trailing fact into a full shape.
                node.attribute
                    .iter()
                    .find(|attribute| attribute.name == "perm")
                    .filter(|attribute| attribute.type_.value() == AttributeType::INTS as i32)
                    .filter(|attribute| {
                        let perm = &attribute.ints;
                        !perm.is_empty()
                            && perm.iter().copied().collect::<BTreeSet<_>>()
                                == (0..i64::try_from(perm.len()).unwrap_or(0))
                                    .collect::<BTreeSet<_>>()
                            && perm.last().copied() == i64::try_from(perm.len() - 1).ok()
                    })
                    .and_then(|_| input(0))
            }
            _ => None,
        };
        let broadcast_conflict =
            matches!(node.op_type.as_str(), "Add" | "Sub" | "Mul" | "Div" | "Pow")
                && input(0)
                    .zip(input(1))
                    .is_some_and(|(left, right)| left != right && left != 1 && right != 1);
        if let Some(dimension) = dimension {
            match dimensions.get(&node.output[0]) {
                Some(previous) if *previous != dimension => {
                    // Contradictory explicit shape information cannot justify
                    // a rewrite, even for an otherwise recognized operator.
                    dimensions.remove(&node.output[0]);
                }
                _ => {
                    dimensions.insert(node.output[0].clone(), dimension);
                }
            }
        } else if broadcast_conflict {
            dimensions.remove(&node.output[0]);
        }
    }
    dimensions
}

fn broadcast_trailing(left: Option<i64>, right: Option<i64>) -> Option<i64> {
    match (left, right) {
        (Some(left), Some(right)) if left == right => Some(left),
        (Some(1), right) => right,
        (left, Some(1)) => left,
        (Some(_), Some(_)) => None,
        (Some(dimension), None) | (None, Some(dimension)) if dimension > 1 => Some(dimension),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_protobuf::{
        Message, OperatorSetIdProto, TensorShapeProto, tensor_shape_proto::Dimension,
    };
    use ort::{session::builder::GraphOptimizationLevel, value::Tensor};
    use std::time::Instant;

    fn value(name: &str, dims: &[i64]) -> ValueInfoProto {
        let mut result = float_hint(name);
        let Some(type_proto::Value::TensorType(tensor)) =
            result.type_.as_mut().unwrap().value.as_mut()
        else {
            unreachable!()
        };
        tensor.shape = MessageField::some(TensorShapeProto {
            dim: dims
                .iter()
                .map(|&dim| Dimension {
                    value: Some(dimension::Value::DimValue(dim)),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        });
        result
    }

    fn node(op: &str, inputs: &[&str], output: &str) -> NodeProto {
        NodeProto {
            name: format!("arbitrary_{output}"),
            op_type: op.into(),
            input: inputs.iter().map(|name| (*name).into()).collect(),
            output: vec![output.into()],
            ..Default::default()
        }
    }
    fn float(name: &str, dims: &[i64], values: &[f32]) -> TensorProto {
        TensorProto {
            name: name.into(),
            data_type: FLOAT,
            dims: dims.into(),
            float_data: values.into(),
            ..Default::default()
        }
    }
    fn mean(input: &str, output: &str, version: i64) -> NodeProto {
        let mut result = node("ReduceMean", &[input], output);
        result.attribute.push(integer_attribute("keepdims", 1));
        if version < 18 {
            result.attribute.push(AttributeProto {
                name: "axes".into(),
                ints: vec![-1],
                type_: EnumOrUnknown::new(AttributeType::INTS),
                ..Default::default()
            });
        } else {
            result.input.push("axes".into());
        }
        result
    }
    fn model(version: i64, pow: bool) -> ModelProto {
        let mut initializers = vec![
            float("scale", &[4], &[0.5, 1.0, -1.0, 2.0]),
            float("bias", &[4], &[0.1, -0.2, 0.3, -0.4]),
            float("epsilon", &[], &[1e-5]),
            float("power", &[], &[2.0]),
        ];
        if version >= 18 {
            initializers.push(TensorProto {
                name: "axes".into(),
                data_type: INT64,
                dims: vec![1],
                int64_data: vec![-1],
                ..Default::default()
            });
        }
        let nodes = vec![
            mean("input", "mean", version),
            node("Sub", &["input", "mean"], "centered"),
            if pow {
                node("Pow", &["centered", "power"], "squared")
            } else {
                node("Mul", &["centered", "centered"], "squared")
            },
            mean("squared", "variance", version),
            node("Add", &["variance", "epsilon"], "stabilized"),
            node("Sqrt", &["stabilized"], "denominator"),
            node("Div", &["centered", "denominator"], "normalized"),
            node("Mul", &["normalized", "scale"], "scaled"),
            node("Add", &["scaled", "bias"], "output"),
            node("Identity", &["input"], "echo"),
        ];
        let outputs = [
            ("output", [4, 4]),
            ("scaled", [4, 4]),
            ("mean", [4, 1]),
            ("centered", [4, 4]),
            ("squared", [4, 4]),
            ("variance", [4, 1]),
            ("stabilized", [4, 1]),
            ("denominator", [4, 1]),
            ("normalized", [4, 4]),
            ("echo", [4, 4]),
        ]
        .into_iter()
        .map(|(name, dims)| value(name, &dims))
        .collect();
        ModelProto {
            ir_version: 8,
            opset_import: vec![OperatorSetIdProto {
                version,
                ..Default::default()
            }],
            graph: MessageField::some(GraphProto {
                name: "unrelated_graph_identifier".into(),
                input: vec![value("input", &[4, 4])],
                output: outputs,
                node: nodes,
                initializer: initializers,
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn private_half_graph_retains_original_normalization_parameters() -> Result<()> {
        for version in [14, 18] {
            let mut model = model(version, true);
            super::super::precision::lower_private_fp16_with_full_norm(&mut model)?;
            let graph = model.graph.as_ref().unwrap();
            let boundary = graph
                .node
                .iter()
                .find(|node| node.output.as_slice() == ["scaled"])
                .unwrap();
            assert_eq!(boundary.op_type, "Cast");
            assert_eq!(boundary.attribute[0].i, 10);
            let retained_scale = graph
                .initializer
                .iter()
                .find(|tensor| tensor.name.contains("normalization_scale"))
                .unwrap();
            assert_eq!(retained_scale.data_type, FLOAT);
            assert_eq!(retained_scale.float_data, [0.5, 1.0, -1.0, 2.0]);
            let retained_epsilon = graph
                .initializer
                .iter()
                .find(|tensor| tensor.name.contains("normalization_epsilon"))
                .unwrap();
            assert_eq!(retained_epsilon.float_data, [1e-5]);
        }
        Ok(())
    }

    #[test]
    fn cpu_equivalence_finite_near_constant_all_intermediates_and_public_io() {
        let inputs: Vec<f32> = vec![
            1.0, 1.0, 1.0, 1.0, 1.0, 1.00001, 0.99999, 1.00002, -3.0, -0.5, 0.25, 7.0, -0.0, 0.0,
            -0.0, 0.0,
        ];
        // Old contrib and current standard versions, and both square forms.
        for version in [13, 17, 18] {
            for pow in [false, true] {
                let original = model(version, pow);
                let mut transformed = original.clone();
                assert_eq!(fuse_float32_layer_norm(&mut transformed).unwrap(), 1);
                let a = original.graph.as_ref().unwrap();
                let b = transformed.graph.as_ref().unwrap();
                assert_eq!(a.input, b.input);
                assert_eq!(a.output, b.output);
                assert_eq!(a.initializer, b.initializer);
                assert_eq!(a.node.len(), b.node.len());
                assert_eq!(original.opset_import, transformed.opset_import);
                for (position, (source, actual)) in a.node.iter().zip(&b.node).enumerate() {
                    if position != 7 {
                        assert_eq!(source, actual);
                    } else {
                        assert_eq!(source.name, actual.name);
                        assert_eq!(source.output, actual.output);
                    }
                }
                let mut reference = crate::execution::cpu_session_builder()
                    .unwrap()
                    .with_optimization_level(GraphOptimizationLevel::Disable)
                    .unwrap()
                    .commit_from_memory(&original.write_to_bytes().unwrap())
                    .unwrap();
                let mut candidate = crate::execution::cpu_session_builder()
                    .unwrap()
                    .with_optimization_level(GraphOptimizationLevel::Disable)
                    .unwrap()
                    .commit_from_memory(&transformed.write_to_bytes().unwrap())
                    .unwrap();
                // Always execute and time both variants before quality assertions.
                let start = Instant::now();
                let expected = reference.run(ort::inputs!["input" => Tensor::from_array(([4usize,4], inputs.clone())).unwrap()]).unwrap();
                let reference_time = start.elapsed();
                let start = Instant::now();
                let actual = candidate.run(ort::inputs!["input" => Tensor::from_array(([4usize,4], inputs.clone())).unwrap()]).unwrap();
                let candidate_time = start.elapsed();
                eprintln!(
                    "layer_norm contract test opset={version} pow={pow} original_us={} fused_us={}; quality follows; diagnostic single-run timing only",
                    reference_time.as_micros(),
                    candidate_time.as_micros()
                );
                assert_eq!(expected.len(), actual.len());
                for output in &a.output {
                    let (expected_shape, expected_values) = expected[output.name.as_str()]
                        .try_extract_tensor::<f32>()
                        .unwrap();
                    let (actual_shape, actual_values) = actual[output.name.as_str()]
                        .try_extract_tensor::<f32>()
                        .unwrap();
                    assert_eq!(expected_shape, actual_shape);
                    assert_eq!(expected_values.len(), actual_values.len());
                    for (&expected, &actual) in expected_values.iter().zip(actual_values) {
                        assert!(
                            expected.is_finite() && actual.is_finite(),
                            "{} nonfinite output",
                            output.name
                        );
                        assert!(
                            (expected - actual).abs() <= 0.002 * expected.abs().max(1.0),
                            "{}: {expected} vs {actual}",
                            output.name
                        );
                    }
                    if output.name != "scaled" && output.name != "output" {
                        assert_eq!(expected_values, actual_values);
                    }
                }
            }
        }
    }

    fn unchanged(mut model: ModelProto) {
        let original = model.clone();
        assert_eq!(fuse_float32_layer_norm(&mut model).unwrap(), 0);
        assert_eq!(model, original);
    }

    #[test]
    fn rejects_wrong_axes_power_mean_identity_dtype_and_scale_expansion() {
        let mut wrong = model(17, true);
        wrong.graph.as_mut().unwrap().node[0].attribute[1].ints = vec![-2];
        unchanged(wrong);
        let mut wrong = model(18, true);
        wrong
            .graph
            .as_mut()
            .unwrap()
            .initializer
            .last_mut()
            .unwrap()
            .int64_data = vec![0];
        unchanged(wrong);
        let mut wrong = model(17, true);
        wrong.graph.as_mut().unwrap().initializer[3].float_data = vec![3.0];
        unchanged(wrong);
        let mut wrong = model(17, true);
        let graph = wrong.graph.as_mut().unwrap();
        graph.input.push(value("unrelated", &[4, 4]));
        graph.node[0].input[0] = "unrelated".into();
        unchanged(wrong);
        let mut wrong = model(17, true);
        wrong.graph.as_mut().unwrap().node[3].input[0] = "centered".into();
        unchanged(wrong);
        let mut wrong = model(17, true);
        wrong.graph.as_mut().unwrap().node[2].input[0] = "input".into();
        unchanged(wrong);
        let mut wrong = model(17, true);
        let graph = wrong.graph.as_mut().unwrap();
        let mut info = float_hint("centered");
        if let Some(type_proto::Value::TensorType(tensor)) =
            info.type_.as_mut().unwrap().value.as_mut()
        {
            tensor.elem_type = 10;
        }
        graph.value_info.push(info);
        unchanged(wrong);
        let mut wrong = model(17, true);
        wrong.graph.as_mut().unwrap().input[0] = value("input", &[4, 1]);
        unchanged(wrong);
        let mut wrong = model(17, true);
        wrong
            .graph
            .as_mut()
            .unwrap()
            .input
            .push(float_hint("scale"));
        unchanged(wrong);
    }

    #[test]
    fn never_freezes_overridable_epsilon_exponent_or_axes_and_rejects_custom_domains() {
        for name in ["epsilon", "power", "axes"] {
            let mut wrong = model(18, true);
            let graph = wrong.graph.as_mut().unwrap();
            let mut input = value(name, if name == "axes" { &[1] } else { &[] });
            if name == "axes"
                && let Some(type_proto::Value::TensorType(tensor)) =
                    input.type_.as_mut().unwrap().value.as_mut()
            {
                tensor.elem_type = INT64;
            }
            graph.input.push(input);
            unchanged(wrong);
        }
        for position in 0..8 {
            let mut wrong = model(17, true);
            wrong.graph.as_mut().unwrap().node[position].domain = "example.same_spelling".into();
            unchanged(wrong);
        }
        let mut wrong = model(17, true);
        wrong.graph.as_mut().unwrap().node[6]
            .attribute
            .push(integer_attribute("unexpected", 1));
        unchanged(wrong);
        let mut wrong = model(17, true);
        wrong.graph.as_mut().unwrap().node[3].attribute[0].i = 0;
        unchanged(wrong);
        for epsilon in [0.0, -1e-5, f32::NAN, f32::INFINITY] {
            let mut wrong = model(17, true);
            wrong.graph.as_mut().unwrap().initializer[2].float_data = vec![epsilon];
            // NaN protobuf PartialEq is non-reflexive, so compare serialized bytes.
            let original = wrong.write_to_bytes().unwrap();
            assert_eq!(fuse_float32_layer_norm(&mut wrong).unwrap(), 0);
            assert_eq!(original, wrong.write_to_bytes().unwrap());
        }
    }

    #[test]
    fn immutable_raw_and_constant_nodes_and_overridable_scale_are_supported() {
        let mut transformed = model(18, true);
        let graph = transformed.graph.as_mut().unwrap();
        graph.input.push(value("scale", &[4]));
        for tensor in graph
            .initializer
            .iter_mut()
            .filter(|tensor| ["epsilon", "power", "axes"].contains(&tensor.name.as_str()))
        {
            if tensor.data_type == FLOAT {
                tensor.raw_data = tensor
                    .float_data
                    .drain(..)
                    .flat_map(f32::to_le_bytes)
                    .collect();
            } else {
                tensor.raw_data = tensor
                    .int64_data
                    .drain(..)
                    .flat_map(i64::to_le_bytes)
                    .collect();
            }
        }
        let constants = graph
            .initializer
            .drain(2..)
            .map(|tensor| {
                let mut constant = node("Constant", &[], &tensor.name);
                constant.attribute.push(AttributeProto {
                    name: "value".into(),
                    t: MessageField::some(tensor),
                    type_: EnumOrUnknown::new(AttributeType::TENSOR),
                    ..Default::default()
                });
                constant
            })
            .collect::<Vec<_>>();
        graph.node.splice(0..0, constants);
        let original = transformed.clone();
        assert_eq!(fuse_float32_layer_norm(&mut transformed).unwrap(), 1);
        let a = original.graph.as_ref().unwrap();
        let b = transformed.graph.as_ref().unwrap();
        assert_eq!(a.initializer, b.initializer);
        assert_eq!(a.input, b.input);
        assert_eq!(a.output, b.output);
        let fused = b
            .node
            .iter()
            .find(|node| node.op_type == "LayerNormalization")
            .unwrap();
        assert_eq!(fused.input, ["input", "scale"]);
    }

    #[test]
    fn infers_matmul_width_without_intermediate_metadata_and_adds_float_output_hint() {
        let mut transformed = model(17, true);
        let graph = transformed.graph.as_mut().unwrap();
        graph.output.retain(|value| value.name != "scaled");
        graph.initializer.push(float("matrix", &[4, 4], &[1.0; 16]));
        graph.node[0].input[0] = "projected".into();
        graph.node[1].input[0] = "projected".into();
        graph
            .node
            .insert(0, node("MatMul", &["input", "matrix"], "projected"));
        assert!(graph.value_info.is_empty());
        assert_eq!(fuse_float32_layer_norm(&mut transformed).unwrap(), 1);
        let graph = transformed.graph.as_ref().unwrap();
        assert!(
            graph
                .value_info
                .iter()
                .any(|info| info.name == "scaled" && dtype(info) == Some(FLOAT))
        );
        assert_eq!(fuse_float32_layer_norm(&mut transformed).unwrap(), 0);
    }

    fn unranked_model() -> ModelProto {
        let mut result = model(17, true);
        result.graph.as_mut().unwrap().input[0] = float_hint("input");
        result
    }

    fn use_normalization_input(graph: &mut GraphProto, name: &str) {
        graph
            .node
            .iter_mut()
            .filter(|node| node.output == ["mean"] || node.output == ["centered"])
            .for_each(|node| {
                node.input[0] = name.into();
            });
    }

    #[test]
    fn broadcast_proves_unranked_trailing_width_without_inventing_rank() {
        for op in ["Add", "Sub", "Mul", "Div", "Pow"] {
            let mut result = unranked_model();
            let graph = result.graph.as_mut().unwrap();
            use_normalization_input(graph, "features");
            graph
                .node
                .insert(0, node(op, &["input", "bias_alias"], "features"));
            graph
                .node
                .insert(0, node("Identity", &["bias"], "bias_alias"));
            let index = Index::new(graph).unwrap();
            let shapes = infer_shapes(graph, &index);
            assert!(!shapes.contains_key("input"));
            assert!(!shapes.contains_key("features"));
            let trailing = infer_trailing_dimensions(graph, &shapes);
            assert_eq!(trailing.get("features"), Some(&4));
            let original = result.clone();
            assert_eq!(fuse_float32_layer_norm(&mut result).unwrap(), 1);
            assert_eq!(
                result.graph.as_ref().unwrap().input,
                original.graph.as_ref().unwrap().input
            );
            assert_eq!(
                result.graph.as_ref().unwrap().output,
                original.graph.as_ref().unwrap().output
            );
        }
        // The Scale operand is never used to infer the normalization input.
        unchanged(unranked_model());
        let mut unit = unranked_model();
        unit.graph.as_mut().unwrap().input[0] = value("input", &[4, 1]);
        unchanged(unit);
        assert_eq!(broadcast_trailing(Some(4), Some(5)), None);
        assert_eq!(broadcast_trailing(Some(1), None), None);
        assert_eq!(broadcast_trailing(None, Some(1)), None);
        assert_eq!(broadcast_trailing(Some(4), None), Some(4));
        assert_eq!(broadcast_trailing(None, Some(4)), Some(4));
        let graph = GraphProto {
            input: vec![value("left", &[4]), value("right", &[5])],
            node: vec![node("Add", &["left", "right"], "inconsistent")],
            ..Default::default()
        };
        let index = Index::new(&graph).unwrap();
        let shapes = infer_shapes(&graph, &index);
        assert!(!infer_trailing_dimensions(&graph, &shapes).contains_key("inconsistent"));
    }

    #[test]
    fn matrix_rhs_and_unaries_prove_width_for_unranked_left_input() {
        for op in ["MatMul", "Gemm"] {
            for transpose in [false, true] {
                let mut result = unranked_model();
                let graph = result.graph.as_mut().unwrap();
                use_normalization_input(graph, "features");
                let dims = if op == "Gemm" && transpose {
                    [4, 7]
                } else {
                    [7, 4]
                };
                graph.initializer.push(float("matrix", &dims, &[1.0; 28]));
                let mut matrix_node = node(op, &["input", "matrix"], "projected");
                if op == "Gemm" && transpose {
                    matrix_node.attribute.push(integer_attribute("transB", 1));
                }
                graph
                    .node
                    .insert(0, node("Relu", &["projected"], "features"));
                graph.node.insert(0, matrix_node);
                let index = Index::new(graph).unwrap();
                let shapes = infer_shapes(graph, &index);
                assert!(!shapes.contains_key("projected"));
                assert!(!shapes.contains_key("features"));
                assert_eq!(
                    infer_trailing_dimensions(graph, &shapes).get("features"),
                    Some(&4)
                );
                assert_eq!(fuse_float32_layer_norm(&mut result).unwrap(), 1);
            }
        }
    }

    #[test]
    fn scale_identity_alias_keeps_runtime_name_and_original_override_contract() {
        let mut result = unranked_model();
        let graph = result.graph.as_mut().unwrap();
        graph.input[0] = value("input", &[4, 4]);
        graph.input.push(value("scale", &[4]));
        graph.node[7].input[1] = "runtime_scale".into();
        graph
            .node
            .insert(0, node("Identity", &["scale"], "first_scale_alias"));
        graph
            .node
            .insert(1, node("Identity", &["first_scale_alias"], "runtime_scale"));
        let original = result.clone();
        assert_eq!(fuse_float32_layer_norm(&mut result).unwrap(), 1);
        let fused = result
            .graph
            .as_ref()
            .unwrap()
            .node
            .iter()
            .find(|node| node.op_type == "LayerNormalization")
            .unwrap();
        assert_eq!(fused.input, ["input", "runtime_scale"]);
        assert_eq!(
            result.graph.as_ref().unwrap().node[..2],
            original.graph.as_ref().unwrap().node[..2]
        );
        assert_eq!(
            result.graph.as_ref().unwrap().initializer,
            original.graph.as_ref().unwrap().initializer
        );
        let mut missing = original.clone();
        missing.graph.as_mut().unwrap().input[1] = float_hint("scale");
        unchanged(missing);
        let mut extent = original.clone();
        extent.graph.as_mut().unwrap().input[1] = value("scale", &[1]);
        unchanged(extent);
        let mut attributed = original.clone();
        attributed.graph.as_mut().unwrap().node[0]
            .attribute
            .push(integer_attribute("unexpected", 1));
        unchanged(attributed);
        let mut cast = original.clone();
        cast.graph.as_mut().unwrap().node[0].op_type = "Cast".into();
        cast.graph.as_mut().unwrap().node[0]
            .attribute
            .push(integer_attribute("to", i64::from(FLOAT)));
        unchanged(cast);
        let mut custom = original;
        custom.graph.as_mut().unwrap().node[0].domain = "custom".into();
        unchanged(custom);
    }
}
