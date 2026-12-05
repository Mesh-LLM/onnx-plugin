//! Model-independent standard-ONNX operator decompositions.
use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use half::f16;
use onnx_protobuf::{
    GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto, attribute_proto::AttributeType,
    tensor_proto::DataLocation, tensor_shape_proto::dimension, type_proto,
};

const FLOAT: i32 = 1;
const INT32: i32 = 6;
const INT64: i32 = 7;
const BOOL: i32 = 9;
const FLOAT16: i32 = 10;

/// Core ML can return the wrong row for a valid negative Gather index. Convert
/// only statically bounded literals, keeping a private copy for each axis size.
pub(super) fn canonicalize_negative_gather_indices(model: &mut ModelProto) -> usize {
    if !model.functions.is_empty()
        || !model.training_info.is_empty()
        || !model.opset_import.iter().any(|entry| {
            (entry.domain.is_empty() || entry.domain == "ai.onnx") && entry.version >= 11
        })
    {
        return 0;
    }
    let Some(graph) = model.graph.as_mut() else {
        return 0;
    };
    if !graph.sparse_initializer.is_empty()
        || graph.node.iter().any(|node| {
            node.attribute
                .iter()
                .any(|attr| attr.g.is_some() || !attr.graphs.is_empty())
        })
    {
        return 0;
    }

    let public = graph
        .input
        .iter()
        .map(|value| value.name.as_str())
        .collect::<BTreeSet<_>>();
    let mut literals = graph
        .initializer
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect::<BTreeMap<_, _>>();
    let mut shape_aliases = BTreeMap::new();
    for node in &graph.node {
        if !standard(node) || !node.overload.is_empty() {
            continue;
        }
        if node.op_type == "Constant"
            && node.input.is_empty()
            && let [output] = node.output.as_slice()
            && let [attr] = node.attribute.as_slice()
            && attr.name == "value"
            && attr.type_.enum_value() == Ok(AttributeType::TENSOR)
            && let Some(tensor) = attr.t.as_ref()
        {
            literals.insert(output.as_str(), tensor);
        }
        if matches!(node.op_type.as_str(), "Cast" | "Identity")
            && let [input] = node.input.as_slice()
            && let [output] = node.output.as_slice()
        {
            shape_aliases.insert(output.as_str(), input.as_str());
        }
    }

    let mut names = Names::new(graph);
    let mut copies = BTreeMap::new();
    let mut initializers = Vec::new();
    let mut replacements = Vec::new();
    for (index, node) in graph.node.iter().enumerate() {
        if !standard(node)
            || !node.overload.is_empty()
            || node.op_type != "Gather"
            || node.output.len() != 1
        {
            continue;
        }
        let [data, indices] = node.input.as_slice() else {
            continue;
        };
        let axis = match node.attribute.as_slice() {
            [] => 0,
            [attr] if attr.name == "axis" && attr.type_.enum_value() == Ok(AttributeType::INT) => {
                attr.i
            }
            _ => continue,
        };
        if public.contains(indices.as_str()) {
            continue;
        }
        let Some(&literal) = literals.get(indices.as_str()) else {
            continue;
        };
        let Some(extent) = gather_axis_extent(graph, &literals, &shape_aliases, data, axis) else {
            continue;
        };
        let name = if let Some(name) = copies.get(&(indices.as_str(), extent)) {
            String::clone(name)
        } else {
            let Some(mut rewritten) = canonical_indices(literal, extent) else {
                continue;
            };
            let name = names.fresh("gather_indices");
            rewritten.name.clone_from(&name);
            copies.insert((indices.as_str(), extent), name.clone());
            initializers.push(rewritten);
            name
        };
        replacements.push((index, name));
    }
    for (index, name) in &replacements {
        graph.node[*index].input[1].clone_from(name);
    }
    graph.initializer.extend(initializers);
    replacements.len()
}

fn gather_axis_extent<'a>(
    graph: &GraphProto,
    literals: &BTreeMap<&str, &TensorProto>,
    shape_aliases: &BTreeMap<&str, &'a str>,
    mut data: &'a str,
    axis: i64,
) -> Option<i64> {
    for _ in 0..=shape_aliases.len() {
        if let Some(extent) = declared_axis_extent(graph, literals, data, axis) {
            return Some(extent);
        }
        data = shape_aliases.get(data)?;
    }
    None
}

fn declared_axis_extent(
    graph: &GraphProto,
    literals: &BTreeMap<&str, &TensorProto>,
    data: &str,
    axis: i64,
) -> Option<i64> {
    let relative_axis = |rank: usize| {
        let rank = i64::try_from(rank).ok()?;
        let axis = if axis < 0 {
            rank.checked_add(axis)?
        } else {
            axis
        };
        usize::try_from(axis).ok()
    };
    if let Some(info) = graph
        .input
        .iter()
        .chain(&graph.value_info)
        .find(|info| info.name == data)
    {
        let type_proto::Value::TensorType(tensor) = info.type_.as_ref()?.value.as_ref()? else {
            return None;
        };
        let dims = &tensor.shape.as_ref()?.dim;
        let dimension::Value::DimValue(extent) =
            dims.get(relative_axis(dims.len())?)?.value.as_ref()?
        else {
            return None;
        };
        return (*extent > 0).then_some(*extent);
    }
    let dims = &literals.get(data)?.dims;
    let extent = *dims.get(relative_axis(dims.len())?)?;
    (extent > 0).then_some(extent)
}

fn canonical_indices(tensor: &TensorProto, extent: i64) -> Option<TensorProto> {
    if tensor.segment.is_some()
        || !tensor.external_data.is_empty()
        || tensor.data_location.enum_value() != Ok(DataLocation::DEFAULT)
    {
        return None;
    }
    let count = tensor.dims.iter().try_fold(1_usize, |count, &dim| {
        count.checked_mul(usize::try_from(dim).ok()?)
    })?;
    let entries = match tensor.data_type {
        INT32 if !tensor.raw_data.is_empty() => tensor
            .raw_data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&bytes| i64::from(i32::from_le_bytes(bytes)))
            .collect::<Vec<_>>(),
        INT64 if !tensor.raw_data.is_empty() => tensor
            .raw_data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&bytes| i64::from_le_bytes(bytes))
            .collect::<Vec<_>>(),
        INT32 => tensor
            .int32_data
            .iter()
            .map(|&entry| i64::from(entry))
            .collect(),
        INT64 => tensor.int64_data.clone(),
        _ => return None,
    };
    let element_bytes = if tensor.data_type == INT32 { 4 } else { 8 };
    if entries.len() != count
        || (!tensor.raw_data.is_empty()
            && tensor.raw_data.len() != count.checked_mul(element_bytes)?)
        || !entries.iter().any(|&entry| entry < 0)
        || entries
            .iter()
            .any(|entry| !(-extent..extent).contains(entry))
    {
        return None;
    }
    let values = entries
        .into_iter()
        .map(|entry| if entry < 0 { entry + extent } else { entry });
    let mut result = TensorProto {
        dims: tensor.dims.clone(),
        data_type: tensor.data_type,
        ..Default::default()
    };
    if tensor.data_type == INT32 {
        result.int32_data = values
            .map(i32::try_from)
            .collect::<Result<Vec<_>, _>>()
            .ok()?;
    } else {
        result.int64_data = values.collect();
    }
    Some(result)
}

/// Replace flat standard-domain HardSwish (opset >=14) with arithmetic and Clip.
/// Unknown types, nonstandard operators and unsupported definitions remain
/// unchanged. Original public IO, output names and initializers are retained.
/// This function never reads or writes files and does not select a device.
pub(super) fn lower_hardswish(model: &mut ModelProto) -> Result<usize> {
    if !model.functions.is_empty() || !model.training_info.is_empty() {
        return Ok(0);
    }
    let versions = model
        .opset_import
        .iter()
        .filter(|entry| entry.domain.is_empty() || entry.domain == "ai.onnx")
        .map(|entry| entry.version)
        .collect::<Vec<_>>();
    if versions.is_empty() || versions.iter().any(|version| *version < 14) {
        return Ok(0);
    }
    let Some(graph) = model.graph.as_mut() else {
        return Ok(0);
    };
    let Some(types) = infer_types(graph) else {
        return Ok(0);
    };
    let mut names = Names::new(graph);
    let mut nodes = Vec::with_capacity(graph.node.len());
    let mut replaced = 0;
    for node in std::mem::take(&mut graph.node) {
        let kind = node
            .input
            .first()
            .and_then(|input| types.get(input))
            .copied();
        if !standard(&node)
            || node.op_type != "HardSwish"
            || !node.overload.is_empty()
            || !node.attribute.is_empty()
            || node.input.len() != 1
            || node.output.len() != 1
            || node.input[0].is_empty()
            || node.output[0].is_empty()
            || !matches!(kind, Some(FLOAT | FLOAT16))
        {
            nodes.push(node);
            continue;
        }
        let kind = kind.unwrap_or(FLOAT);
        let input = &node.input[0];
        let three = names.fresh("three");
        let zero = names.fresh("zero");
        let six = names.fresh("six");
        graph.initializer.extend([
            scalar(three.clone(), 3.0, kind),
            scalar(zero.clone(), 0.0, kind),
            scalar(six.clone(), 6.0, kind),
        ]);
        let added = names.fresh("added");
        let clipped = names.fresh("clipped");
        let gate = names.fresh("gate");
        nodes.push(operation(
            "Add",
            vec![input.clone(), three],
            added.clone(),
            &node.domain,
            &mut names,
        ));
        nodes.push(operation(
            "Clip",
            vec![added, zero, six.clone()],
            clipped.clone(),
            &node.domain,
            &mut names,
        ));
        // Divide the bounded gate BEFORE multiplying by x. x*Clip(x+3,0,6)/6
        // would overflow on large finite x, although HardSwish(x)=x there.
        nodes.push(operation(
            "Div",
            vec![clipped, six],
            gate.clone(),
            &node.domain,
            &mut names,
        ));
        let mut result = operation(
            "Mul",
            vec![input.clone(), gate],
            node.output[0].clone(),
            &node.domain,
            &mut names,
        );
        result.doc_string = node.doc_string;
        result.metadata_props = node.metadata_props;
        nodes.push(result);
        replaced += 1;
    }
    graph.node = nodes;
    Ok(replaced)
}

fn standard(node: &NodeProto) -> bool {
    node.domain.is_empty() || node.domain == "ai.onnx"
}

fn dtype(value: &ValueInfoProto) -> Option<i32> {
    match value.type_.as_ref()?.value.as_ref()? {
        type_proto::Value::TensorType(tensor) if tensor.elem_type > 0 => Some(tensor.elem_type),
        _ => None,
    }
}

fn record(types: &mut BTreeMap<String, i32>, name: &str, kind: i32) -> Option<()> {
    if name.is_empty() || kind <= 0 {
        return Some(());
    }
    if let Some(previous) = types.insert(name.to_owned(), kind)
        && previous != kind
    {
        return None;
    }
    Some(())
}

/// Small forward tensor-type propagation, not shape inference. Each listed
/// standard operator has an output type fixed by its schema. Never borrow those
/// semantics for an identically named custom-domain operator or guess FLOAT.
fn infer_types(graph: &GraphProto) -> Option<BTreeMap<String, i32>> {
    let mut types = BTreeMap::new();
    for value in graph
        .input
        .iter()
        .chain(&graph.output)
        .chain(&graph.value_info)
    {
        if let Some(kind) = dtype(value) {
            record(&mut types, &value.name, kind)?;
        }
    }
    for tensor in &graph.initializer {
        record(&mut types, &tensor.name, tensor.data_type)?;
    }
    for node in &graph.node {
        if !standard(node) || !node.overload.is_empty() {
            continue;
        }
        let input = |index| {
            node.input
                .get(index)
                .and_then(|name| types.get(name))
                .copied()
        };
        let first = match node.op_type.as_str() {
            "Cast" => node
                .attribute
                .iter()
                .find(|a| a.name == "to")
                .and_then(|a| i32::try_from(a.i).ok()),
            "CastLike" => input(1),
            "Constant" => node.attribute.iter().find_map(|a| match a.name.as_str() {
                "value" => a.t.as_ref().map(|tensor| tensor.data_type),
                "value_float" | "value_floats" => Some(FLOAT),
                "value_int" | "value_ints" => Some(INT64),
                "value_string" | "value_strings" => Some(8),
                _ => None,
            }),
            "ConstantOfShape" => Some(
                node.attribute
                    .iter()
                    .find_map(|a| a.t.as_ref())
                    .map_or(FLOAT, |tensor| tensor.data_type),
            ),
            "Shape" | "Size" | "ArgMax" | "ArgMin" | "NonZero" => Some(INT64),
            "Equal" | "Greater" | "GreaterOrEqual" | "Less" | "LessOrEqual" | "And" | "Or"
            | "Xor" | "Not" | "IsInf" | "IsNaN" => Some(BOOL),
            "Where" => input(1),
            "OneHot" => input(2),
            "DequantizeLinear" => input(1),
            "Abs"
            | "Add"
            | "AveragePool"
            | "BatchNormalization"
            | "Ceil"
            | "Clip"
            | "Compress"
            | "Concat"
            | "Conv"
            | "ConvTranspose"
            | "Cos"
            | "CumSum"
            | "Div"
            | "Dropout"
            | "Elu"
            | "Erf"
            | "Exp"
            | "Expand"
            | "Flatten"
            | "Floor"
            | "Gather"
            | "GatherElements"
            | "GatherND"
            | "Gelu"
            | "Gemm"
            | "GlobalAveragePool"
            | "GlobalMaxPool"
            | "HardSigmoid"
            | "HardSwish"
            | "Identity"
            | "InstanceNormalization"
            | "LayerNormalization"
            | "LeakyRelu"
            | "Log"
            | "LogSoftmax"
            | "MatMul"
            | "Max"
            | "MaxPool"
            | "Mean"
            | "Min"
            | "Mul"
            | "Neg"
            | "Pad"
            | "Pow"
            | "PRelu"
            | "Range"
            | "Reciprocal"
            | "ReduceL1"
            | "ReduceL2"
            | "ReduceLogSum"
            | "ReduceLogSumExp"
            | "ReduceMax"
            | "ReduceMean"
            | "ReduceMin"
            | "ReduceProd"
            | "ReduceSum"
            | "ReduceSumSquare"
            | "Relu"
            | "Reshape"
            | "Resize"
            | "Round"
            | "Selu"
            | "Sigmoid"
            | "Sign"
            | "Sin"
            | "Slice"
            | "Softmax"
            | "Softplus"
            | "Softsign"
            | "Split"
            | "Sqrt"
            | "Squeeze"
            | "Sub"
            | "Sum"
            | "Tanh"
            | "Tile"
            | "TopK"
            | "Transpose"
            | "Trilu"
            | "Unsqueeze" => input(0),
            _ => None,
        };
        let outputs = node
            .output
            .iter()
            .enumerate()
            .map(|(index, name)| {
                let kind = match (node.op_type.as_str(), index) {
                    ("TopK" | "MaxPool", 1) => Some(INT64),
                    ("Dropout", 1) => Some(BOOL),
                    ("LayerNormalization", 1 | 2) => node
                        .attribute
                        .iter()
                        .find(|a| a.name == "stash_type")
                        .map_or(Some(FLOAT), |a| i32::try_from(a.i).ok()),
                    (_, 0) | ("Split", _) => first,
                    _ => None,
                };
                (name.clone(), kind)
            })
            .collect::<Vec<_>>();
        for (name, kind) in outputs {
            if let Some(kind) = kind {
                record(&mut types, &name, kind)?;
            }
        }
    }
    Some(types)
}

fn scalar(name: String, value: f32, kind: i32) -> TensorProto {
    let mut tensor = TensorProto {
        name,
        data_type: kind,
        ..Default::default()
    };
    if kind == FLOAT16 {
        tensor.int32_data = vec![i32::from(f16::from_f32(value).to_bits())];
    } else {
        tensor.float_data = vec![value];
    }
    tensor
}

fn operation(
    op: &str,
    input: Vec<String>,
    output: String,
    domain: &str,
    names: &mut Names,
) -> NodeProto {
    NodeProto {
        name: names.fresh("node"),
        op_type: op.into(),
        domain: domain.into(),
        input,
        output: vec![output],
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
            let name = format!("__mesh_ane_normalize_{kind}_{}", self.next);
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
    use onnx_protobuf::{
        AttributeProto, Message, OperatorSetIdProto, TensorShapeProto, TypeProto,
        attribute_proto::AttributeType,
        tensor_shape_proto::{Dimension, dimension},
    };
    use protobuf::{EnumOrUnknown, MessageField};

    #[test]
    fn gather_keeps_the_original_literal_and_reuses_canonical_indices_by_extent() {
        let literal = TensorProto {
            name: "rows".into(),
            dims: vec![3],
            data_type: INT32,
            raw_data: [-1_i32, 0, -3]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect(),
            ..Default::default()
        };
        let mut model = ModelProto {
            opset_import: vec![OperatorSetIdProto {
                version: 17,
                ..Default::default()
            }],
            graph: MessageField::some(GraphProto {
                input: vec![value("x", FLOAT, 4), value("y", FLOAT, 6)],
                initializer: vec![literal.clone()],
                node: vec![
                    node("Gather", &["x", "rows"], "first"),
                    cast("x", "half_x", FLOAT16),
                    NodeProto {
                        attribute: vec![AttributeProto {
                            name: "axis".into(),
                            i: -1,
                            type_: EnumOrUnknown::new(AttributeType::INT),
                            ..Default::default()
                        }],
                        ..node("Gather", &["half_x", "rows"], "second")
                    },
                    node("Gather", &["y", "rows"], "third"),
                    node("Identity", &["rows"], "published_rows"),
                ],
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(canonicalize_negative_gather_indices(&mut model), 3);
        assert_eq!(canonicalize_negative_gather_indices(&mut model), 0);
        let graph = model.graph.as_ref().unwrap();
        assert_eq!(graph.initializer[0], literal);
        assert_eq!(graph.initializer[1].int32_data, [3, 0, 1]);
        assert_eq!(graph.initializer[2].int32_data, [5, 0, 3]);
        assert_eq!(graph.node[0].input[1], graph.node[2].input[1]);
        assert_ne!(graph.node[2].input[1], graph.node[3].input[1]);
        assert_eq!(graph.node[4].input[0], "rows");
    }

    #[test]
    fn gather_keeps_unknown_bounds_public_indices_and_out_of_range_errors() {
        let mut dynamic = value("dynamic", FLOAT, 4);
        let Some(type_proto::Value::TensorType(tensor)) =
            dynamic.type_.as_mut().unwrap().value.as_mut()
        else {
            unreachable!();
        };
        tensor.shape.as_mut().unwrap().dim[0].value =
            Some(dimension::Value::DimParam("width".into()));
        let rows = |name: &str, data: i64| TensorProto {
            name: name.into(),
            dims: vec![1],
            data_type: INT64,
            int64_data: vec![data],
            ..Default::default()
        };
        let mut model = ModelProto {
            opset_import: vec![OperatorSetIdProto {
                version: 17,
                ..Default::default()
            }],
            graph: MessageField::some(GraphProto {
                input: vec![
                    value("known", FLOAT, 4),
                    dynamic,
                    value("override", INT64, 1),
                ],
                initializer: vec![rows("override", -1), rows("valid", -4), rows("invalid", -5)],
                node: vec![
                    node("Gather", &["dynamic", "valid"], "unbound"),
                    node("Gather", &["known", "override"], "overridable"),
                    node("Gather", &["known", "invalid"], "invalid_output"),
                    node("Gather", &["known", "valid"], "valid_output"),
                ],
                ..Default::default()
            }),
            ..Default::default()
        };
        let unchanged = model.graph.node[..3].to_vec();
        assert_eq!(canonicalize_negative_gather_indices(&mut model), 1);
        assert_eq!(model.graph.node[..3], unchanged);
        assert_eq!(model.graph.initializer.last().unwrap().int64_data, [0]);
    }

    fn value(name: &str, kind: i32, count: usize) -> ValueInfoProto {
        ValueInfoProto {
            name: name.into(),
            type_: MessageField::some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: kind,
                    shape: MessageField::some(TensorShapeProto {
                        dim: vec![Dimension {
                            value: Some(dimension::Value::DimValue(count as i64)),
                            ..Default::default()
                        }],
                        ..Default::default()
                    }),
                    ..Default::default()
                })),
                ..Default::default()
            }),
            ..Default::default()
        }
    }
    fn node(op: &str, input: &[&str], output: &str) -> NodeProto {
        NodeProto {
            op_type: op.into(),
            input: input.iter().map(|s| (*s).into()).collect(),
            output: vec![output.into()],
            ..Default::default()
        }
    }
    fn cast(input: &str, output: &str, to: i32) -> NodeProto {
        NodeProto {
            attribute: vec![AttributeProto {
                name: "to".into(),
                i: i64::from(to),
                type_: EnumOrUnknown::new(AttributeType::INT),
                ..Default::default()
            }],
            ..node("Cast", &[input], output)
        }
    }
    fn model(kind: i32, count: usize) -> ModelProto {
        let nodes = if kind == FLOAT16 {
            vec![
                cast("values", "half_values", FLOAT16),
                node("HardSwish", &["half_values"], "half_activation"),
                cast("half_activation", "activation", FLOAT),
                node("Identity", &["values"], "echo"),
            ]
        } else {
            vec![
                node("HardSwish", &["values"], "activation"),
                node("Identity", &["values"], "echo"),
            ]
        };
        ModelProto {
            ir_version: 8,
            opset_import: vec![OperatorSetIdProto {
                version: 17,
                ..Default::default()
            }],
            graph: MessageField::some(GraphProto {
                input: vec![value("values", FLOAT, count)],
                output: vec![
                    value("activation", FLOAT, count),
                    value("echo", FLOAT, count),
                ],
                node: nodes,
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn cpu_equivalence_covers_boundaries_saturation_and_large_finite_values() {
        use ort::{session::builder::GraphOptimizationLevel, value::Tensor};
        for kind in [FLOAT, FLOAT16] {
            let limit = if kind == FLOAT16 { 65504.0 } else { f32::MAX };
            let inputs = vec![
                -limit, -100.0, -3.0001, -3.0, -2.9999, -1.5, -0.0, 0.0, 1.5, 2.9999, 3.0, 3.0001,
                100.0, limit,
            ];
            let original = model(kind, inputs.len());
            let mut transformed = original.clone();
            assert_eq!(lower_hardswish(&mut transformed).unwrap(), 1);
            assert_eq!(
                transformed.graph.as_ref().unwrap().input,
                original.graph.as_ref().unwrap().input
            );
            assert_eq!(
                transformed.graph.as_ref().unwrap().output,
                original.graph.as_ref().unwrap().output
            );
            assert!(
                !transformed
                    .graph
                    .as_ref()
                    .unwrap()
                    .node
                    .iter()
                    .any(|n| n.op_type == "HardSwish")
            );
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
            let expected = reference.run(ort::inputs!["values" => Tensor::from_array(([inputs.len()], inputs.clone())).unwrap()]).unwrap();
            let actual = candidate.run(ort::inputs!["values" => Tensor::from_array(([inputs.len()], inputs.clone())).unwrap()]).unwrap();
            let (_, expected) = expected["activation"].try_extract_tensor::<f32>().unwrap();
            let (_, observed) = actual["activation"].try_extract_tensor::<f32>().unwrap();
            let (_, echo) = actual["echo"].try_extract_tensor::<f32>().unwrap();
            assert_eq!(echo, inputs);
            let tolerance = if kind == FLOAT16 { 0.004 } else { 0.000002 };
            for (&expected, &observed) in expected.iter().zip(observed) {
                assert!(
                    expected.is_finite() && observed.is_finite(),
                    "finite saturation input overflowed: {expected} vs {observed}"
                );
                assert!(
                    (expected - observed).abs() <= tolerance * expected.abs().max(1.0),
                    "{expected} vs {observed}"
                );
            }
            assert_eq!(observed.last(), Some(&limit));
        }
    }

    #[test]
    fn collision_safe_names_and_half_scalars_preserve_original_values() {
        let mut m = model(FLOAT16, 2);
        let collision = scalar("__mesh_ane_normalize_three_0".into(), 41.0, FLOAT);
        m.graph
            .as_mut()
            .unwrap()
            .initializer
            .push(collision.clone());
        assert_eq!(lower_hardswish(&mut m).unwrap(), 1);
        let g = m.graph.as_ref().unwrap();
        assert_eq!(g.initializer[0], collision);
        assert_eq!(g.initializer.len(), 4);
        assert!(
            g.initializer[1..].iter().all(|t| t.data_type == FLOAT16
                && t.float_data.is_empty()
                && t.int32_data.len() == 1)
        );
        let bits = g.initializer[1..]
            .iter()
            .map(|t| t.int32_data[0] as u16)
            .collect::<BTreeSet<_>>();
        assert_eq!(
            bits,
            [0.0, 3.0, 6.0]
                .map(|v| f16::from_f32(v).to_bits())
                .into_iter()
                .collect()
        );
        let names = g
            .initializer
            .iter()
            .map(|t| t.name.clone())
            .chain(g.node.iter().flat_map(|n| n.output.clone()))
            .collect::<Vec<_>>();
        assert_eq!(names.len(), names.iter().collect::<BTreeSet<_>>().len());
    }

    #[test]
    fn unknown_custom_types_custom_hardswish_and_old_opsets_are_untouched() {
        let mut m = model(FLOAT, 2);
        m.graph.as_mut().unwrap().node[0].domain = "example.custom".into();
        let original = m.clone();
        assert_eq!(lower_hardswish(&mut m).unwrap(), 0);
        assert_eq!(m, original);
        let mut m = model(FLOAT, 2);
        let mut producer = node("Conv", &["values"], "unknown");
        producer.domain = "example.custom".into();
        m.graph.as_mut().unwrap().node.insert(0, producer);
        m.graph.as_mut().unwrap().node[1].input[0] = "unknown".into();
        let original = m.clone();
        assert_eq!(lower_hardswish(&mut m).unwrap(), 0);
        assert_eq!(m, original);
        let mut m = model(FLOAT, 2);
        m.opset_import[0].version = 13;
        let original = m.clone();
        assert_eq!(lower_hardswish(&mut m).unwrap(), 0);
        assert_eq!(m, original);
    }

    #[test]
    fn inferred_conv_and_cast_types_lower_without_intermediate_metadata() {
        let mut m = model(FLOAT16, 2);
        m.graph
            .as_mut()
            .unwrap()
            .node
            .insert(0, node("Conv", &["values", "kernel"], "conv_features"));
        m.graph.as_mut().unwrap().node[1].input[0] = "conv_features".into();
        m.graph.as_mut().unwrap().initializer.push(TensorProto {
            name: "kernel".into(),
            data_type: FLOAT,
            dims: vec![1],
            float_data: vec![1.0],
            ..Default::default()
        });
        assert!(m.graph.as_ref().unwrap().value_info.is_empty());
        assert_eq!(lower_hardswish(&mut m).unwrap(), 1);
        assert!(
            m.graph
                .as_ref()
                .unwrap()
                .initializer
                .iter()
                .skip(1)
                .all(|t| t.data_type == FLOAT16)
        );
    }
}
