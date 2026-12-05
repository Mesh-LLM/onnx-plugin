//! Conservative, model-independent decomposition of the ORT contrib MHA contract.
//!
//! Only FP32 rank-three separate Q/K/V, equal positive hidden widths, optional
//! rank-one QKV projection bias, and one output are accepted. Masks, caches,
//! causal attention, local functions, subgraphs and unknown contracts are retained.
use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use onnx_protobuf::{
    AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto,
    attribute_proto::AttributeType, tensor_shape_proto::dimension, type_proto,
};
use protobuf::EnumOrUnknown;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Dim {
    Fixed(i64),
    Symbol(String),
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct TensorContract {
    kind: i32,
    dims: Vec<Dim>,
}
struct Contract {
    heads: i64,
    hidden: i64,
    scale: f32,
    bias: Option<String>,
}

/// Lower only a validated version-one operator; unsupported nodes are byte-for-
/// byte unchanged. No files, runtime sessions, model names or device state are used.
pub(super) fn lower_multi_head_attention(model: &mut ModelProto) -> Result<usize> {
    let standard = model
        .opset_import
        .iter()
        .filter(|o| o.domain.is_empty() || o.domain == "ai.onnx")
        .collect::<Vec<_>>();
    let contrib = model
        .opset_import
        .iter()
        .filter(|o| o.domain == "com.microsoft")
        .collect::<Vec<_>>();
    // Softmax-13 reduces only the named axis. Reshape/Split use tensor inputs.
    if standard.len() != 1
        || !(13..=23).contains(&standard[0].version)
        || contrib.len() != 1
        || contrib[0].version != 1
        || !model.functions.is_empty()
        || !model.training_info.is_empty()
    {
        return Ok(0);
    }
    let standard_domain = standard[0].domain.clone();
    let Some(graph) = model.graph.as_mut() else {
        return Ok(0);
    };
    if !graph.sparse_initializer.is_empty()
        || graph.node.iter().any(|n| {
            !n.overload.is_empty()
                || n.attribute
                    .iter()
                    .any(|a| a.g.is_some() || !a.graphs.is_empty())
        })
    {
        return Ok(0);
    }
    let Some(tensors) = tensor_contracts(graph) else {
        return Ok(0);
    };
    let mut names = Names::new(graph);
    let mut result = Vec::with_capacity(graph.node.len());
    let mut count = 0;
    for original in std::mem::take(&mut graph.node) {
        let Some(contract) = contract(&original, &tensors) else {
            result.push(original);
            continue;
        };
        // All rejection checks precede this commit point. Builder operations
        // cannot fail and never modify an original tensor, name or public IO.
        let mut builder = Builder {
            names: &mut names,
            domain: &standard_domain,
            nodes: &mut result,
            initializers: &mut graph.initializer,
        };
        expand(&original, contract, &mut builder);
        count += 1;
    }
    graph.node = result;
    Ok(count)
}

fn tensor_contract(value: &ValueInfoProto) -> Option<TensorContract> {
    let type_proto::Value::TensorType(tensor) = value.type_.as_ref()?.value.as_ref()? else {
        return None;
    };
    let dims = tensor
        .shape
        .as_ref()?
        .dim
        .iter()
        .map(|d| match &d.value {
            Some(dimension::Value::DimValue(n)) if *n > 0 => Some(Dim::Fixed(*n)),
            Some(dimension::Value::DimParam(s)) if !s.is_empty() => Some(Dim::Symbol(s.clone())),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    Some(TensorContract {
        kind: tensor.elem_type,
        dims,
    })
}
fn tensor_contracts(graph: &GraphProto) -> Option<BTreeMap<String, TensorContract>> {
    let mut result = BTreeMap::new();
    let mut incomplete = BTreeSet::new();
    for v in graph
        .input
        .iter()
        .chain(&graph.output)
        .chain(&graph.value_info)
    {
        // A named but incomplete declaration cannot prove a contract. Conflicting
        // complete declarations invalidate this pass, rather than choosing one.
        if let Some(contract) = tensor_contract(v) {
            record(&mut result, &v.name, contract)?;
        } else {
            incomplete.insert(v.name.clone());
        }
    }
    for t in &graph.initializer {
        if t.dims.iter().any(|d| *d <= 0) {
            continue;
        }
        record(
            &mut result,
            &t.name,
            TensorContract {
                kind: t.data_type,
                dims: t.dims.iter().copied().map(Dim::Fixed).collect(),
            },
        )?;
    }
    for name in incomplete {
        result.remove(&name);
    }
    Some(result)
}
fn record(
    map: &mut BTreeMap<String, TensorContract>,
    name: &str,
    value: TensorContract,
) -> Option<()> {
    if name.is_empty() {
        return None;
    }
    if let Some(old) = map.insert(name.into(), value.clone())
        && old != value
    {
        return None;
    }
    Some(())
}
fn contract(node: &NodeProto, tensors: &BTreeMap<String, TensorContract>) -> Option<Contract> {
    if node.domain != "com.microsoft"
        || node.op_type != "MultiHeadAttention"
        || !node.overload.is_empty()
        || node.input.len() < 3
        || node.input.len() > 10
        || node.input[..3].iter().any(String::is_empty)
        || node.input.iter().skip(4).any(|s| !s.is_empty())
        || node.output.len() != 1
        || node.output[0].is_empty()
    {
        return None;
    }
    let mut seen = BTreeSet::new();
    let mut heads = None;
    let mut scale = None;
    for attr in &node.attribute {
        if !seen.insert(&attr.name) || !attr.ref_attr_name.is_empty() {
            return None;
        }
        match attr.name.as_str() {
            "num_heads"
                if attr.type_.enum_value().ok() == Some(AttributeType::INT) && attr.i > 0 =>
            {
                heads = Some(attr.i)
            }
            // Zero has implementation-dependent sentinel handling; conservatively
            // keep it fused. Explicit negative/NaN/Inf scales are also retained.
            "scale"
                if attr.type_.enum_value().ok() == Some(AttributeType::FLOAT)
                    && attr.f.is_finite()
                    && attr.f > 0.0 =>
            {
                scale = Some(attr.f)
            }
            "unidirectional"
                if attr.type_.enum_value().ok() == Some(AttributeType::INT) && attr.i == 0 => {}
            // Irrelevant only because all masks and attention bias are absent.
            "mask_filter_value"
                if attr.type_.enum_value().ok() == Some(AttributeType::FLOAT)
                    && attr.f.is_finite() => {}
            _ => return None,
        }
    }
    let heads = heads?;
    let q = tensors.get(&node.input[0])?;
    let k = tensors.get(&node.input[1])?;
    let v = tensors.get(&node.input[2])?;
    if q.kind != 1
        || k.kind != 1
        || v.kind != 1
        || q.dims.len() != 3
        || k.dims.len() != 3
        || v.dims.len() != 3
        || q.dims[0] != k.dims[0]
        || k.dims != v.dims
        || q.dims[2] != k.dims[2]
    {
        return None;
    }
    let Dim::Fixed(hidden) = q.dims[2] else {
        return None;
    };
    if hidden % heads != 0 {
        return None;
    }
    let scale = scale.unwrap_or_else(|| 1.0 / ((hidden / heads) as f32).sqrt());
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    if let Some(output) = tensors.get(&node.output[0])
        && output != q
    {
        return None;
    }
    let bias = node.input.get(3).filter(|s| !s.is_empty()).cloned();
    if let Some(name) = &bias {
        let bias = tensors.get(name)?;
        let length = hidden.checked_mul(3)?;
        if bias.kind != 1 || bias.dims != [Dim::Fixed(length)] {
            return None;
        }
    }
    Some(Contract {
        heads,
        hidden,
        scale,
        bias,
    })
}

struct Builder<'a> {
    names: &'a mut Names,
    domain: &'a str,
    nodes: &'a mut Vec<NodeProto>,
    initializers: &'a mut Vec<TensorProto>,
}
impl Builder<'_> {
    fn ints(&mut self, values: &[i64]) -> String {
        let name = self.names.fresh("shape");
        self.initializers.push(TensorProto {
            name: name.clone(),
            data_type: 7,
            dims: vec![values.len() as i64],
            int64_data: values.to_vec(),
            ..Default::default()
        });
        name
    }
    fn op(
        &mut self,
        op: &str,
        inputs: Vec<String>,
        outputs: Vec<String>,
        attrs: Vec<AttributeProto>,
    ) {
        self.nodes.push(NodeProto {
            name: self.names.fresh("node"),
            domain: self.domain.into(),
            op_type: op.into(),
            input: inputs,
            output: outputs,
            attribute: attrs,
            ..Default::default()
        });
    }
    fn unary(&mut self, op: &str, input: String, attrs: Vec<AttributeProto>) -> String {
        let output = self.names.fresh("value");
        self.op(op, vec![input], vec![output.clone()], attrs);
        output
    }
    fn binary(&mut self, op: &str, a: String, b: String) -> String {
        let output = self.names.fresh("value");
        self.op(op, vec![a, b], vec![output.clone()], vec![]);
        output
    }
}
fn int(name: &str, value: i64) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        i: value,
        type_: EnumOrUnknown::new(AttributeType::INT),
        ..Default::default()
    }
}
fn permutation(values: &[i64]) -> Vec<AttributeProto> {
    vec![AttributeProto {
        name: "perm".into(),
        ints: values.into(),
        type_: EnumOrUnknown::new(AttributeType::INTS),
        ..Default::default()
    }]
}
fn expand(original: &NodeProto, c: Contract, b: &mut Builder<'_>) {
    let mut inputs = original.input[..3].to_vec();
    if let Some(bias) = c.bias {
        let split = b.ints(&[c.hidden; 3]);
        let outputs = (0..3).map(|_| b.names.fresh("bias")).collect::<Vec<_>>();
        b.op(
            "Split",
            vec![bias, split],
            outputs.clone(),
            vec![int("axis", 0)],
        );
        for (input, bias) in inputs.iter_mut().zip(outputs) {
            *input = b.binary("Add", input.clone(), bias);
        }
    }
    let shape = b.ints(&[0, 0, c.heads, c.hidden / c.heads]);
    let mut reshaped = inputs
        .into_iter()
        .map(|input| b.binary("Reshape", input, shape.clone()))
        .collect::<Vec<_>>();
    let q = b.unary("Transpose", reshaped.remove(0), permutation(&[0, 2, 1, 3]));
    let k = b.unary("Transpose", reshaped.remove(0), permutation(&[0, 2, 3, 1]));
    let v = b.unary("Transpose", reshaped.remove(0), permutation(&[0, 2, 1, 3]));
    let scores = b.binary("MatMul", q, k);
    let scale = b.names.fresh("scale");
    b.initializers.push(TensorProto {
        name: scale.clone(),
        data_type: 1,
        float_data: vec![c.scale],
        ..Default::default()
    });
    let scores = b.binary("Mul", scores, scale);
    let probabilities = b.unary("Softmax", scores, vec![int("axis", -1)]);
    let context = b.binary("MatMul", probabilities, v);
    let context = b.unary("Transpose", context, permutation(&[0, 2, 1, 3]));
    let shape = b.ints(&[0, 0, c.hidden]);
    b.op(
        "Reshape",
        vec![context, shape],
        original.output.clone(),
        vec![],
    );
    if let Some(last) = b.nodes.last_mut() {
        last.doc_string = original.doc_string.clone();
        last.metadata_props = original.metadata_props.clone();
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
        for n in &graph.node {
            used.insert(n.name.clone());
            used.extend(n.input.iter().chain(&n.output).cloned());
        }
        Self { used, next: 0 }
    }
    fn fresh(&mut self, kind: &str) -> String {
        loop {
            let name = format!("__mesh_ane_mha_{kind}_{}", self.next);
            self.next += 1;
            if self.used.insert(name.clone()) {
                return name;
            }
        }
    }
}

#[cfg(test)]
mod tests;
