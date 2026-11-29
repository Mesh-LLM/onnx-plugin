//! Validated FP32 contrib skip normalization to standard Add + LayerNormalization.
//! Models, filenames and tasks never participate in matching. Unsupported
//! contracts are retained without mutation. Add order follows ORT v1.24.2.
use anyhow::Result;
use onnx_protobuf::{
    AttributeProto, GraphProto, ModelProto, NodeProto, ValueInfoProto,
    attribute_proto::AttributeType, tensor_shape_proto::dimension, type_proto,
};
use protobuf::EnumOrUnknown;
use std::collections::{BTreeMap, BTreeSet};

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
    epsilon: f32,
    beta: Option<String>,
    bias: Option<String>,
    residual: Option<String>,
}

/// Precision obligations produced by this compiler pass, never inferred from a
/// tensor spelling, prefix, model identity or an existing Add/normalization path.
#[derive(Clone, Debug, Default)]
pub(super) struct LoweringReport {
    pub lowered_nodes: usize,
    pub retained_values: BTreeSet<String>,
}

/// Preserve public IO and metadata while expanding only proven version-one FP32
/// skip normalization. Auxiliary mean/inverse-standard-deviation outputs remain
/// unsupported; residual output3 is exactly the final ordered addition result.
pub(super) fn lower_skip_layer_norm(model: &mut ModelProto) -> Result<LoweringReport> {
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
    // Use a real standard LayerNormalization schema, never an ORT extension at
    // older standard opsets. Never upgrade the original model's opset imports.
    if standard.len() != 1
        || !(17..=23).contains(&standard[0].version)
        || contrib.len() != 1
        || contrib[0].version != 1
        || !model.functions.is_empty()
        || !model.training_info.is_empty()
    {
        return Ok(LoweringReport::default());
    }
    let domain = standard[0].domain.clone();
    let Some(graph) = model.graph.as_mut() else {
        return Ok(LoweringReport::default());
    };
    if !graph.sparse_initializer.is_empty()
        || !graph.quantization_annotation.is_empty()
        || graph.node.iter().any(|n| {
            !n.overload.is_empty()
                || n.attribute
                    .iter()
                    .any(|a| a.g.is_some() || !a.graphs.is_empty())
        })
    {
        return Ok(LoweringReport::default());
    }
    let Some(tensors) = tensor_contracts(graph) else {
        return Ok(LoweringReport::default());
    };
    let mut names = Names::new(graph);
    let mut result = Vec::with_capacity(graph.node.len());
    let mut report = LoweringReport::default();
    for original in std::mem::take(&mut graph.node) {
        let Some(c) = contract(&original, &tensors) else {
            result.push(original);
            continue;
        };
        // All rejection checks precede mutation or name allocation. Generated
        // nodes only reference existing tensors; initializer bytes are untouched.
        let first = if c.bias.is_none() {
            c.residual.clone().unwrap_or_else(|| names.fresh("sum"))
        } else {
            names.fresh("sum")
        };
        report.retained_values.insert(first.clone());
        result.push(operation(
            "Add",
            vec![original.input[0].clone(), original.input[1].clone()],
            first.clone(),
            &domain,
            &mut names,
        ));
        let sum = if let Some(bias) = c.bias {
            let sum = c.residual.unwrap_or_else(|| names.fresh("sum"));
            report.retained_values.insert(sum.clone());
            result.push(operation(
                "Add",
                vec![first, bias],
                sum.clone(),
                &domain,
                &mut names,
            ));
            sum
        } else {
            first
        };
        let mut input = vec![sum, original.input[2].clone()];
        if let Some(beta) = c.beta {
            input.push(beta);
        }
        let mut norm = operation(
            "LayerNormalization",
            input,
            original.output[0].clone(),
            &domain,
            &mut names,
        );
        norm.attribute = vec![
            integer("axis", -1),
            AttributeProto {
                name: "epsilon".into(),
                f: c.epsilon,
                type_: EnumOrUnknown::new(AttributeType::FLOAT),
                ..Default::default()
            },
            integer("stash_type", 1),
        ];
        norm.name = original.name;
        norm.doc_string = original.doc_string;
        norm.metadata_props = original.metadata_props;
        result.push(norm);
        report.lowered_nodes += 1;
    }
    graph.node = result;
    Ok(report)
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
        || node.op_type != "SkipLayerNormalization"
        || !node.overload.is_empty()
        || !(3..=5).contains(&node.input.len())
        || node.input[..3].iter().any(String::is_empty)
        || node.output.first().is_none_or(String::is_empty)
    {
        return None;
    }
    let residual = match node.output.as_slice() {
        [_] => None,
        [y, mean, invstd, sum]
            if mean.is_empty() && invstd.is_empty() && !sum.is_empty() && y != sum =>
        {
            Some(sum.clone())
        }
        _ => return None,
    };
    // Do not guess the contrib default epsilon. A finite, strictly positive,
    // explicitly typed epsilon is the supported numerical contract for now.
    let [epsilon] = node.attribute.as_slice() else {
        return None;
    };
    if epsilon.name != "epsilon"
        || epsilon.type_.enum_value().ok() != Some(AttributeType::FLOAT)
        || !epsilon.ref_attr_name.is_empty()
        || !epsilon.f.is_finite()
        || epsilon.f <= 0.0
    {
        return None;
    }
    let x = tensors.get(&node.input[0])?;
    let skip = tensors.get(&node.input[1])?;
    if x.kind != 1 || x.dims.len() != 3 || x != skip {
        return None;
    }
    let Dim::Fixed(hidden) = x.dims[2] else {
        return None;
    };
    let vector = TensorContract {
        kind: 1,
        dims: vec![Dim::Fixed(hidden)],
    };
    if tensors.get(&node.input[2])? != &vector || tensors.get(&node.output[0])? != x {
        return None;
    }
    let beta = node.input.get(3).filter(|s| !s.is_empty()).cloned();
    let bias = node.input.get(4).filter(|s| !s.is_empty()).cloned();
    for name in beta.iter().chain(&bias) {
        if tensors.get(name)? != &vector {
            return None;
        }
    }
    if let Some(sum) = &residual
        && tensors.get(sum)? != x
    {
        return None;
    }
    Some(Contract {
        epsilon: epsilon.f,
        beta,
        bias,
        residual,
    })
}
fn integer(name: &str, value: i64) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        i: value,
        type_: EnumOrUnknown::new(AttributeType::INT),
        ..Default::default()
    }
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
        for n in &graph.node {
            used.insert(n.name.clone());
            used.extend(n.input.iter().chain(&n.output).cloned());
        }
        Self { used, next: 0 }
    }
    fn fresh(&mut self, kind: &str) -> String {
        loop {
            let name = format!("__mesh_ane_skip_ln_{kind}_{}", self.next);
            self.next += 1;
            if self.used.insert(name.clone()) {
                return name;
            }
        }
    }
}

#[cfg(test)]
mod tests;
