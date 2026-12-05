//! Prepare a fixed-shape candidate for prefix-bounded binary masked attention.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result, ensure};
use half::f16;
use onnx_protobuf::{
    AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, TypeProto, ValueInfoProto,
    attribute_proto::AttributeType, tensor_shape_proto::dimension, type_proto,
};
use ort::{
    session::builder::GraphOptimizationLevel,
    value::{TensorElementType, ValueType},
};
use protobuf::{EnumOrUnknown, Message, MessageField};
use serde::{Deserialize, Serialize};

const FLOAT: i32 = 1;
const INT64: i32 = 7;
const HALF: i32 = 10;
/// Keeps the ONNX exporter's FP16 epsilon representable until the native rewrite.
pub const EXPORT_SCALE: f32 = 256.0;

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub struct PrefixGuard {
    pub input: String,
    pub batch: usize,
    pub width: usize,
    pub prefix: usize,
}

impl PrefixGuard {
    pub fn matches(&self, shape: &[i64], values: &[i64]) -> bool {
        if shape.len() != 2
            || usize::try_from(shape[0]).ok() != Some(self.batch)
            || usize::try_from(shape[1]).ok() != Some(self.width)
            || self.batch == 0
            || self.prefix == 0
            || self.prefix > self.width
            || self.batch.checked_mul(self.width) != Some(values.len())
        {
            return false;
        }
        values.chunks_exact(self.width).all(|row| {
            let (prefix, tail) = row.split_at(self.prefix);
            prefix.contains(&1)
                && prefix.iter().all(|&value| value == 0 || value == 1)
                && tail.iter().all(|&value| value == 0)
        })
    }
}

#[derive(Serialize)]
pub struct Manifest {
    pub guard: PrefixGuard,
    pub epsilons: BTreeMap<String, f32>,
    pub attention_sites: usize,
}

pub struct Candidate {
    pub onnx: Vec<u8>,
    pub manifest: Manifest,
}

#[derive(Clone)]
struct Attention {
    at: usize,
    mask: String,
    bias: String,
    query: String,
    key: Projection,
    value: Projection,
    scale: NodeProto,
}

#[derive(Clone)]
struct Projection {
    output: String,
    perm: [i64; 4],
    input: String,
    weight: String,
    bias: String,
}

struct Normalization {
    at: usize,
    following_bias: Option<usize>,
    source: String,
    output: String,
    gamma: Vec<f16>,
    beta: Option<Vec<f16>>,
    epsilon: f32,
}

struct GraphIndex<'a> {
    graph: &'a GraphProto,
    producers: BTreeMap<&'a str, usize>,
    consumers: BTreeMap<&'a str, Vec<usize>>,
    initializers: BTreeMap<&'a str, &'a TensorProto>,
    inputs: BTreeSet<&'a str>,
    outputs: BTreeSet<&'a str>,
}

impl<'a> GraphIndex<'a> {
    fn new(graph: &'a GraphProto) -> Option<Self> {
        let inputs: BTreeSet<_> = graph.input.iter().map(|v| v.name.as_str()).collect();
        let outputs: BTreeSet<_> = graph.output.iter().map(|v| v.name.as_str()).collect();
        let mut producers = BTreeMap::new();
        let mut consumers: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for (slot, node) in graph.node.iter().enumerate() {
            if !node.domain.is_empty() && node.domain != "ai.onnx" {
                return None;
            }
            for name in node.output.iter().filter(|s| !s.is_empty()) {
                if producers.insert(name.as_str(), slot).is_some() {
                    return None;
                }
            }
            for name in node.input.iter().filter(|s| !s.is_empty()) {
                consumers.entry(name.as_str()).or_default().push(slot);
            }
        }
        let initializers = graph
            .initializer
            .iter()
            .filter(|v| !inputs.contains(v.name.as_str()))
            .map(|v| (v.name.as_str(), v))
            .collect();
        Some(Self {
            graph,
            producers,
            consumers,
            initializers,
            inputs,
            outputs,
        })
    }

    fn node(&self, name: &str, op: &str) -> Option<&'a NodeProto> {
        let node = &self.graph.node[*self.producers.get(name)?];
        (node.op_type == op && node.output.len() == 1).then_some(node)
    }

    fn cast(&self, name: &str, to: i32) -> Option<&'a str> {
        let node = self.node(name, "Cast")?;
        (integer(node, "to") == Some(to.into()) && node.input.len() == 1)
            .then(|| node.input[0].as_str())
    }

    fn constant(&self, name: &str) -> Option<&'a TensorProto> {
        self.initializers.get(name).copied().or_else(|| {
            if self.inputs.contains(name) {
                return None;
            }
            self.node(name, "Constant")?
                .attribute
                .iter()
                .find(|a| a.name == "value")?
                .t
                .as_ref()
        })
    }

    fn scalar(&self, name: &str) -> Option<f32> {
        if let Some(src) = self.cast(name, HALF) {
            return Some(f16::from_f32(float_scalar(self.constant(src)?)?).to_f32());
        }
        float_scalar(self.constant(name)?)
    }

    fn mask(&self, bias: &str) -> Option<&'a str> {
        let multiply = self.node(bias, "Mul")?;
        let [a, b] = multiply.input.as_slice() else {
            return None;
        };
        let scaled = if self.scalar(a) == Some(-f32::MAX) {
            b
        } else if self.scalar(b) == Some(-f32::MAX) {
            a
        } else {
            return None;
        };
        let sub = self.node(self.cast(scaled, FLOAT)?, "Sub")?;
        let [one, cast_mask] = sub.input.as_slice() else {
            return None;
        };
        if self.scalar(one) != Some(1.0) {
            return None;
        }
        let expanded = self.cast(self.cast(cast_mask, HALF)?, FLOAT)?;
        let outer = self.unsqueeze(expanded, 2)?;
        let name = self.unsqueeze(outer, 1)?;
        let value = self.graph.input.iter().find(|v| v.name == name)?;
        let ty = value.type_.as_ref()?.tensor_type();
        (ty.elem_type == INT64 && ty.shape.as_ref()?.dim.len() == 2).then_some(name)
    }

    fn unsqueeze(&self, name: &str, axis: i64) -> Option<&'a str> {
        let node = self.node(name, "Unsqueeze")?;
        match node.input.as_slice() {
            [data] if integers(node, "axes") == Some(&[axis]) => Some(data),
            [data, axes] if int_scalar(self.constant(axes)?) == Some(axis) => Some(data),
            _ => None,
        }
    }

    fn projection(&self, transpose: &str, sequence_axis: usize) -> Option<Projection> {
        let node = self.node(transpose, "Transpose")?;
        let perm: [i64; 4] = integers(node, "perm")?.try_into().ok()?;
        if perm[sequence_axis] != 1
            || perm.iter().copied().collect::<BTreeSet<_>>() != BTreeSet::from([0, 1, 2, 3])
        {
            return None;
        }
        let reshape = self.node(node.input.first()?, "Reshape")?;
        let add = self.node(reshape.input.first()?, "Add")?;
        let [a, b] = add.input.as_slice() else {
            return None;
        };
        let (projection, bias) = if self.initializers.contains_key(a.as_str()) {
            (b, a)
        } else {
            (a, b)
        };
        let matmul = self.node(projection, "MatMul")?;
        let [input, weight] = matmul.input.as_slice() else {
            return None;
        };
        let w = self.initializers.get(weight.as_str())?;
        let h = self.initializers.get(bias.as_str())?;
        let [columns, rows] = w.dims.as_slice() else {
            return None;
        };
        if *columns <= 0
            || *rows <= 0
            || h.dims != [*rows]
            || w.data_type != HALF
            || h.data_type != HALF
        {
            return None;
        }
        Some(Projection {
            output: transpose.into(),
            perm,
            input: input.clone(),
            weight: weight.clone(),
            bias: bias.clone(),
        })
    }

    fn attention(&self, at: usize, node: &NodeProto) -> Option<Attention> {
        if node.op_type != "MatMul" || node.output.len() != 1 {
            return None;
        }
        let [p, v] = node.input.as_slice() else {
            return None;
        };
        let softmax = self.node(p, "Softmax")?;
        if !matches!(integer(softmax, "axis"), Some(-1 | 3)) {
            return None;
        }
        let addition = self.node(softmax.input.first()?, "Add")?;
        let [a, b] = addition.input.as_slice() else {
            return None;
        };
        let (bias, score, mask) = if let Some(mask) = self.mask(a) {
            (a, b, mask)
        } else {
            (b, a, self.mask(b)?)
        };
        let scored = self.cast(score, FLOAT)?;
        let scale = &self.graph.node[*self.producers.get(scored)?];
        if !matches!(scale.op_type.as_str(), "Div" | "Mul") {
            return None;
        }
        let [dot, factor] = scale.input.as_slice() else {
            return None;
        };
        if !self
            .scalar(factor)
            .is_some_and(|v| v.is_finite() && v > 0.0)
        {
            return None;
        }
        let product = self.node(dot, "MatMul")?;
        let [q, k] = product.input.as_slice() else {
            return None;
        };
        Some(Attention {
            at,
            mask: mask.into(),
            bias: bias.clone(),
            query: q.clone(),
            key: self.projection(k, 3)?,
            value: self.projection(self.cast(v, FLOAT)?, 2)?,
            scale: scale.clone(),
        })
    }

    fn normalization(&self, at: usize, node: &NodeProto) -> Option<Normalization> {
        match (
            node.op_type.as_str(),
            node.input.len(),
            node.output.len(),
            integer(node, "axis"),
            integer(node, "stash_type"),
        ) {
            ("LayerNormalization", 2 | 3, 1, None | Some(-1 | 2), None | Some(1)) => (),
            _ => return None,
        }
        let epsilon = node
            .attribute
            .iter()
            .find(|a| {
                a.name == "epsilon" && a.type_.enum_value().ok() == Some(AttributeType::FLOAT)
            })
            .map(|a| a.f)
            .unwrap_or(1e-5);
        if !epsilon.is_finite()
            || epsilon <= 0.0
            || !f16::from_f32(epsilon * EXPORT_SCALE * EXPORT_SCALE).is_finite()
            || f16::from_f32(epsilon * EXPORT_SCALE * EXPORT_SCALE) == f16::ZERO
        {
            return None;
        }
        let source = self.cast(&node.input[0], FLOAT)?;
        let gamma = half_parameter(self.initializers.get(node.input[1].as_str())?)?;
        let mut output = node.output[0].clone();
        let mut following_bias = None;
        let mut beta = if node.input.len() == 3 && !node.input[2].is_empty() {
            Some(half_parameter(
                self.initializers.get(node.input[2].as_str())?,
            )?)
        } else {
            None
        };
        if beta.is_none()
            && !self.outputs.contains(output.as_str())
            && let Some([user]) = self.consumers.get(output.as_str()).map(Vec::as_slice)
        {
            let add = &self.graph.node[*user];
            if add.op_type == "Add"
                && add.output.len() == 1
                && let [a, b] = add.input.as_slice()
                && let Some(param) = self
                    .initializers
                    .get(if *a == output { b.as_str() } else { a.as_str() })
                    .and_then(|v| half_parameter(v))
                && param.len() == gamma.len()
            {
                following_bias = Some(*user);
                output = add.output[0].clone();
                beta = Some(param);
            }
        }
        if beta.as_ref().is_some_and(|v| v.len() != gamma.len()) {
            return None;
        }
        Some(Normalization {
            at,
            following_bias,
            source: source.into(),
            output,
            gamma,
            beta,
            epsilon,
        })
    }
}

fn integer(node: &NodeProto, name: &str) -> Option<i64> {
    node.attribute
        .iter()
        .find(|a| a.name == name && a.type_.enum_value().ok() == Some(AttributeType::INT))
        .map(|a| a.i)
}

fn integers<'a>(node: &'a NodeProto, name: &str) -> Option<&'a [i64]> {
    node.attribute
        .iter()
        .find(|a| a.name == name && a.type_.enum_value().ok() == Some(AttributeType::INTS))
        .map(|a| a.ints.as_slice())
}

fn float_scalar(t: &TensorProto) -> Option<f32> {
    if !t.dims.iter().all(|&v| v == 1) {
        return None;
    }
    match (t.data_type, t.raw_data.as_slice()) {
        (FLOAT, [a, b, c, d]) => Some(f32::from_le_bytes([*a, *b, *c, *d])),
        (FLOAT, []) => match t.float_data.as_slice() {
            [v] => Some(*v),
            _ => None,
        },
        (HALF, [a, b]) => Some(f16::from_bits(u16::from_le_bytes([*a, *b])).to_f32()),
        (HALF, []) => match t.int32_data.as_slice() {
            [v] => Some(f16::from_bits(u16::try_from(*v).ok()?).to_f32()),
            _ => None,
        },
        _ => None,
    }
}

fn int_scalar(t: &TensorProto) -> Option<i64> {
    if t.data_type != INT64 || !t.dims.iter().all(|&v| v == 1) {
        return None;
    }
    if t.raw_data.is_empty() {
        return match t.int64_data.as_slice() {
            [v] => Some(*v),
            _ => None,
        };
    }
    Some(i64::from_le_bytes(t.raw_data.as_slice().try_into().ok()?))
}

fn half_parameter(t: &TensorProto) -> Option<Vec<f16>> {
    let [count] = t.dims.as_slice() else {
        return None;
    };
    let len = usize::try_from(*count).ok()?;
    if t.data_type != FLOAT || len == 0 {
        return None;
    }
    let result = if t.raw_data.is_empty() && t.float_data.len() == len {
        t.float_data
            .iter()
            .copied()
            .map(f16::from_f32)
            .collect::<Vec<_>>()
    } else if len.checked_mul(4) == Some(t.raw_data.len()) {
        t.raw_data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f16::from_f32(f32::from_le_bytes(*v)))
            .collect()
    } else {
        return None;
    };
    result.iter().all(|v| v.is_finite()).then_some(result)
}

/// Produce a private ONNX candidate and its dispatch contract. This artifact is
/// for provider export. Its scaled normalization is replaced in MLProgram
/// before any request can use this candidate.
pub fn prepare(
    source: &[u8],
    input_shapes: &BTreeMap<String, Vec<i64>>,
    input_values: &BTreeMap<String, Vec<i64>>,
) -> Result<Option<Candidate>> {
    let mut model = ModelProto::parse_from_bytes(source)?;
    let assessment = super::safety::assess(&model);
    if !assessment.retry_safe
        || !assessment.outputs_checkable
        || !model.functions.is_empty()
        || !model.training_info.is_empty()
        || !model.opset_import.iter().any(|v| {
            (v.domain.is_empty() || v.domain == "ai.onnx") && (11..=23).contains(&v.version)
        })
    {
        return Ok(None);
    }
    let Some(graph) = model.graph.as_mut() else {
        return Ok(None);
    };
    if !graph.sparse_initializer.is_empty() || !graph.quantization_annotation.is_empty() {
        return Ok(None);
    }
    if !bind_inputs(graph, input_shapes) {
        return Ok(None);
    }
    let Some(index) = GraphIndex::new(graph) else {
        return Ok(None);
    };
    let attention: Vec<_> = graph
        .node
        .iter()
        .enumerate()
        .filter_map(|(i, n)| index.attention(i, n))
        .collect();
    let normalizations: Vec<_> = graph
        .node
        .iter()
        .enumerate()
        .filter_map(|(i, n)| index.normalization(i, n))
        .collect();
    // This is one whole-region candidate. Leave mixed or unsupported
    // normalizations to the existing backend rather than changing their route.
    if attention.is_empty()
        || normalizations.is_empty()
        || normalizations.len()
            != graph
                .node
                .iter()
                .filter(|n| n.op_type == "LayerNormalization")
                .count()
    {
        return Ok(None);
    }
    let mask = &attention[0].mask;
    if attention.iter().any(|a| &a.mask != mask) {
        return Ok(None);
    }
    let Some(guard) = input_shapes
        .get(mask)
        .zip(input_values.get(mask))
        .and_then(|(shape, values)| prefix_guard(mask, shape, values))
    else {
        return Ok(None);
    };
    let shapes = probe(&model, &attention, &normalizations)?;
    let graph = model
        .graph
        .as_mut()
        .context("compact attention graph is missing")?;
    let Some((rewritten, epsilons)) = rewrite(graph, &attention, &normalizations, &shapes, &guard)
    else {
        return Ok(None);
    };
    ensure!(
        rewritten == attention.len(),
        "incomplete compact attention rewrite"
    );
    let artifact = model.write_to_bytes()?;
    Ok(Some(Candidate {
        onnx: artifact,
        manifest: Manifest {
            guard,
            epsilons,
            attention_sites: rewritten,
        },
    }))
}

pub(super) fn prefix_guard(mask: &str, shape: &[i64], values: &[i64]) -> Option<PrefixGuard> {
    let [batch, width] = shape else {
        return None;
    };
    let (batch, width) = (usize::try_from(*batch).ok()?, usize::try_from(*width).ok()?);
    if width == 0 || batch.checked_mul(width)? != values.len() {
        return None;
    }
    let last = values
        .chunks_exact(width)
        .filter_map(|row| row.iter().rposition(|&v| v == 1))
        .max()?;
    let prefix = last.checked_add(1)?.checked_next_multiple_of(8)?.min(width);
    let guard = PrefixGuard {
        input: mask.into(),
        batch,
        width,
        prefix,
    };
    (prefix < width && guard.matches(shape, values)).then_some(guard)
}

fn bind_inputs(graph: &mut GraphProto, shapes: &BTreeMap<String, Vec<i64>>) -> bool {
    if graph.input.len() != shapes.len() {
        return false;
    }
    for input in &mut graph.input {
        let Some(expected) = shapes.get(&input.name) else {
            return false;
        };
        let Some(ty) = input.type_.as_mut().and_then(|v| match v.value.as_mut() {
            Some(type_proto::Value::TensorType(t)) => Some(t),
            _ => None,
        }) else {
            return false;
        };
        let Some(shape) = ty.shape.as_mut() else {
            return false;
        };
        if shape.dim.len() != expected.len() {
            return false;
        }
        for (at, &size) in shape.dim.iter_mut().zip(expected) {
            if size <= 0
                || matches!(at.value, Some(dimension::Value::DimValue(value)) if value!=size)
            {
                return false;
            }
            at.value = Some(dimension::Value::DimValue(size));
        }
    }
    true
}

type Shapes = BTreeMap<String, (TensorElementType, Vec<i64>)>;

fn probe(model: &ModelProto, attention: &[Attention], norms: &[Normalization]) -> Result<Shapes> {
    let mut requested = BTreeMap::new();
    for attn in attention {
        requested.insert(attn.bias.as_str(), FLOAT);
        for name in [
            &attn.query,
            &attn.key.output,
            &attn.value.output,
            &attn.key.input,
            &attn.value.input,
        ] {
            requested.insert(name.as_str(), HALF);
        }
    }
    for n in norms {
        requested.insert(&n.source, HALF);
    }
    let mut probe = model.clone();
    let graph = probe
        .graph
        .as_mut()
        .context("no graph for compact attention metadata")?;
    let outputs: BTreeSet<_> = graph.output.iter().map(|v| v.name.clone()).collect();
    graph.output.extend(
        requested
            .into_iter()
            .filter(|(name, _)| !outputs.contains(*name))
            .map(|(name, dtype)| ValueInfoProto {
                name: name.into(),
                type_: MessageField::some(TypeProto {
                    value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                        elem_type: dtype,
                        ..Default::default()
                    })),
                    ..Default::default()
                }),
                ..Default::default()
            }),
    );
    let metadata = super::cpu_session_builder()?
        .with_optimization_level(GraphOptimizationLevel::Level1)
        .map_err(ort::Error::<()>::from)?
        .with_intra_threads(1)
        .map_err(ort::Error::<()>::from)?
        .commit_from_memory(&probe.write_to_bytes()?)
        .context("infer concrete compact attention dimensions")?;
    Ok(metadata
        .outputs()
        .iter()
        .filter_map(|v| {
            let ValueType::Tensor { ty, shape, .. } = v.dtype() else {
                return None;
            };
            shape
                .iter()
                .all(|&d| d > 0)
                .then(|| (v.name().to_owned(), (*ty, shape.to_vec())))
        })
        .collect())
}

struct Emit {
    names: BTreeSet<String>,
    initials: Vec<TensorProto>,
    next: usize,
}

impl Emit {
    fn new(graph: &GraphProto) -> Self {
        let names = graph
            .node
            .iter()
            .flat_map(|n| n.input.iter().chain(&n.output))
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
        Self {
            names,
            initials: Vec::new(),
            next: 0,
        }
    }

    fn fresh(&mut self) -> String {
        loop {
            let name = format!("__mesh_compact_{}", self.next);
            self.next += 1;
            if self.names.insert(name.clone()) {
                return name;
            }
        }
    }

    fn ints(&mut self, data: Vec<i64>) -> String {
        let name = self.fresh();
        self.initials.push(TensorProto {
            name: name.clone(),
            dims: vec![data.len() as i64],
            int64_data: data,
            data_type: INT64,
            ..Default::default()
        });
        name
    }

    fn half(&mut self, dims: Vec<i64>, data: impl IntoIterator<Item = f16>) -> String {
        let name = self.fresh();
        self.initials.push(TensorProto {
            name: name.clone(),
            dims,
            data_type: HALF,
            raw_data: data
                .into_iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect(),
            ..Default::default()
        });
        name
    }

    fn node(
        &mut self,
        sequence: &mut Vec<NodeProto>,
        kind: &str,
        inputs: Vec<String>,
        attrs: Vec<AttributeProto>,
    ) -> String {
        let output = self.fresh();
        sequence.push(NodeProto {
            op_type: kind.into(),
            input: inputs,
            output: vec![output.clone()],
            attribute: attrs,
            ..Default::default()
        });
        output
    }

    fn slice(&mut self, seq: &mut Vec<NodeProto>, from: &str, axis: i64, limit: i64) -> String {
        let args = vec![
            from.into(),
            self.ints(vec![0]),
            self.ints(vec![limit]),
            self.ints(vec![axis]),
        ];
        self.node(seq, "Slice", args, vec![])
    }

    fn projected_prefix(
        &mut self,
        seq: &mut Vec<NodeProto>,
        projection: &Projection,
        shape: &[i64],
        limit: i64,
    ) -> String {
        let mut layout = vec![0; 4];
        for (at, dim) in projection.perm.into_iter().enumerate() {
            layout[dim as usize] = shape[at];
        }
        layout[1] = limit;
        let a = self.slice(seq, &projection.input, 1, limit);
        let b = self.node(seq, "MatMul", vec![a, projection.weight.clone()], vec![]);
        let c = self.node(seq, "Add", vec![b, projection.bias.clone()], vec![]);
        let dims = self.ints(layout);
        let d = self.node(seq, "Reshape", vec![c, dims], vec![]);
        self.node(
            seq,
            "Transpose",
            vec![d],
            vec![AttributeProto {
                name: "perm".into(),
                type_: EnumOrUnknown::new(AttributeType::INTS),
                ints: projection.perm.into(),
                ..Default::default()
            }],
        )
    }
}

fn attr(name: &str, value: i64) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        i: value,
        type_: EnumOrUnknown::new(AttributeType::INT),
        ..Default::default()
    }
}

fn half_shape<'a>(shapes: &'a Shapes, name: &str) -> Option<&'a [i64]> {
    let (ty, shape) = shapes.get(name)?;
    (*ty == TensorElementType::Float16).then_some(shape.as_slice())
}

fn rewrite(
    graph: &mut GraphProto,
    attention: &[Attention],
    norms: &[Normalization],
    shapes: &Shapes,
    guard: &PrefixGuard,
) -> Option<(usize, BTreeMap<String, f32>)> {
    let width = i64::try_from(guard.width).ok()?;
    let batch = i64::try_from(guard.batch).ok()?;
    let limit = i64::try_from(guard.prefix).ok()?;
    let mut emit = Emit::new(graph);
    let mut epsilons = BTreeMap::new();
    let mut replacements = BTreeMap::new();
    for a in attention {
        let [b, h, q, d] = half_shape(shapes, &a.query)? else {
            return None;
        };
        let kt = half_shape(shapes, &a.key.output)?;
        let v = half_shape(shapes, &a.value.output)?;
        if *b != batch
            || *q != width
            || kt != [*b, *h, *d, width]
            || v != [*b, *h, width, *d]
            || shapes.get(&a.bias)? != &(TensorElementType::Float32, vec![batch, 1, 1, width])
        {
            return None;
        }
        for projection in [&a.key, &a.value] {
            let [bp, tp, in_width] = half_shape(shapes, &projection.input)? else {
                return None;
            };
            let weight = graph
                .initializer
                .iter()
                .find(|w| w.name == projection.weight)?;
            if (*bp, *tp) != (batch, width) || weight.dims != [*in_width, h.checked_mul(*d)?] {
                return None;
            }
        }
        let mut seq = Vec::new();
        let key = emit.projected_prefix(&mut seq, &a.key, kt, limit);
        let value = emit.projected_prefix(&mut seq, &a.value, v, limit);
        let mask = emit.slice(&mut seq, &a.bias, 3, limit);
        let mask = emit.node(&mut seq, "Cast", vec![mask], vec![attr("to", HALF.into())]);
        let dots = emit.node(&mut seq, "MatMul", vec![a.query.clone(), key], vec![]);
        let score = emit.node(
            &mut seq,
            &a.scale.op_type,
            vec![dots, a.scale.input[1].clone()],
            vec![],
        );
        let shifted = emit.node(&mut seq, "Add", vec![score, mask], vec![]);
        let probs = emit.node(&mut seq, "Softmax", vec![shifted], vec![attr("axis", -1)]);
        let context = emit.node(&mut seq, "MatMul", vec![probs, value], vec![]);
        seq.push(NodeProto {
            op_type: "Cast".into(),
            input: vec![context],
            output: graph.node[a.at].output.clone(),
            attribute: vec![attr("to", FLOAT.into())],
            ..Default::default()
        });
        if replacements.insert(a.at, seq).is_some() {
            return None;
        }
    }
    for n in norms {
        let [b, t, h] = half_shape(shapes, &n.source)? else {
            return None;
        };
        if (*b, *t) != (batch, width) || usize::try_from(*h).ok() != Some(n.gamma.len()) {
            return None;
        }
        let tokens = usize::try_from(*t).ok()?;
        let mut seq = Vec::new();
        let scale = emit.half(vec![], [f16::from_f32(EXPORT_SCALE)]);
        let input = emit.node(&mut seq, "Mul", vec![n.source.clone(), scale], vec![]);
        let shape4 = emit.ints(vec![0, 0, 1, -1]);
        let reshaped = emit.node(&mut seq, "Reshape", vec![input, shape4], vec![]);
        let gamma = emit.half(vec![*t], std::iter::repeat_n(f16::ONE, tokens));
        let beta = emit.half(vec![*t], std::iter::repeat_n(f16::ZERO, tokens));
        let normalized = emit.node(
            &mut seq,
            "InstanceNormalization",
            vec![reshaped, gamma, beta],
            vec![AttributeProto {
                name: "epsilon".into(),
                type_: EnumOrUnknown::new(AttributeType::FLOAT),
                f: n.epsilon * EXPORT_SCALE * EXPORT_SCALE,
                ..Default::default()
            }],
        );
        epsilons.insert(normalized.clone(), n.epsilon);
        let shape3 = emit.ints(vec![0, 0, -1]);
        let activation = emit.node(&mut seq, "Reshape", vec![normalized, shape3], vec![]);
        let gamma = emit.half(vec![*h], n.gamma.iter().copied());
        let mut output = emit.node(&mut seq, "Mul", vec![activation, gamma], vec![]);
        if let Some(bias) = &n.beta {
            let beta = emit.half(vec![*h], bias.iter().copied());
            output = emit.node(&mut seq, "Add", vec![output, beta], vec![]);
        }
        seq.push(NodeProto {
            op_type: "Cast".into(),
            input: vec![output],
            output: vec![n.output.clone()],
            attribute: vec![attr("to", FLOAT.into())],
            ..Default::default()
        });
        if replacements.insert(n.at, seq).is_some() {
            return None;
        }
        if let Some(which) = n.following_bias
            && replacements.insert(which, Vec::new()).is_some()
        {
            return None;
        }
    }
    let mut live: BTreeSet<_> = graph.output.iter().map(|v| v.name.clone()).collect();
    let mut kept = Vec::new();
    for (pos, original) in std::mem::take(&mut graph.node)
        .into_iter()
        .enumerate()
        .rev()
    {
        for n in replacements
            .remove(&pos)
            .unwrap_or_else(|| vec![original])
            .into_iter()
            .rev()
        {
            if n.output.iter().any(|v| live.contains(v)) {
                live.extend(n.input.iter().cloned());
                kept.push(n);
            }
        }
    }
    kept.reverse();
    graph.node = kept;
    let inputs: BTreeSet<_> = graph.input.iter().map(|v| v.name.as_str()).collect();
    graph.initializer.extend(emit.initials);
    graph
        .initializer
        .retain(|v| live.contains(&v.name) || inputs.contains(v.name.as_str()));
    graph.value_info.retain(|v| live.contains(&v.name));
    Some((attention.len(), epsilons))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guarded_prefix_requires_binary_nonempty_rows_and_no_active_tail() {
        let shape = [2, 16];
        let mut values = vec![0; 32];
        values[2] = 1;
        values[16] = 1;
        values[23] = 1;
        let guard = prefix_guard("mask", &shape, &values).unwrap();
        assert_eq!(guard.prefix, 8);
        assert!(guard.matches(&shape, &values));
        assert!(!guard.matches(&[1, 32], &values));
        assert!(!guard.matches(&shape, &values[..31]));
        values[2] = 0;
        assert!(!guard.matches(&shape, &values));
        values[2] = 2;
        assert!(!guard.matches(&shape, &values));
        values[2] = 1;
        values[8] = 1;
        assert!(!guard.matches(&shape, &values));
    }
}
