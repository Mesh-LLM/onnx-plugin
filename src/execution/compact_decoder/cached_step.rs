//! Specialize a one-token decoder to fixed-capacity, request-local KV storage.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result, ensure};
use onnx_protobuf::{
    GraphProto, ModelProto, NodeProto, TensorShapeProto, ValueInfoProto,
    tensor_shape_proto::{Dimension, dimension},
    type_proto,
};
use protobuf::{Message, MessageField};
use serde::Serialize;

use super::{LOG_MULTIPLICITY, standard};

const PREFIX: &str = "__mesh_cache_step_";
pub const LOGICAL_SHAPE: &str = "__mesh_cache_step_logical_shape";
pub const UPDATE_MASK: &str = "__mesh_cache_step_update_mask";
pub const CAUSAL_BIAS: &str = "__mesh_cache_step_causal_bias";

pub mod body;
pub mod packed;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
pub struct Bank<'a> {
    pub input: &'a str,
    pub output: &'a str,
}

pub struct Spec<'a> {
    pub token: &'a str,
    pub logits: &'a str,
    pub self_attention: &'a [(Bank<'a>, Bank<'a>)],
    pub cross_attention: &'a [(&'a str, &'a str)],
    pub encoder_width: usize,
    pub capacity: usize,
}

#[derive(Serialize)]
pub struct Manifest {
    pub cache_shape: [usize; 4],
    pub banks: BTreeMap<String, String>,
    pub attention_sites: usize,
}

pub struct Candidate {
    pub onnx: Vec<u8>,
    pub manifest: Manifest,
}

/// The result consumes a single token. At the current sequence length the caller
/// enables one write slot, supplies the logical cache shape, and masks all later slots.
pub fn prepare(weighted: &[u8], spec: &Spec<'_>) -> Result<Candidate> {
    ensure!(
        spec.capacity > 0 && spec.encoder_width > 0 && !spec.self_attention.is_empty(),
        "invalid bounded decoder dimensions"
    );
    let mut model =
        ModelProto::parse_from_bytes(weighted).context("parse weighted cached decoder")?;
    ensure!(
        model.functions.is_empty()
            && model.training_info.is_empty()
            && model
                .opset_import
                .iter()
                .any(|op| (op.domain.is_empty() || op.domain == "ai.onnx") && op.version >= 13),
        "unsupported cached decoder graph"
    );
    let root = model.graph.take().context("missing cached decoder graph")?;
    let (graph, manifest) = lower(root, spec)?;
    model.graph = MessageField::some(graph);
    Ok(Candidate {
        onnx: model.write_to_bytes()?,
        manifest,
    })
}

fn lower(mut root: GraphProto, spec: &Spec<'_>) -> Result<(GraphProto, Manifest)> {
    let [selector] = root.node.as_mut_slice() else {
        anyhow::bail!("expected one decoder branch selector")
    };
    ensure!(
        selector.op_type == "If" && standard(selector) && selector.input.len() == 1,
        "expected a standard cached decoder branch"
    );
    let mut graph = selector
        .attribute
        .iter_mut()
        .find(|attr| attr.name == "then_branch")
        .and_then(|attr| attr.g.take())
        .context("missing cached decoder branch")?;
    ensure!(
        graph.input.is_empty()
            && graph.output.len() == selector.output.len()
            && graph.sparse_initializer.is_empty()
            && root.sparse_initializer.is_empty()
            && graph.quantization_annotation.is_empty()
            && root.quantization_annotation.is_empty()
            && graph.node.iter().all(standard),
        "unsupported cached branch layout"
    );

    let mut banks = BTreeMap::new();
    let mut requested = BTreeSet::from([spec.logits]);
    for &(key, value) in spec.self_attention {
        for bank in [key, value] {
            ensure!(
                banks.insert(bank.input, bank.output).is_none() && requested.insert(bank.output),
                "duplicate self-attention cache binding"
            );
        }
    }
    let mut branch_outputs = BTreeMap::new();
    for (port, outer) in graph.output.iter().zip(&selector.output) {
        ensure!(
            branch_outputs
                .insert(port.name.as_str(), outer.as_str())
                .is_none(),
            "duplicate cached branch output"
        );
    }
    ensure!(
        graph
            .output
            .iter()
            .all(|output| !requested.contains(output.name.as_str())
                || branch_outputs.get(output.name.as_str()) == Some(&output.name.as_str())),
        "cached branch aliases a requested output"
    );
    let mut input_shapes = BTreeMap::new();
    let mut root_inputs: BTreeMap<_, _> = root
        .input
        .into_iter()
        .map(|value| (value.name.clone(), value))
        .collect();
    let mut token = root_inputs
        .remove(spec.token)
        .context("missing cached token input")?;
    fix_port(&mut token, 7, &[1, 1])?;
    let mut bias = root_inputs
        .remove(LOG_MULTIPLICITY)
        .context("missing compact cross-attention bias")?;
    fix_port(&mut bias, 1, &[1, 1, spec.encoder_width])?;
    let mut inputs = vec![token, bias];
    let mut cache_shape = None;
    for name in banks.keys().copied() {
        let mut info = root_inputs
            .remove(name)
            .context("missing self-attention cache input")?;
        let dims = cache_geometry(&info, spec.capacity)?;
        ensure!(
            *cache_shape.get_or_insert(dims) == dims,
            "different self-attention cache geometries"
        );
        fix_port(&mut info, 1, &dims)?;
        input_shapes.insert(name, dims);
        inputs.push(info);
    }
    for &(key, value) in spec.cross_attention {
        for name in [key, value] {
            let mut info = root_inputs
                .remove(name)
                .context("missing cross-attention cache input")?;
            let dims = cache_geometry(&info, spec.encoder_width)?;
            fix_port(&mut info, 1, &dims)?;
            input_shapes.insert(name, dims);
            inputs.push(info);
        }
        ensure!(
            input_shapes[key] == input_shapes[value],
            "different cross-attention key and value geometries"
        );
    }
    let cache_shape = cache_shape.context("missing self-attention cache shape")?;
    let mut outputs = Vec::new();
    for mut port in std::mem::take(&mut graph.output) {
        if port.name == spec.logits {
            let [_, _, vocabulary] = tensor_dims(&port)? else {
                anyhow::bail!("expected rank-three decoder logits");
            };
            let vocab = fixed_dim(vocabulary).context("missing vocabulary size")?;
            fix_port(&mut port, 1, &[1, 1, vocab])?;
            outputs.push(port);
        } else if requested.contains(port.name.as_str()) {
            fix_port(&mut port, 1, &cache_shape)?;
            outputs.push(port);
        }
    }
    ensure!(
        outputs.len() == requested.len(),
        "missing cached decoder outputs"
    );
    graph.initializer.extend(root.initializer);
    graph.value_info.clear();
    let index = Index::new(&graph.node, &graph.initializer)?;
    let live = index.live(&requested);
    let mut positions = 0;
    let mut writers = BTreeSet::new();
    let mut attention = BTreeSet::new();
    let mut nodes = Vec::new();
    for (at, node) in graph
        .node
        .iter()
        .enumerate()
        .filter(|(at, _)| live.contains(at))
    {
        let accesses: Vec<_> = node
            .input
            .iter()
            .filter(|name| banks.contains_key(name.as_str()))
            .collect();
        let mut rewritten = node.clone();
        if !accesses.is_empty() {
            let [bank] = accesses.as_slice() else {
                anyhow::bail!("operation reads multiple growing caches")
            };
            let [output] = node.output.as_slice() else {
                anyhow::bail!("unsupported cache operation output")
            };
            ensure!(
                node.input.first() == Some(bank),
                "unexpected cache input position"
            );
            match node.op_type.as_str() {
                "Concat" => {
                    let [_, projected] = node.input.as_slice() else {
                        anyhow::bail!("expected one cache row append")
                    };
                    ensure!(
                        axis(node) == Some(2)
                            && banks[bank.as_str()] == output
                            && index
                                .node(projected)
                                .is_some_and(|row| transpose(row, &[0, 2, 1, 3]))
                            && writers.insert(bank.as_str()),
                        "invalid cache append"
                    );
                    rewritten.op_type = "Where".into();
                    rewritten.input = vec![UPDATE_MASK.into(), projected.clone(), (*bank).clone()];
                    rewritten.attribute.clear();
                }
                "Shape" => {
                    ensure!(
                        node.input.len() == 1
                            && node.attribute.is_empty()
                            && index.only_sequence_extent(output),
                        "cache shape has non-position consumers"
                    );
                    positions += 1;
                    rewritten.op_type = "Identity".into();
                    rewritten.input = vec![LOGICAL_SHAPE.into()];
                }
                _ => anyhow::bail!("unsupported direct cache access"),
            }
        }
        if let Some((key, value)) = index.self_attention(node, &banks) {
            ensure!(
                spec.self_attention
                    .iter()
                    .any(|(k, v)| k.input == key && v.input == value)
                    && attention.insert((key, value)),
                "unmatched or duplicate self-attention cache pair"
            );
            let name = format!("{PREFIX}score_{at}");
            let previous = std::mem::replace(&mut rewritten.input[0], name.clone());
            nodes.push(NodeProto {
                op_type: "Add".into(),
                input: vec![previous, CAUSAL_BIAS.into()],
                output: vec![name],
                ..Default::default()
            });
        }
        nodes.push(rewritten);
    }
    ensure!(
        positions > 0
            && writers.len() == banks.len()
            && attention.len() == spec.self_attention.len(),
        "incomplete fixed-capacity decoder rewrite"
    );
    let attention_sites = attention.len();
    let added = [
        fixed_port(LOGICAL_SHAPE, 7, &[4])?,
        fixed_port(UPDATE_MASK, 9, &[1, 1, spec.capacity, 1])?,
        fixed_port(CAUSAL_BIAS, 1, &[1, 1, spec.capacity])?,
    ];
    inputs.extend(added);
    let consumed: BTreeSet<_> = nodes
        .iter()
        .flat_map(|node| node.input.iter().map(String::as_str))
        .filter(|name| !name.is_empty())
        .collect();
    let produced: BTreeSet<_> = nodes
        .iter()
        .flat_map(|node| node.output.iter().map(String::as_str))
        .collect();
    graph.initializer.retain(|tensor| {
        consumed.contains(tensor.name.as_str()) || requested.contains(tensor.name.as_str())
    });
    let defined: BTreeSet<_> = inputs
        .iter()
        .map(|port| port.name.as_str())
        .chain(graph.initializer.iter().map(|tensor| tensor.name.as_str()))
        .chain(produced)
        .collect();
    ensure!(
        consumed.is_subset(&defined)
            && inputs
                .iter()
                .all(|port| consumed.contains(port.name.as_str())),
        "unexpected private decoder boundary"
    );

    graph.input = inputs;
    graph.output = outputs;
    graph.node = nodes;
    let banks = banks
        .into_iter()
        .map(|(name, output)| (name.into(), output.into()))
        .collect();
    Ok((
        graph,
        Manifest {
            cache_shape,
            banks,
            attention_sites,
        },
    ))
}

struct Index<'a> {
    nodes: &'a [NodeProto],
    producers: BTreeMap<&'a str, usize>,
    users: BTreeMap<&'a str, Vec<usize>>,
}

impl<'a> Index<'a> {
    fn new(nodes: &'a [NodeProto], weights: &[onnx_protobuf::TensorProto]) -> Result<Self> {
        let mut producers = BTreeMap::new();
        let mut users = BTreeMap::<_, Vec<_>>::new();
        let mut constants = BTreeSet::new();
        for weight in weights {
            ensure!(
                constants.insert(weight.name.as_str())
                    && !weight.name.starts_with(PREFIX)
                    && weight.data_location.value() == 0
                    && weight.external_data.is_empty()
                    && weight.segment.is_none(),
                "cached decoder requires embedded unique weights"
            );
        }
        for (at, node) in nodes.iter().enumerate() {
            ensure!(
                node.attribute.iter().all(|attr| {
                    attr.g.is_none()
                        && attr.graphs.is_empty()
                        && attr.t.as_ref().is_none_or(|t| {
                            t.data_location.value() == 0 && t.external_data.is_empty()
                        })
                }),
                "unsupported cached decoder graph attribute"
            );
            for output in &node.output {
                ensure!(
                    !output.is_empty()
                        && !output.starts_with(PREFIX)
                        && !constants.contains(output.as_str())
                        && producers.insert(output.as_str(), at).is_none(),
                    "duplicate or reserved cached decoder output"
                );
            }
            for input in &node.input {
                ensure!(
                    !input.starts_with(PREFIX),
                    "reserved cached decoder input name"
                );
                users.entry(input.as_str()).or_default().push(at);
            }
        }
        Ok(Self {
            nodes,
            producers,
            users,
        })
    }

    fn node(&self, output: &str) -> Option<&'a NodeProto> {
        self.producers.get(output).map(|&at| &self.nodes[at])
    }

    fn live(&self, outputs: &BTreeSet<&str>) -> BTreeSet<usize> {
        let mut work: Vec<_> = outputs.iter().copied().collect();
        let mut seen = BTreeSet::new();
        while let Some(value) = work.pop() {
            if let Some(&at) = self.producers.get(value)
                && seen.insert(at)
            {
                work.extend(self.nodes[at].input.iter().map(String::as_str));
            }
        }
        seen
    }

    fn only_sequence_extent(&self, shape: &str) -> bool {
        self.users.get(shape).is_some_and(|users| {
            !users.is_empty()
                && users.iter().all(|&at| {
                    let gather = &self.nodes[at];
                    let [data, index] = gather.input.as_slice() else {
                        return false;
                    };
                    gather.op_type == "Gather"
                        && data == shape
                        && axis(gather).unwrap_or(0) == 0
                        && self.node(index).is_some_and(sequence_index)
                })
        })
    }

    fn self_attention(
        &self,
        node: &'a NodeProto,
        banks: &BTreeMap<&str, &str>,
    ) -> Option<(&'a str, &'a str)> {
        if node.op_type != "Softmax" || !matches!(axis(node), Some(-1 | 2)) {
            return None;
        }
        let [scores] = node.input.as_slice() else {
            return None;
        };
        let [probability] = node.output.as_slice() else {
            return None;
        };
        let dot = self.node(scores)?;
        let [context] = self.users.get(probability.as_str())?.as_slice() else {
            return None;
        };
        let context = &self.nodes[*context];
        let [_, k] = dot.input.as_slice() else {
            return None;
        };
        let [used, v] = context.input.as_slice() else {
            return None;
        };
        if dot.op_type != "MatMul" || context.op_type != "MatMul" || used != probability {
            return None;
        }
        let key = self.node(k)?;
        if !transpose(key, &[0, 2, 1]) {
            return None;
        }
        let before = key.input.first()?;
        Some((
            self.cache_source(before, banks)?,
            self.cache_source(v, banks)?,
        ))
    }

    fn cache_source(&self, value: &str, banks: &BTreeMap<&str, &str>) -> Option<&'a str> {
        let reshape = self.node(value)?;
        let [source, _] = reshape.input.as_slice() else {
            return None;
        };
        let [reader] = self.users.get(source.as_str())?.as_slice() else {
            return None;
        };
        if reshape.op_type != "Reshape" || self.producers.get(value) != Some(reader) {
            return None;
        }
        let concat = self.node(source)?;
        let [cache, _] = concat.input.as_slice() else {
            return None;
        };
        (concat.op_type == "Concat"
            && axis(concat) == Some(2)
            && banks.get(cache.as_str()).copied() == Some(source.as_str()))
        .then_some(cache)
    }
}

fn axis(node: &NodeProto) -> Option<i64> {
    node.attribute
        .iter()
        .find(|attr| attr.name == "axis")
        .map(|attr| attr.i)
}

fn transpose(node: &NodeProto, permutation: &[i64]) -> bool {
    node.op_type == "Transpose"
        && node
            .attribute
            .iter()
            .any(|attr| attr.name == "perm" && attr.ints == permutation)
}

fn sequence_index(node: &NodeProto) -> bool {
    if node.op_type != "Constant" {
        return false;
    }
    let Some(tensor) = node
        .attribute
        .iter()
        .find(|attr| attr.name == "value")
        .and_then(|attr| attr.t.as_ref())
    else {
        return false;
    };
    tensor.data_type == 7
        && tensor.dims.is_empty()
        && (tensor.int64_data == [2] && tensor.raw_data.is_empty()
            || tensor.int64_data.is_empty() && tensor.raw_data == 2i64.to_le_bytes())
}

fn tensor_dims(port: &ValueInfoProto) -> Result<&[Dimension]> {
    let tensor = port
        .type_
        .as_ref()
        .and_then(|ty| match ty.value.as_ref()? {
            type_proto::Value::TensorType(t) => Some(t),
            _ => None,
        })
        .context("expected a cached decoder tensor port")?;
    Ok(&tensor
        .shape
        .as_ref()
        .context("missing cached decoder tensor shape")?
        .dim)
}

fn fixed_dim(dim: &Dimension) -> Option<usize> {
    let Some(dimension::Value::DimValue(value)) = dim.value else {
        return None;
    };
    usize::try_from(value).ok().filter(|&value| value > 0)
}

fn cache_geometry(port: &ValueInfoProto, width: usize) -> Result<[usize; 4]> {
    let [_, heads, _, channels] = tensor_dims(port)? else {
        anyhow::bail!("expected rank-four cache tensors")
    };
    Ok([
        1,
        fixed_dim(heads).context("missing cache heads")?,
        width,
        fixed_dim(channels).context("missing cache channels")?,
    ])
}

fn fix_port(port: &mut ValueInfoProto, kind: i32, dims: &[usize]) -> Result<()> {
    let tensor = port
        .type_
        .as_mut()
        .and_then(|ty| match ty.value.as_mut()? {
            type_proto::Value::TensorType(t) => Some(t),
            _ => None,
        })
        .context("missing cached decoder port type")?;
    let shape = tensor
        .shape
        .as_mut()
        .context("missing cached decoder port shape")?;
    ensure!(
        tensor.elem_type == kind && shape.dim.len() == dims.len(),
        "incompatible cache port {}",
        port.name
    );
    for (old, &size) in shape.dim.iter().zip(dims) {
        let size = i64::try_from(size)?;
        ensure!(
            !matches!(old.value, Some(dimension::Value::DimValue(old)) if old != size),
            "fixed dimension mismatch at {}",
            port.name
        );
    }
    shape.dim = dims
        .iter()
        .map(|&size| static_dim(size))
        .collect::<Result<_>>()?;
    Ok(())
}

fn static_dim(size: usize) -> Result<Dimension> {
    Ok(Dimension {
        value: Some(dimension::Value::DimValue(i64::try_from(size)?)),
        ..Default::default()
    })
}

pub(super) fn fixed_port(name: &str, kind: i32, dims: &[usize]) -> Result<ValueInfoProto> {
    Ok(ValueInfoProto {
        name: name.into(),
        type_: MessageField::some(onnx_protobuf::TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: kind,
                shape: MessageField::some(TensorShapeProto {
                    dim: dims
                        .iter()
                        .map(|&size| static_dim(size))
                        .collect::<Result<_>>()?,
                    ..Default::default()
                }),
                ..Default::default()
            })),
            ..Default::default()
        }),
        ..Default::default()
    })
}
