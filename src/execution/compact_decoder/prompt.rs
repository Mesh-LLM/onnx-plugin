//! Compile a known decoder prefix from the unmodified model's uncached branch.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use anyhow::{Context, Result, ensure};
use onnx_protobuf::{
    GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto,
    tensor_shape_proto::{Dimension, dimension},
};
use ort::session::builder::GraphOptimizationLevel;
use protobuf::{Message, MessageField};

use super::{LOG_MULTIPLICITY, standard};
use crate::execution::{cpu_session_builder, direct_ane, precision};

const PROMPT: &str = "__mesh_prompt_";
const ROW: &str = "__mesh_prompt_row";
const START: &str = "__mesh_prompt_start";
const END: &str = "__mesh_prompt_end";
const AXIS: &str = "__mesh_prompt_axis";
const CONTROL_WEIGHTS: &str = "__mesh_prompt_control_weights";
#[doc(hidden)]
pub const TOKEN_EMBEDDINGS: &str = "__mesh_prompt_token_embeddings";
pub(crate) const JOINED_HIDDEN: &str = "__mesh_joined_encoder_hidden";

#[cfg(test)]
mod tests;

/// Names come from the decoder adapter's graph contract. Encoder shape and
/// token values are part of the specialization and must be checked on use.
pub struct Prefix<'a> {
    pub hidden: &'a str,
    pub token_input: &'a str,
    pub logits: &'a str,
    pub hidden_shape: [usize; 3],
    pub tokens: &'a [i64],
}

pub enum Output {
    Dynamic(usize),
    Constant(Box<[u16]>),
}

pub struct Compiled {
    pub program: direct_ane::Program,
    pub outputs: BTreeMap<String, Output>,
}

struct PreparedPrompt {
    model: ModelProto,
    aliases: BTreeMap<String, String>,
    outputs: BTreeMap<String, Output>,
}

/// Compile a fixed-prefix candidate built from the decoder carrying the
/// compact cross-attention input. The caller retains the original decoder.
pub fn compile(
    backend: &direct_ane::Backend,
    weighted: &[u8],
    prefix: &Prefix<'_>,
    scratch: &Path,
    native_cache: &Path,
) -> Result<Compiled> {
    let mut source = ModelProto::parse_from_bytes(weighted).context("parse weighted decoder")?;
    let graph = source.graph.take().context("missing decoder graph")?;
    source.graph = MessageField::some(specialize(graph, prefix, None)?);
    compile_specialized(backend, source, prefix, scratch, native_cache)
}

pub(crate) fn compile_joined(
    backend: &direct_ane::Backend,
    encoder: &crate::execution::temporal_attention::Candidate,
    weighted: &[u8],
    prefix: &Prefix<'_>,
    scratch: &Path,
    native_cache: &Path,
) -> Result<Compiled> {
    let mut source = ModelProto::parse_from_bytes(weighted).context("parse weighted decoder")?;
    let graph = source.graph.take().context("missing decoder graph")?;
    source.graph = MessageField::some(specialize(graph, prefix, None)?);
    let mut prepared = prepare_specialized(source, prefix, scratch)?;
    join_encoder(&mut prepared, encoder, prefix.hidden)?;
    compile_prepared(backend, prepared, scratch, native_cache)
}

/// Compile a prefill that accepts the embedding rows for any prefix of the
/// validated length. This keeps data-dependent embedding lookup outside ANE.
#[doc(hidden)]
pub fn compile_runtime_prefix(
    backend: &direct_ane::Backend,
    weighted: &[u8],
    prefix: &Prefix<'_>,
    scratch: &Path,
    native_cache: &Path,
) -> Result<(Compiled, super::cached_step::body::Embeddings)> {
    let mut source = ModelProto::parse_from_bytes(weighted).context("parse weighted decoder")?;
    let root = source.graph.take().context("missing decoder graph")?;
    let mut specialized = specialize(root, prefix, None)?;
    let table = lift_token_embeddings(&mut specialized, prefix)?;
    source.graph = MessageField::some(specialized);
    let compiled = compile_specialized(backend, source, prefix, scratch, native_cache)?;
    ensure!(
        compiled
            .program
            .input_names()
            .any(|port| port.to_bytes() == TOKEN_EMBEDDINGS.as_bytes())
    );
    Ok((compiled, table))
}

/// Compile just the score projection of a known prefix. The same graph can
/// supply task control tokens without materializing unused attention caches.
#[doc(hidden)]
pub fn compile_scores_only(
    backend: &direct_ane::Backend,
    weighted: &[u8],
    prefix: &Prefix<'_>,
    eligible: Option<&[usize]>,
    scratch: &Path,
    native_cache: &Path,
) -> Result<Compiled> {
    let mut source = ModelProto::parse_from_bytes(weighted).context("parse weighted decoder")?;
    let root = source.graph.take().context("missing decoder graph")?;
    let mut specialized = specialize(root, prefix, eligible)?;
    specialized.output.retain(|port| port.name == prefix.logits);
    source.graph = MessageField::some(specialized);
    compile_specialized(backend, source, prefix, scratch, native_cache)
}

fn lift_token_embeddings(
    graph: &mut GraphProto,
    prefix: &Prefix<'_>,
) -> Result<super::cached_step::body::Embeddings> {
    use super::cached_step::{body, fixed_port};

    let mut users = graph.node.iter().filter(|node| {
        node.input.iter().any(|name| name == prefix.token_input) && node.op_type != "Shape"
    });
    let reshape = users
        .next()
        .context("prefix token tensor has no data consumer")?;
    let ([origin, shape], [indices]) = (reshape.input.as_slice(), reshape.output.as_slice()) else {
        anyhow::bail!("unexpected prefill token layout");
    };
    ensure!(
        users.next().is_none()
            && reshape.op_type == "Reshape"
            && origin == prefix.token_input
            && body::keeps_token_shape(graph, origin, shape, i64::try_from(prefix.tokens.len())?),
        "prefill token data must retain its fixed prefix shape"
    );

    let mut users = graph
        .node
        .iter()
        .enumerate()
        .filter(|(_, node)| node.input.contains(indices) && node.op_type != "Shape");
    let (slot, lookup) = users.next().context("missing prefill token lookup")?;
    let ([weights, input], [output]) = (lookup.input.as_slice(), lookup.output.as_slice()) else {
        anyhow::bail!("incompatible prefill lookup signature");
    };
    ensure!(
        users.next().is_none()
            && lookup.op_type == "Gather"
            && input == indices
            && lookup
                .attribute
                .iter()
                .all(|attr| attr.name == "axis" && attr.i == 0)
            && graph
                .output
                .iter()
                .all(|port| port.name != *output && port.name != *indices),
        "prefill lookup must select rows from a constant table"
    );
    let weights = graph
        .initializer
        .iter()
        .find(|tensor| tensor.name == *weights && tensor.data_type == 1)
        .context("missing floating-point prefill embedding table")?;
    let table = body::table(weights, 1)?;
    let output = output.clone();
    graph.node[slot] = NodeProto {
        op_type: "Identity".into(),
        input: vec![TOKEN_EMBEDDINGS.into()],
        output: vec![output],
        ..Default::default()
    };
    graph.input.push(fixed_port(
        TOKEN_EMBEDDINGS,
        1,
        &[1, prefix.tokens.len(), table.columns],
    )?);
    Ok(table)
}

fn compile_specialized(
    backend: &direct_ane::Backend,
    source: ModelProto,
    prefix: &Prefix<'_>,
    scratch: &Path,
    native_cache: &Path,
) -> Result<Compiled> {
    compile_prepared(
        backend,
        prepare_specialized(source, prefix, scratch)?,
        scratch,
        native_cache,
    )
}

fn prepare_specialized(
    source: ModelProto,
    prefix: &Prefix<'_>,
    scratch: &Path,
) -> Result<PreparedPrompt> {
    let staging = tempfile::tempdir_in(scratch)?;
    let folded_path = staging.path().join("folded.onnx");
    let session = cpu_session_builder()?
        .with_optimization_level(GraphOptimizationLevel::Level1)
        .map_err(ort::Error::<()>::from)?
        .with_intra_threads(1)
        .map_err(ort::Error::<()>::from)?
        .with_inter_threads(1)
        .map_err(ort::Error::<()>::from)?
        .with_optimized_model_path(&folded_path)
        .map_err(ort::Error::<()>::from)?
        .commit_from_memory(&source.write_to_bytes()?)
        .context("fold decoder prefix on CPU")?;
    drop(session);
    drop(source);
    let mut folded = ModelProto::parse_from_bytes(&fs::read(folded_path)?)?;
    let graph = folded
        .graph
        .as_mut()
        .context("missing folded prefix graph")?;
    lower_causal_mask(graph, prefix.tokens.len())?;
    let (aliases, outputs) = separate_outputs(graph)?;
    ensure!(
        aliases.values().any(|name| name == prefix.logits),
        "prefix projection became constant"
    );
    Ok(PreparedPrompt {
        model: folded,
        aliases,
        outputs,
    })
}

fn compile_prepared(
    backend: &direct_ane::Backend,
    prepared: PreparedPrompt,
    scratch: &Path,
    native_cache: &Path,
) -> Result<Compiled> {
    let PreparedPrompt {
        model,
        aliases,
        mut outputs,
    } = prepared;
    let program = backend.compile_onnx_fp16(&model.write_to_bytes()?, scratch, native_cache)?;
    for (slot, name) in program.output_names().enumerate() {
        let semantic = aliases
            .get(name.to_str()?)
            .context("unexpected compiled prefix output")?;
        ensure!(
            outputs
                .insert(semantic.clone(), Output::Dynamic(slot))
                .is_none(),
            "duplicate compiled prefix output"
        );
    }
    ensure!(
        program.output_names().count() == aliases.len(),
        "missing compiled prefix outputs"
    );
    Ok(Compiled { program, outputs })
}

fn join_encoder(
    prepared: &mut PreparedPrompt,
    encoder: &crate::execution::temporal_attention::Candidate,
    hidden_input: &str,
) -> Result<()> {
    const NAMESPACE: &str = "__mesh_joined_prompt_";
    let mut source = ModelProto::parse_from_bytes(&encoder.onnx)?;
    ensure!(
        source.functions.is_empty()
            && source.opset_import.iter().all(|opset| {
                prepared
                    .model
                    .opset_import
                    .iter()
                    .any(|other| opset.domain == other.domain && opset.version == other.version)
            }),
        "incompatible opsets for joined encoder and prompt"
    );
    let mut enc = source
        .graph
        .take()
        .context("missing graph to join with prompt")?;
    let mut prompt = prepared
        .model
        .graph
        .take()
        .context("missing prompt graph to join")?;
    let [hidden] = enc.output.as_slice() else {
        anyhow::bail!("joined encoder needs one hidden output");
    };
    let bias = enc
        .input
        .iter()
        .find(|input| input.name == encoder.manifest.multiplicity_input)
        .context("joined encoder has no attention bias")?;
    ensure!(
        prompt.input.len() == 2
            && hidden.name == encoder.manifest.output
            && [(hidden_input, hidden), (LOG_MULTIPLICITY, bias)]
                .iter()
                .all(|(name, port)| {
                    prompt
                        .input
                        .iter()
                        .any(|input| input.name == *name && input.type_ == port.type_)
                }),
        "joined prompt input signatures differ"
    );
    ensure!(
        enc.input
            .iter()
            .chain(&enc.output)
            .chain(&enc.value_info)
            .all(|v| !v.name.starts_with(NAMESPACE))
            && enc
                .initializer
                .iter()
                .all(|t| !t.name.starts_with(NAMESPACE))
            && enc
                .node
                .iter()
                .flat_map(|node| &node.output)
                .all(|name| !name.starts_with(NAMESPACE))
            && prompt.sparse_initializer.is_empty()
            && prompt.quantization_annotation.is_empty()
            && prompt.node.iter().all(|node| node
                .attribute
                .iter()
                .all(|attr| attr.g.is_none() && attr.graphs.is_empty())),
        "unsupported graph identifiers or subgraphs in joined prompt"
    );
    let hidden_name = hidden.name.clone();
    let bias_name = bias.name.clone();
    let rename = |name: &mut String| {
        if name == hidden_input {
            name.clone_from(&hidden_name);
        } else if name == LOG_MULTIPLICITY {
            name.clone_from(&bias_name);
        } else if !name.is_empty() {
            name.insert_str(0, NAMESPACE);
        }
    };
    for node in &mut prompt.node {
        if !node.name.is_empty() {
            node.name.insert_str(0, NAMESPACE);
        }
        for name in node.input.iter_mut().chain(&mut node.output) {
            rename(name);
        }
    }
    for tensor in &mut prompt.initializer {
        rename(&mut tensor.name);
    }
    prompt
        .value_info
        .retain(|v| v.name != hidden_input && v.name != LOG_MULTIPLICITY);
    for port in prompt.output.iter_mut().chain(&mut prompt.value_info) {
        rename(&mut port.name);
    }
    prepared.aliases = std::mem::take(&mut prepared.aliases)
        .into_iter()
        .map(|(mut name, semantic)| {
            rename(&mut name);
            (name, semantic)
        })
        .collect();
    ensure!(
        prepared
            .aliases
            .insert(hidden_name, JOINED_HIDDEN.to_owned())
            .is_none()
            && !prepared.outputs.contains_key(JOINED_HIDDEN),
        "duplicate joined encoder output"
    );
    enc.node.extend(prompt.node);
    enc.initializer.extend(prompt.initializer);
    enc.value_info.extend(prompt.value_info);
    enc.output.extend(prompt.output);
    prepared.model.ir_version = prepared.model.ir_version.max(source.ir_version);
    prepared.model.graph = MessageField::some(enc);
    Ok(())
}

fn specialize(
    mut root: GraphProto,
    prefix: &Prefix<'_>,
    eligible_scores: Option<&[usize]>,
) -> Result<GraphProto> {
    let [1, width, channels] = prefix.hidden_shape else {
        anyhow::bail!("prefix requires encoder batch one")
    };
    ensure!(
        width > 0 && channels > 0 && !prefix.tokens.is_empty(),
        "invalid prefix dimensions"
    );
    ensure!(
        root.sparse_initializer.is_empty() && root.quantization_annotation.is_empty(),
        "unsupported decoder graph"
    );
    let [selector] = root.node.as_mut_slice() else {
        anyhow::bail!("decoder requires a single branch selector")
    };
    ensure!(
        selector.op_type == "If" && standard(selector),
        "decoder has no standard branch selector"
    );
    let mut branch = selector
        .attribute
        .iter_mut()
        .find(|attr| attr.name == "else_branch")
        .and_then(|attr| attr.g.take())
        .context("decoder has no uncached branch")?;
    ensure!(
        branch.input.is_empty()
            && branch.output.len() == selector.output.len()
            && branch.sparse_initializer.is_empty()
            && branch.quantization_annotation.is_empty(),
        "unsupported uncached branch signature"
    );
    ensure!(
        branch.node.iter().all(standard),
        "unsupported uncached branch operators"
    );

    let root_outputs: BTreeMap<_, _> = root
        .output
        .into_iter()
        .map(|port| (port.name.clone(), port))
        .collect();
    let mut output_names = BTreeSet::new();
    let graph_outputs = branch
        .output
        .iter()
        .zip(&selector.output)
        .map(|(child, parent)| {
            ensure!(
                child.name == *parent && output_names.insert(parent.clone()),
                "unsupported uncached output aliases"
            );
            root_outputs
                .get(parent)
                .cloned()
                .context("missing parent decoder output")
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        graph_outputs.len() == root_outputs.len(),
        "incomplete uncached output boundary"
    );
    branch.output = graph_outputs;
    branch.initializer.extend(root.initializer);
    let weights: BTreeMap<_, _> = branch
        .initializer
        .iter()
        .map(|w| (w.name.as_str(), w))
        .collect();
    ensure!(
        weights.len() == branch.initializer.len()
            && weights.values().all(|t| t.data_location.value() == 0
                && t.external_data.is_empty()
                && t.segment.is_none()),
        "uncached branch requires embedded unique parameters"
    );
    let declared: BTreeSet<_> = branch
        .node
        .iter()
        .flat_map(|node| node.output.iter().map(String::as_str))
        .chain(weights.keys().copied())
        .collect();
    let external: BTreeSet<_> = branch
        .node
        .iter()
        .flat_map(|node| node.input.iter().map(String::as_str))
        .filter(|name| !name.is_empty() && !declared.contains(name))
        .collect();
    ensure!(
        external == BTreeSet::from([prefix.hidden, prefix.token_input, LOG_MULTIPLICITY]),
        "uncached decoder inputs do not match the prefix contract"
    );
    ensure!(
        declared
            .iter()
            .chain(external.iter())
            .all(|name| !name.starts_with(PROMPT)),
        "reserved prefix name in source"
    );
    let mut inputs: BTreeMap<_, _> = root
        .input
        .into_iter()
        .map(|port| (port.name.clone(), port))
        .collect();
    let mut hidden = inputs
        .remove(prefix.hidden)
        .context("missing encoder hidden input")?;
    let mut bias = inputs
        .remove(LOG_MULTIPLICITY)
        .context("missing compact encoder bias input")?;
    let mut tokens = inputs
        .remove(prefix.token_input)
        .context("missing decoder token input")?;
    set_shape(&mut hidden, 1, &prefix.hidden_shape)?;
    set_shape(&mut bias, 1, &[1, 1, width])?;
    set_shape(&mut tokens, 7, &[1, prefix.tokens.len()])?;
    branch.input = vec![hidden, bias];
    branch.value_info.clear();

    let projection = branch
        .node
        .iter()
        .position(|node| node.output.iter().any(|name| name == prefix.logits))
        .context("missing final decoder score projection")?;
    let head = &branch.node[projection];
    let [features, weight] = head.input.as_slice() else {
        anyhow::bail!("unexpected projection inputs")
    };
    let [score] = head.output.as_slice() else {
        anyhow::bail!("unexpected projection outputs")
    };
    ensure!(
        head.op_type == "MatMul"
            && score == prefix.logits
            && !branch.node.iter().any(|node| node.input.contains(score)),
        "score projection must be terminal"
    );
    let (matrix, transposed) = weights
        .get(weight.as_str())
        .map(|&matrix| (matrix, false))
        .or_else(|| {
            let transpose = branch
                .node
                .iter()
                .find(|node| node.output.as_slice() == [weight.as_str()])?;
            let [matrix] = transpose.input.as_slice() else {
                return None;
            };
            let swaps_axes = match transpose.attribute.as_slice() {
                [] => true, // ONNX defaults to reversing the axes.
                [perm] => perm.name == "perm" && perm.ints == [1, 0],
                _ => false,
            };
            if transpose.op_type != "Transpose" || !swaps_axes {
                return None;
            }
            weights.get(matrix.as_str()).map(|&matrix| (matrix, true))
        })
        .context("score projection needs a constant matrix")?;
    ensure!(
        matrix.dims.len() == 2 && matrix.dims.iter().all(|&dim| dim > 0),
        "invalid score weight shape"
    );
    let projected = branch
        .output
        .iter_mut()
        .find(|port| port.name == prefix.logits)
        .context("missing score output port")?;
    // The original sequence length can be annotated. The private projection
    // selects exactly one time step before applying the same weight matrix.
    set_shape_axis(projected, 1, 1)?;
    let selected_matrix = eligible_scores
        .map(|eligible| {
            set_shape_axis(projected, 2, i64::try_from(eligible.len())?)?;
            selected_projection_weights(matrix, transposed, eligible)
        })
        .transpose()?;
    let features = features.clone();
    let last = i64::try_from(prefix.tokens.len())?;
    branch.initializer.extend([
        i64_tensor(prefix.token_input, vec![1, last], prefix.tokens.to_vec()),
        i64_tensor(START, vec![1], vec![last - 1]),
        i64_tensor(END, vec![1], vec![last]),
        i64_tensor(AXIS, vec![1], vec![1]),
    ]);
    branch.node[projection].input[0] = ROW.into();
    if let Some(matrix) = selected_matrix {
        branch.node[projection].input[1] = matrix.name.clone();
        branch.initializer.push(matrix);
    }
    branch.node.insert(
        projection,
        NodeProto {
            op_type: "Slice".into(),
            input: vec![features, START.into(), END.into(), AXIS.into()],
            output: vec![ROW.into()],
            ..Default::default()
        },
    );
    Ok(branch)
}

fn selected_projection_weights(
    matrix: &TensorProto,
    transposed: bool,
    eligible: &[usize],
) -> Result<TensorProto> {
    let [outer, inner] = matrix.dims.as_slice() else {
        anyhow::bail!("score weight must have two dimensions");
    };
    let (outer, inner) = (usize::try_from(*outer)?, usize::try_from(*inner)?);
    let (channels, vocabulary) = if transposed {
        (inner, outer)
    } else {
        (outer, inner)
    };
    ensure!(
        matrix.data_type == 1 && !eligible.is_empty() && eligible.iter().all(|&id| id < vocabulary),
        "ineligible score projection subset"
    );
    let source = precision::float_values(matrix).map_err(anyhow::Error::msg)?;
    let mut selected = Vec::with_capacity(channels * eligible.len());
    for channel in 0..channels {
        for &token in eligible {
            let offset = if transposed {
                token * channels + channel
            } else {
                channel * vocabulary + token
            };
            selected.push(source[offset]);
        }
    }
    Ok(TensorProto {
        name: CONTROL_WEIGHTS.into(),
        dims: vec![i64::try_from(channels)?, i64::try_from(eligible.len())?],
        data_type: 1,
        float_data: selected,
        ..Default::default()
    })
}

fn set_shape(port: &mut ValueInfoProto, kind: i32, shape: &[usize]) -> Result<()> {
    let tensor = port
        .type_
        .as_mut()
        .and_then(|ty| match ty.value.as_mut()? {
            onnx_protobuf::type_proto::Value::TensorType(tensor) => Some(tensor),
            _ => None,
        })
        .context("expected a decoder tensor port")?;
    let dims = &mut tensor
        .shape
        .as_mut()
        .context("decoder port has no tensor shape")?
        .dim;
    ensure!(
        tensor.elem_type == kind && dims.len() == shape.len(),
        "incompatible prefix input {}",
        port.name
    );
    for (dim, &extent) in dims.iter_mut().zip(shape) {
        let extent = i64::try_from(extent)?;
        ensure!(
            !matches!(dim.value, Some(dimension::Value::DimValue(original)) if original != extent),
            "fixed dimension of {} cannot be changed",
            port.name
        );
        *dim = static_dim(extent);
    }
    Ok(())
}

fn set_shape_axis(port: &mut ValueInfoProto, axis: usize, extent: i64) -> Result<()> {
    let dims = port
        .type_
        .as_mut()
        .and_then(|ty| match ty.value.as_mut()? {
            onnx_protobuf::type_proto::Value::TensorType(tensor) if tensor.elem_type == 1 => {
                Some(&mut tensor.shape.as_mut()?.dim)
            }
            _ => None,
        })
        .context("score port must be a floating tensor")?;
    ensure!(
        dims.len() == 3,
        "score port must have batch, sequence and vocabulary axes"
    );
    dims[axis] = static_dim(extent);
    Ok(())
}

fn static_dim(extent: i64) -> Dimension {
    Dimension {
        value: Some(dimension::Value::DimValue(extent)),
        ..Default::default()
    }
}

fn i64_tensor(name: &str, dims: Vec<i64>, values: Vec<i64>) -> TensorProto {
    TensorProto {
        name: name.into(),
        dims,
        data_type: 7,
        int64_data: values,
        ..Default::default()
    }
}

// The FP32 minimum is sometimes used to mark forbidden attention positions.
// Use negative infinity only for strictly causal masks consumed by softmax.
// Other out-of-range constants remain ineligible for the FP16 compiler.
fn lower_causal_mask(graph: &mut GraphProto, length: usize) -> Result<()> {
    let size = i64::try_from(length)?;
    let mut users = BTreeMap::<_, Vec<_>>::new();
    for node in &graph.node {
        for input in &node.input {
            users.entry(input.as_str()).or_default().push(node);
        }
    }
    let outputs: BTreeSet<_> = graph.output.iter().map(|port| port.name.as_str()).collect();
    let single_consumer = |node: &NodeProto| -> Option<&NodeProto> {
        let [output] = node.output.as_slice() else {
            return None;
        };
        if outputs.contains(output.as_str()) {
            return None;
        }
        let [consumer] = users.get(output.as_str())?.as_slice() else {
            return None;
        };
        (consumer.input.first() == Some(output)).then_some(*consumer)
    };
    for tensor in &mut graph.initializer {
        if tensor.data_type != 1
            || tensor.dims != [1, 1, size, size]
            || outputs.contains(tensor.name.as_str())
        {
            continue;
        }
        let Some(adds) = users.get(tensor.name.as_str()) else {
            continue;
        };
        if !adds.iter().all(|add| {
            add.op_type == "Add"
                && add.input.len() == 2
                && single_consumer(add).is_some_and(|next| {
                    let softmax = if next.op_type == "Reshape" {
                        single_consumer(next)
                    } else {
                        Some(next)
                    };
                    softmax.is_some_and(|node| {
                        node.op_type == "Softmax"
                            && node
                                .attribute
                                .iter()
                                .any(|attr| attr.name == "axis" && matches!(attr.i, -1 | 2))
                    })
                })
        }) {
            continue;
        }
        let values = precision::float_values(tensor).map_err(anyhow::Error::msg)?;
        if length > 1
            && values
                .chunks_exact(length)
                .enumerate()
                .all(|(row, values)| {
                    values
                        .iter()
                        .enumerate()
                        .all(|(column, &value)| value == if column <= row { 0.0 } else { f32::MIN })
                })
        {
            tensor.raw_data.clear();
            tensor.float_data = values
                .into_iter()
                .map(|value| {
                    if value == f32::MIN {
                        f32::NEG_INFINITY
                    } else {
                        value
                    }
                })
                .collect();
        }
    }
    Ok(())
}

fn separate_outputs(
    graph: &mut GraphProto,
) -> Result<(BTreeMap<String, String>, BTreeMap<String, Output>)> {
    let constants: BTreeMap<_, _> = graph
        .initializer
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();
    let used: BTreeSet<_> = graph
        .input
        .iter()
        .map(|p| p.name.as_str())
        .chain(constants.keys().copied())
        .chain(
            graph
                .node
                .iter()
                .flat_map(|node| node.output.iter().map(String::as_str)),
        )
        .collect();
    let mut aliases = BTreeMap::new();
    let mut frozen = BTreeMap::new();
    let mut rename = BTreeMap::new();
    for (slot, mut port) in std::mem::take(&mut graph.output).into_iter().enumerate() {
        if let Some(tensor) = constants.get(port.name.as_str()) {
            let mut tensor = (*tensor).clone();
            precision::convert_tensor(&mut tensor).map_err(anyhow::Error::msg)?;
            let values = tensor
                .raw_data
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(u16::from_le_bytes)
                .collect::<Box<[_]>>();
            ensure!(
                frozen.insert(port.name, Output::Constant(values)).is_none(),
                "duplicate constant prefix output"
            );
        } else {
            let alias = format!("{PROMPT}output_{slot}");
            ensure!(
                !used.contains(alias.as_str()),
                "prefix output alias is already in use"
            );
            rename.insert(port.name.clone(), alias.clone());
            aliases.insert(alias.clone(), std::mem::replace(&mut port.name, alias));
            graph.output.push(port);
        }
    }
    for value in &mut graph.value_info {
        if let Some(name) = rename.get(&value.name) {
            value.name.clone_from(name);
        }
    }
    for node in &mut graph.node {
        for name in node.input.iter_mut().chain(&mut node.output) {
            if let Some(alias) = rename.get(name) {
                name.clone_from(alias);
            }
        }
    }
    Ok((aliases, frozen))
}
