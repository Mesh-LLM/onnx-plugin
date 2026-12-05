//! Separate the two table lookups from the fixed-width decoder computation.

#[cfg(any(test, target_arch = "aarch64"))]
use std::num::NonZeroUsize;
use std::{
    fs,
    path::{Path, PathBuf},
};

use ort::{
    ep::{
        CoreML,
        coreml::{ComputeUnits, ModelFormat},
    },
    session::{Session, builder::GraphOptimizationLevel},
};

use super::*;
use crate::execution::{coreml_program, precision};

pub const TOKEN_ROW: &str = "__mesh_body_token_row";
pub const POSITION_ROW: &str = "__mesh_body_position_row";

pub struct Embeddings {
    pub columns: usize,
    pub values: Vec<f32>,
}

impl Embeddings {
    pub fn row(&self, index: usize) -> Option<&[f32]> {
        self.values.chunks_exact(self.columns).nth(index)
    }
}

pub struct Body {
    pub onnx: Vec<u8>,
    pub token_table: Embeddings,
    pub position_table: Embeddings,
    pub vocabulary: usize,
    pub input_names: BTreeMap<String, String>,
    pub output_names: BTreeMap<String, String>,
}

/// The caller supplies the selected token and position rows to the exported body.
/// Keep the original weights available for performing those selections.
pub fn prepare(candidate: &Candidate, token: &str, logits: &str) -> Result<Body> {
    prepare_with_cache(candidate, token, logits, CacheWrite::Masked)
}

/// Expose new key/value rows separately from the growing attention banks.
/// The caller supplies the prefix and any earlier rows from the same block.
#[cfg(any(test, target_arch = "aarch64"))]
pub(super) fn prepare_append(
    candidate: &Candidate,
    token: &str,
    logits: &str,
    steps: NonZeroUsize,
) -> Result<Body> {
    prepare_with_cache(candidate, token, logits, CacheWrite::Append(steps.get()))
}

enum CacheWrite {
    Masked,
    #[cfg(any(test, target_arch = "aarch64"))]
    Append(usize),
}

fn prepare_with_cache(
    candidate: &Candidate,
    token: &str,
    logits: &str,
    cache_write: CacheWrite,
) -> Result<Body> {
    let mut model =
        ModelProto::parse_from_bytes(&candidate.onnx).context("parse fixed-capacity decoder")?;
    let graph = model
        .graph
        .as_mut()
        .context("missing fixed-capacity decoder graph")?;
    let regular_inputs: BTreeMap<_, _> = graph.input.iter().map(|p| (p.name.as_str(), p)).collect();
    let token_port = regular_inputs.get(token).context("missing token port")?;
    let [one, query] = tensor_dims(token_port)? else {
        anyhow::bail!("unexpected token rank")
    };
    ensure!(
        fixed_dim(one) == Some(1) && fixed_dim(query) == Some(1),
        "cached body requires one token"
    );
    let graph_outputs: BTreeSet<_> = graph.output.iter().map(|p| p.name.as_str()).collect();
    let shape = &graph
        .output
        .iter()
        .find(|port| port.name == logits)
        .context("missing score output")?;
    let [_, _, vocabulary] = tensor_dims(shape)? else {
        anyhow::bail!("unexpected vocabulary axes")
    };
    let vocabulary = fixed_dim(vocabulary).context("missing vocabulary size")?;
    let weights: BTreeMap<_, _> = graph
        .initializer
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();
    let nodes: BTreeMap<_, _> = graph
        .node
        .iter()
        .flat_map(|node| node.output.iter().map(move |port| (port.as_str(), node)))
        .collect();
    ensure!(
        regular_inputs
            .keys()
            .chain(graph_outputs.iter())
            .chain(weights.keys())
            .chain(nodes.keys())
            .all(|name| !name.starts_with("__mesh_body_")),
        "reserved decoder body name in source"
    );

    let find_lookup = |kind| -> Result<&NodeProto> {
        let mut found = graph.node.iter().filter(|node| {
            node.op_type == kind
                && node
                    .input
                    .first()
                    .and_then(|name| weights.get(name.as_str()))
                    .is_some_and(|tensor| tensor.data_type == 1 && tensor.dims.len() == 2)
        });
        let first = found
            .next()
            .with_context(|| format!("missing decoder {kind} table lookup"))?;
        ensure!(
            found.next().is_none(),
            "ambiguous decoder {kind} table lookup"
        );
        Ok(first)
    };
    let gather = find_lookup("Gather")?;
    let slice = find_lookup("Slice")?;
    let [token_table, token_indices] = gather.input.as_slice() else {
        anyhow::bail!("unexpected token lookup inputs")
    };
    ensure!(axis(gather).unwrap_or(0) == 0, "expected a row lookup");
    let shape = nodes
        .get(token_indices.as_str())
        .context("missing token reshape")?;
    let [origin, dimensions] = shape.input.as_slice() else {
        anyhow::bail!("unexpected token reshape")
    };
    let static_ints = Ints {
        nodes: &nodes,
        weights: &weights,
        token,
        reshaped_token: "",
        token_shape: &[1, 1],
        logical_shape: None,
    };
    ensure!(
        shape.op_type == "Reshape"
            && origin == token
            && matches!(
                static_ints.read(dimensions, 24).as_deref(),
                Some([1, 1] | [-1, 1] | [1, -1])
            ),
        "token indices must preserve the original singleton selection"
    );
    let [position_table, starts, ends, axes, steps] = slice.input.as_slice() else {
        anyhow::bail!("unexpected position lookup inputs")
    };
    let token_table = table(weights[token_table.as_str()], vocabulary)?;
    let capacity = candidate.manifest.cache_shape[2];
    let position_table = table(weights[position_table.as_str()], capacity)?;
    ensure!(
        token_table.columns == position_table.columns,
        "mismatched token and position rows"
    );
    for cursor in 0..capacity {
        let mut logical = candidate
            .manifest
            .cache_shape
            .map(i64::try_from)
            .into_iter()
            .collect::<std::result::Result<Vec<_>, _>>()?;
        logical[2] = i64::try_from(cursor)?;
        let ints = Ints {
            nodes: &nodes,
            weights: &weights,
            token,
            reshaped_token: token_indices,
            token_shape: &[1, 1],
            logical_shape: Some(&logical),
        };
        ensure!(
            ints.read(axes, 24).as_deref() == Some(&[0])
                && ints.read(steps, 24).as_deref() == Some(&[1])
                && ints.read(starts, 24).as_deref() == Some(&[logical[2]])
                && ints.read(ends, 24).as_deref() == Some(&[logical[2] + 1]),
            "unsupported position table selection"
        );
    }

    let [token_embedding] = gather.output.as_slice() else {
        anyhow::bail!("unexpected token lookup output")
    };
    let [position_embedding] = slice.output.as_slice() else {
        anyhow::bail!("unexpected position lookup output")
    };
    let (token_embedding, position_embedding) =
        (token_embedding.clone(), position_embedding.clone());
    ensure!(
        !graph_outputs.contains(token_embedding.as_str())
            && !graph_outputs.contains(position_embedding.as_str()),
        "lookup results are part of the public boundary"
    );
    ensure!(
        !nodes.contains_key(TOKEN_ROW)
            && !nodes.contains_key(POSITION_ROW)
            && !weights.contains_key(TOKEN_ROW)
            && !weights.contains_key(POSITION_ROW)
            && !regular_inputs.contains_key(TOKEN_ROW)
            && !regular_inputs.contains_key(POSITION_ROW),
        "reserved decoder body ports in source graph"
    );
    let mut live: BTreeSet<_> = graph.output.iter().map(|port| port.name.clone()).collect();
    let mut nodes = Vec::new();
    for node in std::mem::take(&mut graph.node).into_iter().rev() {
        if node.output.iter().any(|name| {
            live.contains(name) && name != &token_embedding && name != &position_embedding
        }) {
            live.extend(node.input.iter().cloned());
            nodes.push(node);
        }
    }
    ensure!(
        !live.contains(token) && !live.contains(LOGICAL_SHAPE),
        "cached body has other consumers of token or position inputs"
    );
    ensure!(
        live.contains(&token_embedding) && live.contains(&position_embedding),
        "missing lifted embedding uses"
    );
    nodes.reverse();
    graph
        .initializer
        .retain(|tensor| live.contains(&tensor.name));
    graph.input.retain(|port| live.contains(&port.name));
    graph
        .input
        .push(fixed_port(TOKEN_ROW, 1, &[1, 1, token_table.columns])?);
    graph
        .input
        .push(fixed_port(POSITION_ROW, 1, &[1, position_table.columns])?);
    let mut renamed = BTreeMap::new();
    let occupied: BTreeSet<_> = nodes
        .iter()
        .flat_map(|node| node.output.iter().map(String::as_str))
        .chain(graph.initializer.iter().map(|t| t.name.as_str()))
        .collect();
    let input_names = rename_ports(
        &mut graph.input,
        "__mesh_body_input_",
        &occupied,
        &mut renamed,
    )?;
    let output_names = rename_ports(
        &mut graph.output,
        "__mesh_body_output_",
        &occupied,
        &mut renamed,
    )?;
    renamed.insert(token_embedding, input_names[TOKEN_ROW].clone());
    renamed.insert(position_embedding, input_names[POSITION_ROW].clone());
    for node in &mut nodes {
        for name in node.input.iter_mut().chain(&mut node.output) {
            if let Some(alias) = renamed.get(name) {
                name.clone_from(alias);
            }
        }
    }
    graph.node = nodes;
    graph.value_info.clear();
    let input_names = match cache_write {
        CacheWrite::Masked => {
            lower_cache_updates(graph, &input_names, &output_names, &candidate.manifest)?;
            input_names
        }
        #[cfg(any(test, target_arch = "aarch64"))]
        CacheWrite::Append(steps) => {
            let mut input_names = input_names;
            append_cache_rows(
                graph,
                &mut input_names,
                &output_names,
                &candidate.manifest,
                steps,
            )?;
            input_names
        }
    };
    Ok(Body {
        onnx: model.write_to_bytes()?,
        token_table,
        position_table,
        vocabulary,
        input_names,
        output_names,
    })
}

#[cfg(any(test, target_arch = "aarch64"))]
fn append_cache_rows(
    graph: &mut GraphProto,
    inputs: &mut BTreeMap<String, String>,
    outputs: &BTreeMap<String, String>,
    manifest: &Manifest,
    steps: usize,
) -> Result<()> {
    let [batch, heads, capacity, channels] = manifest.cache_shape;
    let attention_rows = capacity
        .checked_add(steps)
        .context("decoder block cache extent overflows")?;
    let bank_shape = [batch, heads, attention_rows - 1, channels];
    let row_shape = [batch, heads, 1, channels];
    let mask = inputs
        .remove(UPDATE_MASK)
        .context("missing cache write mask")?;
    let causal = inputs.get(CAUSAL_BIAS).context("missing causal bias")?;
    let banks: BTreeMap<_, _> = manifest
        .banks
        .iter()
        .map(|(input, output)| {
            Ok((
                outputs
                    .get(output)
                    .context("missing growing cache output")?
                    .as_str(),
                inputs
                    .get(input)
                    .context("missing growing cache input")?
                    .as_str(),
            ))
        })
        .collect::<Result<_>>()?;
    let mut combined = BTreeMap::<String, String>::new();
    let mut exposed = BTreeMap::<String, String>::new();
    let mut patched = Vec::with_capacity(graph.node.len());
    for mut node in std::mem::take(&mut graph.node) {
        if node.input.first() == Some(&mask) && node.op_type == "Where" {
            let ([_, row, bank], [output]) = (node.input.as_slice(), node.output.as_slice()) else {
                anyhow::bail!("unexpected cache append operands");
            };
            ensure!(
                banks.get(output.as_str()) == Some(&bank.as_str()),
                "cache append does not match a growing bank"
            );
            let appended = format!("{output}_appended");
            ensure!(
                combined.insert(output.clone(), appended.clone()).is_none()
                    && exposed.insert(row.clone(), output.clone()).is_none(),
                "duplicate growing cache update"
            );
            patched.push(NodeProto {
                op_type: "Concat".into(),
                input: vec![bank.clone(), row.clone()],
                output: vec![appended],
                attribute: vec![onnx_protobuf::AttributeProto {
                    name: "axis".into(),
                    type_: onnx_protobuf::attribute_proto::AttributeType::INT.into(),
                    i: 2,
                    ..Default::default()
                }],
                ..Default::default()
            });
        } else {
            ensure!(
                !node.input.contains(&mask),
                "unexpected cache write mask consumer"
            );
            for operand in &mut node.input {
                if let Some(appended) = combined.get(operand) {
                    operand.clone_from(appended);
                }
            }
            patched.push(node);
        }
    }
    ensure!(
        combined.len() == banks.len(),
        "incomplete cache append rewrite"
    );
    let mut definitions = 0;
    for node in &mut patched {
        for value in &mut node.output {
            if let Some(public) = exposed.get(value) {
                value.clone_from(public);
                definitions += 1;
            }
        }
        for value in &mut node.input {
            if let Some(public) = exposed.get(value) {
                value.clone_from(public);
            }
        }
    }
    ensure!(definitions == exposed.len(), "missing cache row producer");
    graph.node = patched;
    graph.input.retain(|port| port.name != mask);
    for port in &mut graph.input {
        if port.name == *causal {
            *port = fixed_port(&port.name, 1, &[1, 1, attention_rows])?;
        } else if banks.values().any(|&name| name == port.name) {
            *port = fixed_port(&port.name, 1, &bank_shape)?;
        }
    }
    for port in &mut graph.output {
        if banks.contains_key(port.name.as_str()) {
            *port = fixed_port(&port.name, 1, &row_shape)?;
        }
    }
    Ok(())
}

// The bundled Core ML exporter cannot represent ONNX Where. These writes use
// a one-hot update mask and finite cache rows. A nonfinite result is rejected
// by the packed runtime's cache-health check before output is returned.
fn lower_cache_updates(
    graph: &mut GraphProto,
    inputs: &BTreeMap<String, String>,
    outputs: &BTreeMap<String, String>,
    manifest: &Manifest,
) -> Result<()> {
    const ONE: &str = "__mesh_body_update_one";
    const RETAIN: &str = "__mesh_body_update_retain";
    let mask = &inputs[UPDATE_MASK];
    let info = graph
        .input
        .iter_mut()
        .find(|port| port.name == *mask)
        .context("missing body update mask")?;
    let tensor = info
        .type_
        .as_mut()
        .and_then(|ty| match ty.value.as_mut()? {
            type_proto::Value::TensorType(tensor) => Some(tensor),
            _ => None,
        })
        .context("expected a tensor update mask")?;
    ensure!(tensor.elem_type == 9, "expected a boolean cache write mask");
    tensor.elem_type = 1;
    graph.initializer.push(onnx_protobuf::TensorProto {
        name: ONE.into(),
        data_type: 1,
        float_data: vec![1.0],
        ..Default::default()
    });
    let binary = |kind: &str, a: &str, b: &str, output: &str| NodeProto {
        op_type: kind.into(),
        input: vec![a.into(), b.into()],
        output: vec![output.into()],
        ..Default::default()
    };
    let targets = manifest
        .banks
        .iter()
        .map(|(input, output)| {
            Ok((
                outputs
                    .get(output)
                    .context("missing body cache output")?
                    .clone(),
                inputs
                    .get(input)
                    .context("missing body cache input")?
                    .clone(),
            ))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let mut writes = BTreeSet::new();
    let original = std::mem::take(&mut graph.node);
    graph.node.push(binary("Sub", ONE, mask, RETAIN));
    for node in original {
        if node.op_type != "Where" || node.input.first() != Some(mask) {
            ensure!(
                !node.input.contains(mask),
                "unexpected body write mask consumer"
            );
            graph.node.push(node);
            continue;
        }
        let [_, row, previous] = node.input.as_slice() else {
            anyhow::bail!("unexpected body cache update inputs")
        };
        let [result] = node.output.as_slice() else {
            anyhow::bail!("unexpected body cache update output")
        };
        ensure!(
            targets.get(result) == Some(previous) && writes.insert(result.clone()),
            "unmatched body cache write"
        );
        let row_part = format!("{result}_new_row");
        let old_part = format!("{result}_old_rows");
        graph.node.extend([
            binary("Mul", row, mask, &row_part),
            binary("Mul", previous, RETAIN, &old_part),
            binary("Add", &row_part, &old_part, result),
        ]);
    }
    ensure!(
        writes.len() == targets.len(),
        "incomplete body cache write rewrite"
    );
    Ok(())
}

fn rename_ports(
    ports: &mut [ValueInfoProto],
    prefix: &str,
    occupied: &BTreeSet<&str>,
    renames: &mut BTreeMap<String, String>,
) -> Result<BTreeMap<String, String>> {
    let mut bindings = BTreeMap::new();
    for (index, port) in ports.iter_mut().enumerate() {
        let alias = format!("{prefix}{index}");
        ensure!(
            !occupied.contains(alias.as_str()) && !renames.contains_key(alias.as_str()),
            "reserved decoder body alias"
        );
        let original = std::mem::replace(&mut port.name, alias.clone());
        ensure!(
            renames.insert(original.clone(), alias.clone()).is_none(),
            "duplicate decoder body alias"
        );
        bindings.insert(original, alias);
    }
    Ok(bindings)
}

pub(in crate::execution::compact_decoder) fn table(
    tensor: &onnx_protobuf::TensorProto,
    minimum_rows: usize,
) -> Result<Embeddings> {
    let [rows, columns] = *tensor.dims else {
        anyhow::bail!("expected rank-two decoder table")
    };
    let columns = usize::try_from(columns)?;
    ensure!(
        usize::try_from(rows)? >= minimum_rows && columns > 0,
        "incompatible decoder table shape"
    );
    let values = precision::float_values(tensor).map_err(anyhow::Error::msg)?;
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "nonfinite decoder table"
    );
    Ok(Embeddings { columns, values })
}

struct Ints<'a> {
    nodes: &'a BTreeMap<&'a str, &'a NodeProto>,
    weights: &'a BTreeMap<&'a str, &'a onnx_protobuf::TensorProto>,
    token: &'a str,
    reshaped_token: &'a str,
    token_shape: &'a [i64],
    logical_shape: Option<&'a [i64]>,
}

impl Ints<'_> {
    fn read(&self, name: &str, remaining: usize) -> Option<Vec<i64>> {
        let next = remaining.checked_sub(1)?;
        let read = |name| self.read(name, next);
        if name == LOGICAL_SHAPE {
            return Some(self.logical_shape?.to_vec());
        }
        if let Some(tensor) = self.weights.get(name) {
            return integers(tensor);
        }
        let node = self.nodes.get(name)?;
        match (node.op_type.as_str(), node.input.as_slice()) {
            ("Constant", []) => integers(
                node.attribute
                    .iter()
                    .find(|attr| attr.name == "value")?
                    .t
                    .as_ref()?,
            ),
            ("Identity", [input]) => read(input),
            ("Shape", [input])
                if (input == self.token || input == self.reshaped_token)
                    && node.attribute.is_empty() =>
            {
                Some(self.token_shape.to_vec())
            }
            ("Gather", [data, index]) if axis(node).unwrap_or(0) == 0 => {
                let index = read(index)?;
                let [index] = index.as_slice() else {
                    return None;
                };
                Some(vec![*read(data)?.get(usize::try_from(*index).ok()?)?])
            }
            ("Unsqueeze", [input, axes]) if read(axes)?.as_slice() == [0] => {
                let value = read(input)?;
                (value.len() == 1).then_some(value)
            }
            ("Add", [left, right]) => {
                let (left, right) = (read(left)?, read(right)?);
                let ([a], [b]) = (left.as_slice(), right.as_slice()) else {
                    return None;
                };
                Some(vec![a.checked_add(*b)?])
            }
            ("Concat", inputs) if axis(node) == Some(0) => {
                let rows = inputs
                    .iter()
                    .map(|name| read(name))
                    .collect::<Option<Vec<_>>>()?;
                Some(rows.into_iter().flatten().collect())
            }
            _ => None,
        }
    }
}

pub(in crate::execution::compact_decoder) fn keeps_token_shape(
    graph: &onnx_protobuf::GraphProto,
    token: &str,
    dimensions: &str,
    length: i64,
) -> bool {
    let nodes = graph
        .node
        .iter()
        .flat_map(|node| node.output.iter().map(move |port| (port.as_str(), node)))
        .collect();
    let weights = graph
        .initializer
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();
    let ints = Ints {
        nodes: &nodes,
        weights: &weights,
        token,
        reshaped_token: "",
        token_shape: &[1, length],
        logical_shape: None,
    };
    let resolved = ints.read(dimensions, 24);
    matches!(resolved.as_deref(), Some([1 | -1, size]) if *size == length)
        || resolved.as_deref() == Some(&[1, -1])
}

fn integers(tensor: &onnx_protobuf::TensorProto) -> Option<Vec<i64>> {
    if tensor.data_type != 7 || tensor.dims.len() > 1 || !tensor.external_data.is_empty() {
        return None;
    }
    if tensor.raw_data.is_empty() {
        return Some(tensor.int64_data.clone());
    }
    let (parts, tail) = tensor.raw_data.as_chunks::<8>();
    tail.is_empty()
        .then(|| parts.iter().copied().map(i64::from_le_bytes).collect())
}

pub struct Export {
    pub mil: PathBuf,
    pub onnx: PathBuf,
    // Keep the body and blob weights together until the loop compiler consumes them.
    _directory: tempfile::TempDir,
}

pub enum Precision {
    Source,
    Fp16,
    Fp16WithFullNorm,
}

/// Export a single complete CPU-only Core ML partition for the packed loop.
pub fn export_cpu(body: &Body, scratch: &Path, precision: Precision) -> Result<Export> {
    let workspace = tempfile::Builder::new()
        .prefix("coreml-cached-body-")
        .tempdir_in(scratch)?;
    let path = workspace.path().join("body.onnx");
    match precision {
        Precision::Source => fs::write(&path, &body.onnx)?,
        Precision::Fp16 | Precision::Fp16WithFullNorm => {
            let mut model = ModelProto::parse_from_bytes(&body.onnx)?;
            if matches!(precision, Precision::Fp16WithFullNorm) {
                precision::lower_private_fp16_with_full_norm(&mut model)?;
            } else {
                precision::lower_private_fp16(&mut model)?;
            }
            fs::write(&path, model.write_to_bytes()?)?;
        }
    }
    let cache = workspace.path().join("provider");
    fs::create_dir(&cache)?;
    let provider = CoreML::default()
        .with_model_format(ModelFormat::MLProgram)
        .with_compute_units(ComputeUnits::CPUOnly)
        .with_static_input_shapes(true)
        .with_model_cache_dir(cache.to_str().context("cached body path must be UTF-8")?)
        .build()
        .error_on_failure();
    let session = Session::builder()?
        .with_no_environment_execution_providers()
        .map_err(ort::Error::<()>::from)?
        .with_disable_cpu_fallback()
        .map_err(ort::Error::<()>::from)?
        .with_intra_threads(1)
        .map_err(ort::Error::<()>::from)?
        .with_optimization_level(GraphOptimizationLevel::Level1)
        .map_err(ort::Error::<()>::from)?
        .with_execution_providers([provider])
        .map_err(ort::Error::<()>::from)?
        .commit_from_file(&path)
        .context("export one complete Core ML cached body")?;
    ensure!(
        session.inputs().len() == body.input_names.len()
            && session.outputs().len() == body.output_names.len(),
        "Core ML body has an incompatible port count"
    );
    let mil = coreml_program::only_ort_partition(&cache)?
        .join(coreml_program::ORT_COMPILED)
        .join("model.mil");
    ensure!(mil.is_file(), "Core ML cached body has no MIL program");
    Ok(Export {
        mil,
        onnx: path,
        _directory: workspace,
    })
}
