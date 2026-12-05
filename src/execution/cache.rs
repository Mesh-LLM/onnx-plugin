//! Cache identity includes external tensor contents, not only an ONNX filename.
use anyhow::{Context, Result, ensure};
use onnx_protobuf::{
    AttributeProto, GraphProto, Message, ModelProto, NodeProto, SparseTensorProto, TensorProto,
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::File,
    io::Read,
    path::{Component, Path, PathBuf},
};

pub(crate) fn digest(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
pub(super) fn root() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("ONNX_ANE_CACHE_DIR") {
        return Ok(path.into());
    }
    Ok(dirs::cache_dir()
        .context("locate ONNX cache directory")?
        .join("mesh-onnx")
        .join("ane-v1"))
}
fn inspect(path: &Path) -> Result<(ModelProto, BTreeSet<String>, String)> {
    let bytes =
        std::fs::read(path).with_context(|| format!("read ONNX graph {}", path.display()))?;
    let model = ModelProto::parse_from_bytes(&bytes).context("read ONNX cache dependencies")?;
    let mut locations = BTreeSet::new();
    if let Some(graph) = model.graph.as_ref() {
        graph_locations(graph, &mut locations)?;
    }
    for function in &model.functions {
        nodes_locations(&function.node, &mut locations)?;
        for attribute in &function.attribute_proto {
            attribute_locations(attribute, &mut locations)?;
        }
    }
    for info in &model.training_info {
        for graph in [info.initialization.as_ref(), info.algorithm.as_ref()]
            .into_iter()
            .flatten()
        {
            graph_locations(graph, &mut locations)?;
        }
    }
    let mut hash = Sha256::new();
    hash.update(b"mesh-onnx-coreml-cache-v1");
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
    let parent = path.parent().context("graph has no directory")?;
    let mut buffer = [0u8; 65536];
    for location in &locations {
        hash.update((location.len() as u64).to_le_bytes());
        hash.update(location.as_bytes());
        let external = resolve_external(parent, location)?;
        let mut file = File::open(&external)
            .with_context(|| format!("open external ONNX tensor {}", external.display()))?;
        hash.update(file.metadata()?.len().to_le_bytes());
        loop {
            let count = file.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            hash.update(&buffer[..count]);
        }
    }
    Ok((model, locations, hex(&hash.finalize())))
}
/// ONNX external locations are confined to the model directory, including links.
fn resolve_external(base: &Path, location: &str) -> Result<PathBuf> {
    let relative = Path::new(location);
    ensure!(
        !location.is_empty()
            && relative
                .components()
                .all(|part| matches!(part, Component::Normal(_) | Component::CurDir)),
        "external ONNX location must be relative without parent traversal"
    );
    let base = if base.as_os_str().is_empty() {
        Path::new(".")
    } else {
        base
    };
    let base = base
        .canonicalize()
        .context("resolve ONNX model directory")?;
    let resolved = base
        .join(relative)
        .canonicalize()
        .context("resolve external ONNX tensor")?;
    ensure!(
        resolved.starts_with(&base) && resolved.is_file(),
        "external ONNX tensor must be a file inside its model directory"
    );
    Ok(resolved)
}

fn tensor_locations(tensor: &TensorProto, locations: &mut BTreeSet<String>) -> Result<()> {
    if tensor.data_location.value() == 1 {
        let location = tensor
            .external_data
            .iter()
            .find(|entry| entry.key == "location")
            .context("external ONNX tensor has no location")?;
        ensure!(
            !location.value.is_empty(),
            "external ONNX tensor location is empty"
        );
        locations.insert(location.value.clone());
    }
    Ok(())
}
fn sparse_locations(tensor: &SparseTensorProto, locations: &mut BTreeSet<String>) -> Result<()> {
    for tensor in [tensor.values.as_ref(), tensor.indices.as_ref()]
        .into_iter()
        .flatten()
    {
        tensor_locations(tensor, locations)?;
    }
    Ok(())
}
fn attribute_locations(attribute: &AttributeProto, locations: &mut BTreeSet<String>) -> Result<()> {
    if let Some(tensor) = attribute.t.as_ref() {
        tensor_locations(tensor, locations)?;
    }
    for tensor in &attribute.tensors {
        tensor_locations(tensor, locations)?;
    }
    if let Some(tensor) = attribute.sparse_tensor.as_ref() {
        sparse_locations(tensor, locations)?;
    }
    for tensor in &attribute.sparse_tensors {
        sparse_locations(tensor, locations)?;
    }
    if let Some(graph) = attribute.g.as_ref() {
        graph_locations(graph, locations)?;
    }
    for graph in &attribute.graphs {
        graph_locations(graph, locations)?;
    }
    Ok(())
}
fn nodes_locations(nodes: &[NodeProto], locations: &mut BTreeSet<String>) -> Result<()> {
    for node in nodes {
        for attribute in &node.attribute {
            attribute_locations(attribute, locations)?;
        }
    }
    Ok(())
}
fn graph_locations(graph: &GraphProto, locations: &mut BTreeSet<String>) -> Result<()> {
    for tensor in &graph.initializer {
        tensor_locations(tensor, locations)?;
    }
    for tensor in &graph.sparse_initializer {
        sparse_locations(tensor, locations)?;
    }
    nodes_locations(&graph.node, locations)
}

/// Core ML's ORT partition builder cannot resolve external initializers in some
/// graphs. Embed their exact bytes in a cached copy, keeping dtype/IO unchanged.
pub(super) fn prepare(path: &Path) -> Result<(PathBuf, String)> {
    let (mut model, locations, identity) = inspect(path)?;
    if locations.is_empty() {
        return Ok((path.to_owned(), identity));
    }
    let directory = root()?.join("embedded").join(&identity);
    std::fs::create_dir_all(&directory)?;
    let target = directory.join(path.file_name().context("graph has no filename")?);
    let checksum = target.with_extension("sha256");
    if let (Ok(expected), Ok(artifact)) =
        (std::fs::read_to_string(&checksum), std::fs::read(&target))
        && expected == digest(&artifact)
    {
        return Ok((target, identity));
    }
    let base = path.parent().context("graph has no directory")?;
    if let Some(graph) = model.graph.as_mut() {
        embed_graph(graph, base)?;
    }
    for function in &mut model.functions {
        embed_nodes(&mut function.node, base)?;
        for attribute in &mut function.attribute_proto {
            embed_attribute(attribute, base)?;
        }
    }
    for info in &mut model.training_info {
        for graph in [info.initialization.as_mut(), info.algorithm.as_mut()]
            .into_iter()
            .flatten()
        {
            embed_graph(graph, base)?;
        }
    }
    let artifact = model.write_to_bytes()?;
    atomic_write(&target, &artifact)?;
    atomic_write(&checksum, digest(&artifact).as_bytes())?;
    Ok((target, identity))
}
/// No node DCE: even inputs of dead nodes remain roots. Unsupported scopes or
/// opaque contracts leave the entire initializer list untouched.
fn prune_unused_initializers(model: &mut ModelProto) -> usize {
    let Some(roots) = flat_graph_references(model) else {
        return 0;
    };
    let Some(graph) = model.graph.as_mut() else {
        return 0;
    };
    let before = graph.initializer.len();
    graph
        .initializer
        .retain(|tensor| roots.contains(&tensor.name));
    before - graph.initializer.len()
}

/// Validate flat graph references before changing which values are retained.
fn flat_graph_references(model: &ModelProto) -> Option<BTreeSet<String>> {
    use onnx_protobuf::attribute_proto::AttributeType;
    let unknown =
        |fields: &protobuf::SpecialFields| fields.unknown_fields().iter().next().is_some();
    if !model.functions.is_empty()
        || !model.training_info.is_empty()
        || unknown(&model.special_fields)
    {
        return None;
    }
    let versions = model
        .opset_import
        .iter()
        .filter(|opset| opset.domain.is_empty() || opset.domain == "ai.onnx")
        .map(|opset| opset.version)
        .collect::<Vec<_>>();
    if versions.len() != 1
        || !(9..=23).contains(&versions[0])
        || model
            .opset_import
            .iter()
            .any(|opset| unknown(&opset.special_fields))
    {
        return None;
    }
    let graph = model.graph.as_ref()?;
    if !graph.sparse_initializer.is_empty()
        || !graph.quantization_annotation.is_empty()
        || unknown(&graph.special_fields)
    {
        return None;
    }
    let tensor_unsupported = |tensor: &TensorProto| {
        unknown(&tensor.special_fields)
            || tensor.segment.is_some()
            || tensor.data_location.value() != 0
            || !tensor.external_data.is_empty()
    };
    let mut known = BTreeSet::new();
    let mut roots = BTreeSet::new();
    for input in &graph.input {
        if input.name.is_empty() || !known.insert(input.name.clone()) {
            return None;
        }
        roots.insert(input.name.clone()); // Graph-input initializer defaults are overridable.
    }
    let mut initializers = BTreeSet::new();
    for tensor in &graph.initializer {
        if tensor.name.is_empty()
            || !initializers.insert(tensor.name.clone())
            || tensor_unsupported(tensor)
        {
            return None;
        }
        known.insert(tensor.name.clone());
    }
    for node in &graph.node {
        if !(node.domain.is_empty() || node.domain == "ai.onnx")
            || !node.overload.is_empty()
            || matches!(node.op_type.as_str(), "If" | "Loop" | "Scan")
            || unknown(&node.special_fields)
        {
            return None;
        }
        for name in node.input.iter().filter(|name| !name.is_empty()) {
            if !known.contains(name) {
                return None;
            } // Reject unresolved/forward/lexical input references.
            roots.insert(name.clone());
        }
        for name in node.output.iter().filter(|name| !name.is_empty()) {
            if !known.insert(name.clone()) {
                return None;
            } // Reject ambiguous producers/initializer collisions.
        }
        for attribute in &node.attribute {
            let Ok(kind) = attribute.type_.enum_value() else {
                return None;
            };
            if unknown(&attribute.special_fields)
                || !attribute.ref_attr_name.is_empty()
                || attribute.g.is_some()
                || !attribute.graphs.is_empty()
                || attribute.sparse_tensor.is_some()
                || !attribute.sparse_tensors.is_empty()
                || attribute.tp.is_some()
                || !attribute.type_protos.is_empty()
                || matches!(
                    kind,
                    AttributeType::UNDEFINED
                        | AttributeType::GRAPH
                        | AttributeType::GRAPHS
                        | AttributeType::SPARSE_TENSOR
                        | AttributeType::SPARSE_TENSORS
                        | AttributeType::TYPE_PROTO
                        | AttributeType::TYPE_PROTOS
                )
            {
                return None;
            }
            for tensor in attribute.t.as_ref().into_iter().chain(&attribute.tensors) {
                if tensor_unsupported(tensor) {
                    return None;
                }
                // Tensor-attribute names are separate scopes, but retaining any
                // exact collision also avoids disturbing descriptor associations.
                if !tensor.name.is_empty() {
                    roots.insert(tensor.name.clone());
                }
            }
        }
    }
    for output in &graph.output {
        if output.name.is_empty() || !known.contains(&output.name) {
            return None;
        }
        roots.insert(output.name.clone()); // An initializer itself can be a public output.
    }
    roots.extend(graph.value_info.iter().map(|value| value.name.clone()));
    Some(roots)
}

/// Keep only the dependencies of the outputs a private consumer reads.
fn project_outputs(model: &mut ModelProto, outputs: &[&str], retry_safe: bool) -> Option<usize> {
    if outputs.is_empty() || !retry_safe || flat_graph_references(model).is_none() {
        return None;
    }
    let graph = model.graph.as_mut()?;
    let declared = graph
        .output
        .iter()
        .map(|output| output.name.as_str())
        .collect::<BTreeSet<_>>();
    let requested = outputs.iter().copied().collect::<BTreeSet<_>>();
    if declared.len() != graph.output.len()
        || requested.len() != outputs.len()
        || requested.len() == declared.len()
        || !requested.is_subset(&declared)
    {
        return None;
    }

    let before = graph.node.len();
    let mut live = outputs
        .iter()
        .map(|name| (*name).to_owned())
        .collect::<BTreeSet<_>>();
    graph.node.reverse();
    graph.node.retain(|node| {
        if !node.output.iter().any(|name| live.contains(name)) {
            return false;
        }
        live.extend(node.input.iter().filter(|name| !name.is_empty()).cloned());
        live.extend(node.output.iter().filter(|name| !name.is_empty()).cloned());
        true
    });
    graph.node.reverse();
    graph
        .output
        .retain(|output| requested.contains(output.name.as_str()));
    live.extend(graph.input.iter().map(|input| input.name.clone()));
    graph.value_info.retain(|value| live.contains(&value.name));
    Some(before - graph.node.len())
}

pub(super) fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let mut file =
        tempfile::NamedTempFile::new_in(path.parent().context("cache path has no parent")?)?;
    file.write_all(bytes)?;
    file.persist(path).map_err(|e| e.error)?;
    Ok(())
}

/// Compiler preparation is selected from ONNX semantics, never from model names.
/// External tensors have already been embedded byte-exactly by `prepare`.
pub(super) fn prepare_ane(
    path: &Path,
    format: super::CoreMlFormat,
    outputs: &[&str],
) -> Result<(PathBuf, PathBuf, String, super::PreparationInfo, bool)> {
    const VERSION: &str = "generic-fp16-v1";
    let (embedded, source_identity) = prepare(path)?;
    let compiler = digest(
        &[
            include_bytes!("precision.rs").as_slice(),
            include_bytes!("cache.rs").as_slice(),
            include_bytes!("normalize.rs").as_slice(),
            include_bytes!("attention.rs").as_slice(),
            include_bytes!("skip_layer_norm.rs").as_slice(),
            include_bytes!("../execution.rs").as_slice(),
            include_bytes!("cpu.rs").as_slice(),
            include_bytes!("graph.rs").as_slice(),
            include_bytes!("layer_norm.rs").as_slice(),
            include_bytes!("long_attention.rs").as_slice(),
            include_bytes!("safety.rs").as_slice(),
        ]
        .concat(),
    );
    let base = format!("{VERSION}:{compiler}:{format:?}:{source_identity}");
    let identity = if outputs.is_empty() {
        digest(base.as_bytes())
    } else {
        digest(&serde_json::to_vec(&(base, outputs))?)
    };
    let directory = root()?.join("prepared").join(&identity);
    std::fs::create_dir_all(&directory)?;
    let target = directory.join(path.file_name().context("graph has no filename")?);
    let original = directory
        .join("source")
        .join(path.file_name().context("graph has no filename")?);
    let manifest_path = directory.join("preparation.json");
    if let (Ok(artifact), Ok(source), Ok(manifest)) = (
        std::fs::read(&target),
        std::fs::read(&original),
        std::fs::read(&manifest_path),
    ) && let Ok((expected, expected_source, info, attention_candidate)) =
        serde_json::from_slice::<(String, String, super::PreparationInfo, bool)>(&manifest)
        && expected == digest(&artifact)
        && expected_source == digest(&source)
    {
        return Ok((target, original, identity, info, attention_candidate));
    }
    let source_bytes = std::fs::read(embedded)?;
    let (mut model, info) = prepare_model(&source_bytes, format, false, outputs)?;

    model
        .metadata_props
        .retain(|entry| entry.key != "CACHE_KEY");
    model
        .metadata_props
        .push(onnx_protobuf::StringStringEntryProto {
            key: "CACHE_KEY".into(),
            value: identity.clone(),
            ..Default::default()
        });
    let attention_candidate = info.shape_specialization
        && matches!(format, super::CoreMlFormat::MlProgram)
        && super::long_attention::has_candidates(&model);
    let artifact = model.write_to_bytes()?;
    std::fs::create_dir_all(
        original
            .parent()
            .context("original snapshot has no directory")?,
    )?;
    atomic_write(&original, &source_bytes)?;
    atomic_write(&target, &artifact)?;
    atomic_write(
        &manifest_path,
        &serde_json::to_vec_pretty(&(
            digest(&artifact),
            digest(&source_bytes),
            &info,
            attention_candidate,
        ))?,
    )?;
    Ok((target, original, identity, info, attention_candidate))
}

fn prepare_model(
    bytes: &[u8],
    format: super::CoreMlFormat,
    guard_long_attention: bool,
    outputs: &[&str],
) -> Result<(ModelProto, super::PreparationInfo)> {
    let mut model = ModelProto::parse_from_bytes(bytes)?;
    let safety = super::safety::assess(&model);
    let projected = project_outputs(&mut model, outputs, safety.retry_safe);
    let control_flow = model.graph.as_ref().is_some_and(|graph| {
        graph.node.iter().any(|node| {
            matches!(node.op_type.as_str(), "If" | "Loop" | "Scan")
                || node
                    .attribute
                    .iter()
                    .any(|attribute| attribute.g.is_some() || !attribute.graphs.is_empty())
        })
    });
    let fused_norms = super::layer_norm::fuse_float32_layer_norm(&mut model)?;
    let lowered_attention = super::attention::lower_multi_head_attention(&mut model)?;
    let skip_norm_report = super::skip_layer_norm::lower_skip_layer_norm(&mut model)?;
    let lowered_skip_norms = skip_norm_report.lowered_nodes;
    let canonical_gathers = if matches!(format, super::CoreMlFormat::MlProgram) {
        super::normalize::canonicalize_negative_gather_indices(&mut model)
    } else {
        0
    };
    let normalized_nodes = fused_norms
        + lowered_attention
        + lowered_skip_norms
        + canonical_gathers
        + explicit_convolution_padding(&mut model)
        + super::normalize::lower_hardswish(&mut model)?;
    let mut info = super::PreparationInfo {
        source_graph_bytes: bytes.len(),
        normalized_nodes,
        precision: "original".into(),
        shape_specialization: !control_flow,
        retry_safe: safety.retry_safe,
        outputs_checkable: safety.outputs_checkable,
        ..Default::default()
    };
    if matches!(format, super::CoreMlFormat::MlProgram) {
        let report = if guard_long_attention {
            super::precision::lower_with_attention_guard(
                &mut model,
                &skip_norm_report.retained_values,
            )?
        } else if skip_norm_report.retained_values.is_empty() {
            super::precision::lower(&mut model)?
        } else {
            super::precision::lower_with_retained_values(
                &mut model,
                &skip_norm_report.retained_values,
            )?
        };
        info.transformed_nodes = report.converted_nodes;
        info.inserted_casts = report.inserted_casts;
        info.reasons = report.reasons;
        if lowered_skip_norms > 0 {
            info.reasons.push("Generic FP32 SkipLayerNormalization expansion with ordered residual/bias addition and FP32 normalization".into());
        }
        if lowered_attention > 0 {
            info.reasons.push("Generic FP32 rank3 MultiHeadAttention decomposition; masks, caches and unsupported contracts retained".into());
        }
        if fused_norms > 0 {
            info.reasons.push("ORT-targeted FP32 LayerNormalization fusion; original opset and public IO retained".into());
        }
        if report.converted_nodes > 0 {
            info.precision = "mixed_fp16".into();
        }
    }
    info.coreml_candidate = matches!(format, super::CoreMlFormat::NeuralNetwork)
        || !model.functions.is_empty()
        || !model.training_info.is_empty()
        || model.graph.as_ref().is_some_and(has_float16);
    if !info.coreml_candidate {
        info.reasons.push(
            "MLProgram has no FP16 computation; use original graph on optimized CPU directly"
                .into(),
        );
    }
    info.reasons.extend(safety.reasons);
    if canonical_gathers > 0 {
        info.reasons.push(format!(
            "Canonicalized negative constant indices on {canonical_gathers} statically bounded Gather operators"
        ));
    }
    if let Some(removed) = projected {
        info.reasons.push(format!(
            "Removed {removed} nodes outside the requested output dependencies"
        ));
    }
    // Eligibility/precision policy above stays unchanged; only remove serialized
    // storage proven unreferenced in a supported flat graph after lowering.
    let pruned = prune_unused_initializers(&mut model);
    if pruned > 0 {
        info.reasons.push(format!("Removed {pruned} explicitly unreferenced dense initializers from prepared serialization; public contracts and nodes retained"));
    }
    Ok((model, info))
}

pub(super) struct AttentionVariant {
    pub(super) path: PathBuf,
    pub(super) identity: String,
}

/// Probe shape-specific ONNX metadata once and cache the compiler's decision.
pub(super) fn specialize_long_attention(
    prepared: &Path,
    original: &Path,
    base_identity: &str,
    dimensions: &[(String, i64)],
    outputs: &[&str],
) -> Result<Option<AttentionVariant>> {
    let identity = digest(&serde_json::to_vec(&(
        "guarded-long-attention-v1",
        base_identity,
        ort::info(),
        dimensions,
    ))?);
    let directory = root()?.join("attention-specializations").join(&identity);
    std::fs::create_dir_all(&directory)?;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(directory.join("compile.lock"))?;
    lock.lock().context("lock long attention preparation")?;
    let path = directory.join(prepared.file_name().context("graph has no filename")?);
    let receipt = directory.join("prepared.json");
    if let Ok(bytes) = std::fs::read(&receipt) {
        match serde_json::from_slice::<Option<String>>(&bytes) {
            Ok(None) => return Ok(None),
            Ok(Some(expected))
                if std::fs::read(&path).is_ok_and(|bytes| digest(&bytes) == expected) =>
            {
                return Ok(Some(AttentionVariant { path, identity }));
            }
            _ => {}
        }
    }

    let eligible_outputs = {
        let bytes = std::fs::read(prepared).context("read prepared ONNX for long attention")?;
        let mut standard = ModelProto::parse_from_bytes(&bytes)?;
        super::long_attention::eligible_outputs(&mut standard, dimensions)?
    };
    if eligible_outputs.is_empty() {
        atomic_write(&receipt, b"null")?;
        return Ok(None);
    }

    let bytes = std::fs::read(original).context("read original ONNX for guarded attention")?;
    let (mut model, _) = prepare_model(&bytes, super::CoreMlFormat::MlProgram, true, outputs)?;
    if !super::long_attention::lower(&mut model, dimensions, &eligible_outputs)? {
        atomic_write(&receipt, b"null")?;
        return Ok(None);
    }
    model
        .metadata_props
        .retain(|entry| entry.key != "CACHE_KEY");
    model
        .metadata_props
        .push(onnx_protobuf::StringStringEntryProto {
            key: "CACHE_KEY".into(),
            value: identity.clone(),
            ..Default::default()
        });
    let bytes = model.write_to_bytes()?;
    atomic_write(&path, &bytes)?;
    atomic_write(&receipt, &serde_json::to_vec(&Some(digest(&bytes)))?)?;
    tracing::debug!(rewrites = eligible_outputs.len(), graph = %prepared.display(), "prepared guarded long attention specialization");
    Ok(Some(AttentionVariant { path, identity }))
}

/// ONNX defaults omitted Conv pads to zero. Make that default explicit for Core
/// ML compilers which require the MIL `pad` argument even for valid convolution.
fn has_float16(graph: &GraphProto) -> bool {
    let half_value = |value: &onnx_protobuf::ValueInfoProto| {
        match value.type_.as_ref().and_then(|t| t.value.as_ref()) {
            Some(onnx_protobuf::type_proto::Value::TensorType(t)) => {
                t.elem_type == 10 || t.elem_type == 0
            }
            _ => true, // Unknown/compound values can contain FP16; retain provider eligibility.
        }
    };
    !graph.sparse_initializer.is_empty()
        || graph
            .initializer
            .iter()
            .any(|tensor| tensor.data_type == 10)
        || graph
            .input
            .iter()
            .chain(&graph.output)
            .chain(&graph.value_info)
            .any(half_value)
        || graph.node.iter().any(|node| {
            (node.op_type == "Cast"
                && matches!(node.domain.as_str(), "" | "ai.onnx")
                && node
                    .attribute
                    .iter()
                    .any(|attr| attr.name == "to" && attr.i == 10))
                || node.attribute.iter().any(|attr| {
                    attr.sparse_tensor.is_some()
                        || !attr.sparse_tensors.is_empty()
                        || attr.tp.is_some()
                        || !attr.type_protos.is_empty()
                        || attr.t.as_ref().is_some_and(|tensor| tensor.data_type == 10)
                        || attr.tensors.iter().any(|tensor| tensor.data_type == 10)
                        || attr.g.as_ref().is_some_and(has_float16)
                        || attr.graphs.iter().any(has_float16)
                })
        })
}

fn explicit_convolution_padding(model: &mut ModelProto) -> usize {
    let Some(graph) = model.graph.as_mut() else {
        return 0;
    };
    let mut ranks = std::collections::BTreeMap::new();
    for value in graph
        .input
        .iter()
        .chain(&graph.output)
        .chain(&graph.value_info)
    {
        if let Some(onnx_protobuf::type_proto::Value::TensorType(tensor)) =
            value.type_.as_ref().and_then(|t| t.value.as_ref())
            && let Some(shape) = tensor.shape.as_ref()
            && !shape.dim.is_empty()
        {
            ranks.insert(value.name.as_str(), shape.dim.len());
        }
    }
    for tensor in &graph.initializer {
        ranks.insert(tensor.name.as_str(), tensor.dims.len());
    }
    let mut changed = 0;
    for node in &mut graph.node {
        if !matches!(node.domain.as_str(), "" | "ai.onnx")
            || node.op_type != "Conv"
            || node.attribute.iter().any(|a| a.name == "pads")
        {
            continue;
        }
        if node
            .attribute
            .iter()
            .any(|a| a.name == "auto_pad" && !matches!(a.s.as_slice(), b"" | b"NOTSET"))
        {
            continue;
        }
        let rank = node
            .attribute
            .iter()
            .find(|a| a.name == "kernel_shape")
            .map(|a| a.ints.len())
            .or_else(|| {
                node.input
                    .iter()
                    .take(2)
                    .find_map(|name| ranks.get(name.as_str()).and_then(|r| r.checked_sub(2)))
            });
        if let Some(rank) = rank.filter(|r| *r > 0) {
            node.attribute.push(AttributeProto {
                name: "pads".into(),
                ints: vec![0; rank * 2],
                type_: protobuf::EnumOrUnknown::new(
                    onnx_protobuf::attribute_proto::AttributeType::INTS,
                ),
                ..Default::default()
            });
            changed += 1;
        }
    }
    changed
}
fn embed_tensor(tensor: &mut TensorProto, base: &Path) -> Result<()> {
    use std::io::{Seek, SeekFrom};
    if tensor.data_location.value() != 1 {
        return Ok(());
    }
    let field = |name: &str| {
        tensor
            .external_data
            .iter()
            .find(|entry| entry.key == name)
            .map(|entry| entry.value.as_str())
    };
    let location = field("location").context("external tensor has no location")?;
    let mut file = File::open(resolve_external(base, location)?)?;
    let offset = field("offset")
        .map(str::parse::<u64>)
        .transpose()?
        .unwrap_or(0);
    let size = file.metadata()?.len();
    let length = field("length")
        .map(str::parse::<u64>)
        .transpose()?
        .unwrap_or(
            size.checked_sub(offset)
                .context("external tensor offset exceeds file")?,
        );
    ensure!(
        offset.checked_add(length).is_some_and(|end| end <= size),
        "external tensor range exceeds file"
    );
    let mut data = vec![0; usize::try_from(length).context("external tensor is too large")?];
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(&mut data)?;
    tensor.raw_data = data;
    tensor.external_data.clear();
    tensor.data_location = protobuf::EnumOrUnknown::from_i32(0);
    Ok(())
}
fn embed_sparse(tensor: &mut SparseTensorProto, base: &Path) -> Result<()> {
    for tensor in [tensor.values.as_mut(), tensor.indices.as_mut()]
        .into_iter()
        .flatten()
    {
        embed_tensor(tensor, base)?;
    }
    Ok(())
}
fn embed_attribute(attribute: &mut AttributeProto, base: &Path) -> Result<()> {
    if let Some(tensor) = attribute.t.as_mut() {
        embed_tensor(tensor, base)?;
    }
    for tensor in &mut attribute.tensors {
        embed_tensor(tensor, base)?;
    }
    if let Some(tensor) = attribute.sparse_tensor.as_mut() {
        embed_sparse(tensor, base)?;
    }
    for tensor in &mut attribute.sparse_tensors {
        embed_sparse(tensor, base)?;
    }
    if let Some(graph) = attribute.g.as_mut() {
        embed_graph(graph, base)?;
    }
    for graph in &mut attribute.graphs {
        embed_graph(graph, base)?;
    }
    Ok(())
}
fn embed_nodes(nodes: &mut [NodeProto], base: &Path) -> Result<()> {
    for node in nodes {
        for attribute in &mut node.attribute {
            embed_attribute(attribute, base)?;
        }
    }
    Ok(())
}
fn embed_graph(graph: &mut GraphProto, base: &Path) -> Result<()> {
    for tensor in &mut graph.initializer {
        embed_tensor(tensor, base)?;
    }
    for tensor in &mut graph.sparse_initializer {
        embed_sparse(tensor, base)?;
    }
    embed_nodes(&mut graph.node, base)
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_protobuf::{StringStringEntryProto, TensorProto};
    use protobuf::{EnumOrUnknown, MessageField};
    #[test]
    fn missing_convolution_padding_is_explicit_without_changing_other_modes() {
        let conv = NodeProto {
            op_type: "Conv".into(),
            attribute: vec![AttributeProto {
                name: "kernel_shape".into(),
                ints: vec![3, 3],
                type_: EnumOrUnknown::new(onnx_protobuf::attribute_proto::AttributeType::INTS),
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut same = conv.clone();
        same.attribute.push(AttributeProto {
            name: "auto_pad".into(),
            s: b"SAME_UPPER".to_vec(),
            type_: EnumOrUnknown::new(onnx_protobuf::attribute_proto::AttributeType::STRING),
            ..Default::default()
        });
        let mut custom = conv.clone();
        custom.domain = "example.custom".into();
        let mut explicit = conv.clone();
        explicit.attribute.push(AttributeProto {
            name: "pads".into(),
            ints: vec![1, 1, 1, 1],
            type_: EnumOrUnknown::new(onnx_protobuf::attribute_proto::AttributeType::INTS),
            ..Default::default()
        });
        let original = [same, custom, explicit];
        let mut model = ModelProto {
            graph: MessageField::some(GraphProto {
                node: std::iter::once(conv).chain(original.clone()).collect(),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(explicit_convolution_padding(&mut model), 1);
        let nodes = &model.graph.as_ref().unwrap().node;
        assert_eq!(
            nodes[0]
                .attribute
                .iter()
                .find(|a| a.name == "pads")
                .unwrap()
                .ints,
            [0, 0, 0, 0]
        );
        assert_eq!(&nodes[1..], &original);
        assert_eq!(explicit_convolution_padding(&mut model), 0);
    }
    #[test]
    fn default_tensor_storage_does_not_follow_inactive_external_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let mut tensor = TensorProto {
            data_type: 1,
            dims: vec![1],
            float_data: vec![2.0],
            external_data: vec![StringStringEntryProto {
                key: "location".into(),
                value: "../inactive.bin".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let original = tensor.clone();
        let mut locations = BTreeSet::new();
        tensor_locations(&tensor, &mut locations).unwrap();
        assert!(locations.is_empty());
        embed_tensor(&mut tensor, dir.path()).unwrap();
        assert_eq!(tensor, original);
    }

    #[test]
    fn external_locations_reject_traversal_absolute_and_symlink_escape() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("nested")).unwrap();
        std::fs::write(dir.path().join("nested/valid.bin"), b"ok").unwrap();
        let secret = outside.path().join("other.bin");
        std::fs::write(&secret, b"outside").unwrap();
        assert!(resolve_external(dir.path(), "nested/valid.bin").is_ok());
        assert!(resolve_external(dir.path(), "../other.bin").is_err());
        assert!(resolve_external(dir.path(), secret.to_str().unwrap()).is_err());
        assert!(resolve_external(dir.path(), "nested").is_err());
        std::os::unix::fs::symlink(&secret, dir.path().join("escape.bin")).unwrap();
        assert!(resolve_external(dir.path(), "escape.bin").is_err());
    }

    #[test]
    fn embedding_preserves_external_byte_ranges_and_rejects_bad_offsets() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = [
            99_f32.to_le_bytes(),
            1.5_f32.to_le_bytes(),
            (-2_f32).to_le_bytes(),
            100_f32.to_le_bytes(),
        ]
        .concat();
        std::fs::write(dir.path().join("weights.bin"), bytes).unwrap();
        let mut tensor = TensorProto {
            name: "weights".into(),
            data_type: 1,
            dims: vec![2],
            data_location: EnumOrUnknown::from_i32(1),
            external_data: [
                ("location", "weights.bin"),
                ("offset", "4"),
                ("length", "8"),
            ]
            .map(|(key, value)| StringStringEntryProto {
                key: key.into(),
                value: value.into(),
                ..Default::default()
            })
            .to_vec(),
            ..Default::default()
        };
        let mut bad = tensor.clone();
        bad.external_data[1].value = "99999".into();
        assert!(embed_tensor(&mut bad, dir.path()).is_err());
        embed_tensor(&mut tensor, dir.path()).unwrap();
        assert_eq!(tensor.data_type, 1);
        assert_eq!(tensor.dims, [2]);
        assert!(tensor.external_data.is_empty());
        assert_eq!(
            tensor.raw_data,
            [1.5_f32.to_le_bytes(), (-2_f32).to_le_bytes()].concat()
        );
    }

    #[test]
    fn external_weight_changes_invalidate_identity_even_in_nested_graphs() {
        let temp = tempfile::tempdir().unwrap();
        let tensor = TensorProto {
            name: "weight".into(),
            data_type: 1,
            dims: vec![1],
            data_location: EnumOrUnknown::from_i32(1),
            external_data: vec![StringStringEntryProto {
                key: "location".into(),
                value: "weights.bin".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let nested = GraphProto {
            initializer: vec![tensor],
            ..Default::default()
        };
        let model = ModelProto {
            graph: MessageField::some(GraphProto {
                node: vec![NodeProto {
                    attribute: vec![AttributeProto {
                        g: MessageField::some(nested),
                        ..Default::default()
                    }],
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let path = temp.path().join("model.onnx");
        std::fs::write(&path, model.write_to_bytes().unwrap()).unwrap();
        let weights = temp.path().join("weights.bin");
        std::fs::write(&weights, 1_f32.to_le_bytes()).unwrap();
        let first = inspect(&path).unwrap().2;
        assert_eq!(inspect(&path).unwrap().2, first);
        std::fs::write(&weights, 2_f32.to_le_bytes()).unwrap();
        assert_ne!(inspect(&path).unwrap().2, first);
        std::fs::remove_file(weights).unwrap();
        assert!(inspect(&path).is_err());
    }
}

#[cfg(test)]
mod prune_tests {
    use super::*;
    use onnx_protobuf::{
        FunctionProto, OperatorSetIdProto, TensorAnnotation, TypeProto, ValueInfoProto,
        attribute_proto::AttributeType, type_proto,
    };
    use protobuf::{EnumOrUnknown, MessageField};

    fn value(name: &str) -> ValueInfoProto {
        ValueInfoProto {
            name: name.into(),
            type_: MessageField::some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: 1,
                    ..Default::default()
                })),
                ..Default::default()
            }),
            ..Default::default()
        }
    }
    fn tensor(name: &str) -> TensorProto {
        TensorProto {
            name: name.into(),
            data_type: 1,
            dims: vec![2, 2],
            float_data: vec![0.25; 4],
            ..Default::default()
        }
    }
    fn node(op: &str, inputs: &[&str], output: &str) -> NodeProto {
        NodeProto {
            op_type: op.into(),
            input: inputs.iter().map(|s| (*s).into()).collect(),
            output: vec![output.into()],
            ..Default::default()
        }
    }
    fn fixture() -> ModelProto {
        ModelProto {
            ir_version: 10,
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: 20,
                ..Default::default()
            }],
            graph: MessageField::some(GraphProto {
                input: vec![value("x")],
                output: vec![value("y")],
                initializer: vec![
                    tensor("inside"),
                    tensor("projection"),
                    TensorProto {
                        name: "bias".into(),
                        dims: vec![2],
                        data_type: 1,
                        float_data: vec![0.1; 2],
                        ..Default::default()
                    },
                ],
                node: vec![
                    node("MatMul", &["x", "inside"], "hidden"),
                    node("Relu", &["hidden"], "activated"),
                    node("MatMul", &["activated", "projection"], "projected"),
                    node("Add", &["projected", "bias"], "y"),
                ],
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn output_projection_preserves_shared_dependencies_and_input_contract() {
        let mut model = fixture();
        let graph = model.graph.as_mut().unwrap();
        graph.input.push(value("unused_input"));
        graph.output.extend([value("activated"), value("hidden")]);
        graph.value_info.push(value("projected"));
        let expected_inputs = graph.input.clone();
        let expected_outputs = graph.output[1..].to_vec();
        let expected_nodes = graph.node[..2].to_vec();

        assert_eq!(
            project_outputs(&mut model, &["hidden", "activated"], true),
            Some(2)
        );
        assert_eq!(prune_unused_initializers(&mut model), 2);
        let graph = model.graph.as_ref().unwrap();
        assert_eq!(graph.input, expected_inputs);
        assert_eq!(graph.output, expected_outputs);
        assert_eq!(graph.node, expected_nodes);
        assert!(graph.value_info.is_empty());
    }

    #[test]
    fn output_projection_leaves_unproven_contracts_intact() {
        let mut model = fixture();
        model.graph.as_mut().unwrap().output.push(value("hidden"));
        let original = model.clone();
        for names in [
            &[][..],
            &["hidden", "hidden"],
            &["missing"],
            &["hidden", "y"],
        ] {
            assert_eq!(project_outputs(&mut model, names, true), None);
            assert_eq!(model, original);
        }
        assert_eq!(project_outputs(&mut model, &["hidden"], false), None);
        assert_eq!(model, original);
        model.graph.as_mut().unwrap().node[0].input[0] = "unresolved".into();
        let unresolved = model.clone();
        assert_eq!(project_outputs(&mut model, &["hidden"], true), None);
        assert_eq!(model, unresolved);
    }

    #[test]
    fn precision_alias_cleanup_only_removes_the_now_unused_fp32_storage() -> Result<()> {
        let mut prepared = fixture();
        let report = super::super::precision::lower(&mut prepared)?;
        assert_eq!(report.converted_nodes, 2);
        assert_eq!(report.converted_initializers, 1);
        assert!(
            prepared
                .graph
                .as_ref()
                .unwrap()
                .initializer
                .iter()
                .any(|t| t.name == "inside")
        );
        let mut expected = prepared.clone();
        expected
            .graph
            .as_mut()
            .unwrap()
            .initializer
            .retain(|t| t.name != "inside");
        assert_eq!(prune_unused_initializers(&mut prepared), 1);
        assert_eq!(prepared, expected); // Every node, attribute, public declaration, dtype and remaining tensor unchanged.
        assert_eq!(prune_unused_initializers(&mut prepared), 0);
        Ok(())
    }

    #[test]
    fn public_overridable_metadata_attribute_and_dead_node_references_remain_roots() {
        let mut model = fixture();
        let graph = model.graph.as_mut().unwrap();
        graph.initializer.extend([
            tensor("overridable"),
            tensor("public_tensor"),
            tensor("metadata_tensor"),
            tensor("attribute_tensor"),
            tensor("dead_node_weight"),
            tensor("unused"),
        ]);
        graph.input.push(value("overridable"));
        graph.output.push(value("public_tensor"));
        graph.value_info.push(value("metadata_tensor"));
        graph
            .node
            .push(node("Identity", &["dead_node_weight"], "dead_value"));
        let mut constant = node("Constant", &[], "dead_constant");
        constant.attribute.push(AttributeProto {
            name: "value".into(),
            type_: EnumOrUnknown::new(AttributeType::TENSOR),
            t: MessageField::some(tensor("attribute_tensor")),
            ..Default::default()
        });
        graph.node.push(constant);
        let mut expected = model.clone();
        expected
            .graph
            .as_mut()
            .unwrap()
            .initializer
            .retain(|t| t.name != "unused");
        assert_eq!(prune_unused_initializers(&mut model), 1);
        assert_eq!(model, expected);
    }

    #[test]
    fn lexical_subgraph_capture_is_never_pruned() {
        let mut model = fixture();
        let graph = model.graph.as_mut().unwrap();
        graph.initializer.push(tensor("captured"));
        let mut condition = value("condition");
        if let Some(type_proto::Value::TensorType(t)) = &mut condition.type_.as_mut().unwrap().value
        {
            t.elem_type = 9;
        }
        graph.input.push(condition);
        let branch = GraphProto {
            node: vec![node("Identity", &["captured"], "branch_output")],
            output: vec![value("branch_output")],
            ..Default::default()
        };
        let mut control = node("If", &["condition"], "conditional_output");
        for name in ["then_branch", "else_branch"] {
            control.attribute.push(AttributeProto {
                name: name.into(),
                type_: EnumOrUnknown::new(AttributeType::GRAPH),
                g: MessageField::some(branch.clone()),
                ..Default::default()
            });
        }
        graph.node.push(control);
        let before = model.clone();
        assert_eq!(prune_unused_initializers(&mut model), 0);
        assert_eq!(model, before);
    }

    #[test]
    fn unsupported_or_ambiguous_contracts_leave_every_initializer_unchanged() {
        let variants: [fn(&mut ModelProto); 15] = [
            |m| {
                m.functions.push(FunctionProto {
                    name: "IdentityFunction".into(),
                    domain: "local.test".into(),
                    input: vec!["arg".into()],
                    output: vec!["ret".into()],
                    node: vec![node("Identity", &["arg"], "ret")],
                    opset_import: m.opset_import.clone(),
                    ..Default::default()
                })
            },
            |m| m.training_info.push(Default::default()),
            |m| {
                m.graph
                    .as_mut()
                    .unwrap()
                    .sparse_initializer
                    .push(SparseTensorProto {
                        dims: vec![2],
                        values: MessageField::some(TensorProto {
                            name: "sparse".into(),
                            data_type: 1,
                            dims: vec![1],
                            float_data: vec![1.0],
                            ..Default::default()
                        }),
                        indices: MessageField::some(TensorProto {
                            data_type: 7,
                            dims: vec![1],
                            int64_data: vec![0],
                            ..Default::default()
                        }),
                        ..Default::default()
                    })
            },
            |m| {
                m.graph.as_mut().unwrap().initializer.push(tensor("scale"));
                m.graph
                    .as_mut()
                    .unwrap()
                    .quantization_annotation
                    .push(TensorAnnotation {
                        tensor_name: "inside".into(),
                        quant_parameter_tensor_names: vec![onnx_protobuf::StringStringEntryProto {
                            key: "SCALE_TENSOR".into(),
                            value: "scale".into(),
                            ..Default::default()
                        }],
                        ..Default::default()
                    });
            },
            |m| m.graph.as_mut().unwrap().node[0].domain = "opaque.test".into(),
            |m| m.graph.as_mut().unwrap().node[0].overload = "opaque".into(),
            |m| {
                m.graph.as_mut().unwrap().initializer[0].data_location =
                    EnumOrUnknown::new(onnx_protobuf::tensor_proto::DataLocation::EXTERNAL)
            },
            |m| {
                m.graph.as_mut().unwrap().initializer[0].external_data.push(
                    onnx_protobuf::StringStringEntryProto {
                        key: "location".into(),
                        value: "weights.bin".into(),
                        ..Default::default()
                    },
                )
            },
            |m| m.special_fields.mut_unknown_fields().add_varint(999, 1),
            |m| {
                m.graph.as_mut().unwrap().node[0]
                    .attribute
                    .push(AttributeProto {
                        name: "graphs".into(),
                        type_: EnumOrUnknown::new(AttributeType::GRAPHS),
                        graphs: vec![GraphProto::default()],
                        ..Default::default()
                    })
            },
            |m| {
                m.graph.as_mut().unwrap().node[0]
                    .attribute
                    .push(AttributeProto {
                        name: "sparse_value".into(),
                        type_: EnumOrUnknown::new(AttributeType::SPARSE_TENSOR),
                        sparse_tensor: MessageField::some(SparseTensorProto::default()),
                        ..Default::default()
                    })
            },
            |m| {
                m.graph.as_mut().unwrap().node[0]
                    .special_fields
                    .mut_unknown_fields()
                    .add_varint(999, 1)
            },
            |m| m.graph.as_mut().unwrap().initializer.push(tensor("inside")),
            |m| m.graph.as_mut().unwrap().node[0].input[0] = "unresolved".into(),
            |m| {
                m.graph.as_mut().unwrap().node[0]
                    .attribute
                    .push(AttributeProto {
                        name: "referenced".into(),
                        ref_attr_name: "bound_by_function".into(),
                        type_: EnumOrUnknown::new(AttributeType::FLOAT),
                        ..Default::default()
                    })
            },
        ];
        for variant in variants {
            let mut model = fixture();
            model
                .graph
                .as_mut()
                .unwrap()
                .initializer
                .push(tensor("unused"));
            variant(&mut model);
            let before = model.clone();
            assert_eq!(prune_unused_initializers(&mut model), 0);
            assert_eq!(model, before);
        }
    }
}
