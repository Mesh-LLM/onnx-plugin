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
fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let mut file =
        tempfile::NamedTempFile::new_in(path.parent().context("cache path has no parent")?)?;
    file.write_all(bytes)?;
    file.persist(path).map_err(|e| e.error)?;
    Ok(())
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
