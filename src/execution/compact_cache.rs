//! Specialize and load prefix-bounded attention through ONNX Runtime's Core ML provider.

use std::{
    collections::{BTreeMap, VecDeque},
    fs,
    path::{Component, Path, PathBuf},
    sync::OnceLock,
};

use anyhow::{Context, Result, ensure};
use ort::{
    session::{Session, SessionInputs},
    value::{Outlet, TensorElementType, ValueType},
};
use serde::{Deserialize, Serialize};

use super::{GraphOptions, SessionOptions, cache, compact_attention, coreml_program};
use compact_attention::PrefixGuard;
use coreml_program::{ORT_COMPILED as COMPILED, ORT_MODEL as MODEL, only_ort_partition};

const MAX_VARIANTS: usize = 8;

pub(super) struct Source<'a> {
    pub options: &'a SessionOptions,
    pub coreml_cpu_only: bool,
    pub graph: GraphOptions,
    pub path: &'a Path,
    pub identity: &'a str,
}

pub(super) struct Runtime {
    mask_inputs: Vec<usize>,
    loaded: VecDeque<Loaded>,
    rejected: VecDeque<String>,
    pub calls: u64,
}

struct Loaded {
    dimensions: Vec<(String, i64)>,
    mask_index: usize,
    guard: PrefixGuard,
    session: Session,
}

impl Runtime {
    pub(super) fn new(inputs: &[Outlet]) -> Option<Self> {
        let mask_inputs: Vec<_> = inputs
            .iter()
            .enumerate()
            .filter_map(|(index, input)| match input.dtype() {
                ValueType::Tensor {
                    ty: TensorElementType::Int64,
                    shape,
                    ..
                } if shape.len() == 2 => Some(index),
                _ => None,
            })
            .collect();
        (!mask_inputs.is_empty()).then_some(Self {
            mask_inputs,
            loaded: VecDeque::new(),
            rejected: VecDeque::new(),
            calls: 0,
        })
    }

    pub(super) fn sessions(&mut self) -> impl Iterator<Item = &mut Session> {
        self.loaded.iter_mut().map(|entry| &mut entry.session)
    }

    pub(super) fn len(&self) -> usize {
        self.loaded.len()
    }

    pub(super) fn select<const N: usize>(
        &mut self,
        source: Source<'_>,
        dimensions: &[(String, i64)],
        inputs: &[Outlet],
        values: &SessionInputs<'_, '_, N>,
    ) -> Option<()> {
        // A nonempty dimension binding means every input shape was checked and
        // all dynamic dimensions have consistent positive symbolic values.
        if dimensions.is_empty() {
            return None;
        }
        if let Some(index) = self.loaded.iter().position(|entry| {
            entry.dimensions == dimensions
                && super::graph::input_value(values, inputs, entry.mask_index)
                    .and_then(|value| value.try_extract_tensor::<i64>().ok())
                    .is_some_and(|(shape, data)| entry.guard.matches(shape, data))
        }) {
            let entry = self.loaded.remove(index)?;
            self.loaded.push_back(entry);
        } else {
            let entry = self.load(source, dimensions, inputs, values)?;
            if self.loaded.len() == MAX_VARIANTS {
                self.loaded.pop_front();
            }
            self.loaded.push_back(entry);
        }
        self.calls += 1;
        Some(())
    }

    pub(super) fn selected(&mut self) -> Option<&mut Session> {
        self.loaded.back_mut().map(|entry| &mut entry.session)
    }

    fn load<const N: usize>(
        &mut self,
        source: Source<'_>,
        dimensions: &[(String, i64)],
        inputs: &[Outlet],
        values: &SessionInputs<'_, '_, N>,
    ) -> Option<Loaded> {
        let mut guards = Vec::new();
        let mut masks = BTreeMap::new();
        for &index in &self.mask_inputs {
            let name = inputs[index].name();
            if let Some((shape, data)) = super::graph::input_value(values, inputs, index)
                .and_then(|value| value.try_extract_tensor::<i64>().ok())
                && let Some(guard) = compact_attention::prefix_guard(name, shape, data)
            {
                guards.push(guard);
                masks.insert(name.to_owned(), data.to_vec());
            }
        }
        if guards.is_empty() {
            return None;
        }
        let key = variant_key(&source, dimensions, &guards).ok()?;
        if self.rejected.contains(&key) {
            return None;
        }
        let shapes = inputs
            .iter()
            .enumerate()
            .map(|(index, input)| {
                let value = super::graph::input_value(values, inputs, index)?;
                Some((
                    input.name().to_owned(),
                    value.dtype().tensor_shape()?.to_vec(),
                ))
            })
            .collect::<Option<BTreeMap<_, _>>>()?;
        match open(&source, &key, &guards, &shapes, &masks) {
            Ok(Some((guard, session))) => {
                let mask_index = inputs
                    .iter()
                    .position(|input| input.name() == guard.input)?;
                return Some(Loaded {
                    dimensions: dimensions.to_vec(),
                    mask_index,
                    guard,
                    session,
                });
            }
            Ok(None) => {}
            Err(error) => {
                tracing::debug!(%error, "could not load compact attention specialization")
            }
        }
        if self.rejected.len() == MAX_VARIANTS {
            self.rejected.pop_front();
        }
        self.rejected.push_back(key);
        None
    }
}

fn variant_key(
    source: &Source<'_>,
    dimensions: &[(String, i64)],
    guards: &[PrefixGuard],
) -> Result<String> {
    static COMPILER: OnceLock<String> = OnceLock::new();
    let compiler = COMPILER.get_or_init(|| {
        cache::digest(
            &[
                include_bytes!("compact_cache.rs").as_slice(),
                include_bytes!("compact_attention.rs").as_slice(),
                include_bytes!("coreml_program.rs").as_slice(),
                include_bytes!("coreml_program/wire.proto").as_slice(),
                include_bytes!("coreml_program/compile.rs").as_slice(),
            ]
            .concat(),
        )
    });
    Ok(cache::digest(&serde_json::to_vec(&(
        compiler,
        source.identity,
        source.graph,
        ort::info(),
        dimensions,
        guards,
    ))?))
}

#[derive(Deserialize, Serialize)]
struct Ready {
    guard: PrefixGuard,
    graph_digest: String,
    partition: PathBuf,
    compiled_digest: String,
    model_digest: String,
}

impl Ready {
    fn verify(&self, graph: &Path, provider: &Path, guards: &[PrefixGuard]) -> Result<()> {
        ensure!(
            guards.contains(&self.guard),
            "cached attention guard changed"
        );
        ensure!(
            file_digest(graph)? == self.graph_digest,
            "cached attention graph changed"
        );
        self.verify_partition(provider)
    }

    fn verify_partition(&self, provider: &Path) -> Result<()> {
        ensure!(
            self.partition
                .components()
                .all(|part| matches!(part, Component::Normal(_)))
        );
        let partition = only_ort_partition(provider)?;
        ensure!(
            partition == provider.join(&self.partition),
            "Core ML partition path changed"
        );
        ensure!(
            file_digest(&partition.join(MODEL))? == self.model_digest,
            "cached MLProgram changed"
        );
        ensure!(
            compiled_digest(&partition.join(COMPILED))? == self.compiled_digest,
            "cached Core ML binary changed"
        );
        Ok(())
    }
}

fn open(
    source: &Source<'_>,
    key: &str,
    guards: &[PrefixGuard],
    shapes: &BTreeMap<String, Vec<i64>>,
    masks: &BTreeMap<String, Vec<i64>>,
) -> Result<Option<(PrefixGuard, Session)>> {
    let policy = if source.coreml_cpu_only {
        "cpu"
    } else {
        "requested"
    };
    let directory = cache::root()?
        .join("compact-attention")
        .join(key)
        .join(policy);
    fs::create_dir_all(&directory)?;
    let directory = directory.canonicalize()?;
    let lock = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(directory.join("prepare.lock"))?;
    lock.lock().context("lock compact attention cache")?;
    let graph = directory.join("graph.onnx");
    let provider = directory.join("ort");
    let marker = directory.join("ready.json");
    let ready = if let Ok(ready) = fs::read(&marker)
        .and_then(|bytes| serde_json::from_slice::<Ready>(&bytes).map_err(std::io::Error::from))
        && ready.verify(&graph, &provider, guards).is_ok()
    {
        ready
    } else {
        let Some(candidate) = compact_attention::prepare(&fs::read(source.path)?, shapes, masks)?
        else {
            return Ok(None);
        };
        if provider.try_exists()? {
            fs::remove_dir_all(&provider)?;
        }
        cache::atomic_write(&graph, &candidate.onnx)?;
        // ORT exports the private graph with a representable placeholder
        // epsilon. Only the native rewrite's compiled partition can execute.
        let export = SessionOptions {
            diagnostics: None,
            ..source.options.clone()
        };
        drop(export.build_session_in(
            &graph,
            &[],
            source.graph,
            Some(key),
            Some(&provider),
            source.coreml_cpu_only,
        )?);
        let partition = only_ort_partition(&provider)?;
        rewrite_partition(&partition, &candidate.manifest.epsilons)?;
        Ready {
            guard: candidate.manifest.guard,
            graph_digest: cache::digest(&candidate.onnx),
            partition: partition.strip_prefix(&provider)?.to_owned(),
            compiled_digest: compiled_digest(&partition.join(COMPILED))?,
            model_digest: file_digest(&partition.join(MODEL))?,
        }
    };
    let session = source.options.build_session_in(
        &graph,
        &[],
        source.graph,
        Some(key),
        Some(&provider),
        source.coreml_cpu_only,
    )?;
    ready.verify_partition(&provider)?;
    cache::atomic_write(&marker, &serde_json::to_vec(&ready)?)?;
    tracing::debug!(
        prefix = ready.guard.prefix,
        "loaded guarded compact attention specialization"
    );
    Ok(Some((ready.guard, session)))
}

fn rewrite_partition(partition: &Path, epsilons: &BTreeMap<String, f32>) -> Result<()> {
    let model = partition.join(MODEL);
    let (rewritten, _) = coreml_program::lower(
        &fs::read(&model)?,
        epsilons,
        compact_attention::EXPORT_SCALE,
    )?;
    let staging = tempfile::tempdir_in(partition)?;
    let package = staging.path().join("model.mlpackage");
    fs::create_dir(&package)?;
    for relative in regular_files(partition, Path::new("Data"), 0)? {
        let target = package.join(&relative);
        fs::create_dir_all(target.parent().context("model file has no parent")?)?;
        if relative == Path::new(MODEL) {
            fs::write(target, &rewritten)?;
        } else {
            fs::copy(partition.join(relative), target)?;
        }
    }
    fs::copy(
        partition.join("Manifest.json"),
        package.join("Manifest.json"),
    )?;
    let compiled = staging.path().join(COMPILED);
    coreml_program::compile_package(&package, &compiled)?;
    let target = partition.join(COMPILED);
    fs::remove_dir_all(&target)?;
    fs::rename(compiled, target)?;
    cache::atomic_write(&model, &rewritten)?;
    Ok(())
}

fn file_digest(path: &Path) -> Result<String> {
    ensure!(
        fs::symlink_metadata(path)?.file_type().is_file(),
        "expected a regular Core ML cache file"
    );
    Ok(cache::digest(&fs::read(path)?))
}

fn compiled_digest(directory: &Path) -> Result<String> {
    let mut files = regular_files(directory, Path::new(""), 0)?;
    ensure!(
        files.iter().any(|p| p == Path::new("coremldata.bin")),
        "missing compiled Core ML data"
    );
    files.sort();
    let digests = files
        .into_iter()
        .map(|relative| {
            let digest = file_digest(&directory.join(&relative))?;
            Ok((relative, digest))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(cache::digest(&serde_json::to_vec(&digests)?))
}

fn regular_files(root: &Path, relative: &Path, depth: usize) -> Result<Vec<PathBuf>> {
    ensure!(
        depth <= 6
            && fs::symlink_metadata(root.join(relative))?
                .file_type()
                .is_dir(),
        "unexpected Core ML package directory"
    );
    let mut files = Vec::new();
    for entry in fs::read_dir(root.join(relative))? {
        let entry = entry?;
        let path = relative.join(entry.file_name());
        let kind = entry.file_type()?;
        if kind.is_dir() {
            files.extend(regular_files(root, &path, depth + 1)?);
        } else {
            ensure!(kind.is_file(), "unexpected Core ML package entry");
            files.push(path);
        }
    }
    Ok(files)
}
