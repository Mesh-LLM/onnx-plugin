use std::{
    fs,
    num::NonZeroUsize,
    path::{Path, PathBuf},
};

use half::f16;
use ort::{
    session::{SessionInputValue, builder::GraphOptimizationLevel},
    value::{DynValue, Tensor},
};
use serde::Deserialize;

use super::*;
use crate::execution::direct_ane;

const BLOCK_STEPS: NonZeroUsize = NonZeroUsize::new(8).unwrap();

enum NativeScores {
    Logits(Vec<f32>),
    Verified(Vec<usize>),
}

struct NativeReplay {
    scores: NativeScores,
    caches: Vec<Vec<f32>>,
    steps: usize,
}

fn native_backend() -> Result<direct_ane::Backend> {
    #[cfg(target_arch = "aarch64")]
    {
        Ok(direct_ane::Backend::bundled())
    }
    #[cfg(not(target_arch = "aarch64"))]
    anyhow::bail!("decoder block replay requires Apple Silicon")
}

fn verified_prefix(
    exact: &[f32],
    draft: &[f32],
    allowed: &[usize],
    eos: usize,
) -> Result<Vec<usize>> {
    let mut tokens = Vec::new();
    let ordinal = |value: f32| -> Result<usize> {
        ensure!(
            value.is_finite()
                && value >= 0.0
                && value.fract() == 0.0
                && value < packed::block::PAGE as f32,
            "invalid verifier token coordinate"
        );
        Ok(value as usize)
    };
    for ([page, slot], proposal) in exact
        .as_chunks::<2>()
        .0
        .iter()
        .zip(draft.as_chunks::<2>().0)
    {
        let index = ordinal(*page)? * packed::block::PAGE + ordinal(*slot)?;
        let token = *allowed
            .get(index)
            .context("verifier selected an ineligible token")?;
        tokens.push(token);
        if [*page, *slot] != *proposal || token == eos {
            break;
        }
    }
    ensure!(!tokens.is_empty(), "empty verified decoder block");
    Ok(tokens)
}

#[derive(Deserialize)]
struct Fixture {
    decoder: PathBuf,
    weighted_reference: PathBuf,
    hidden: String,
    cross: Vec<(String, String)>,
    growing: Vec<(Binding, Binding)>,
    cases: BTreeMap<String, Replay>,
}

#[derive(Deserialize)]
struct Binding {
    input: String,
    output: String,
}

impl Binding {
    fn bank(&self) -> Bank<'_> {
        Bank {
            input: &self.input,
            output: &self.output,
        }
    }
}

#[derive(Deserialize)]
struct Replay {
    inputs: Vec<Input>,
    tokens: Vec<i64>,
    allowed: PathBuf,
    capacity: usize,
    width: usize,
}

#[derive(Deserialize)]
struct Input {
    name: String,
    #[serde(rename = "type")]
    kind: String,
    shape: Vec<usize>,
    file: PathBuf,
}

fn decode<T, const N: usize>(path: &Path, read: impl Fn([u8; N]) -> T) -> Result<Vec<T>> {
    let bytes = fs::read(path)?;
    let (parts, tail) = bytes.as_chunks::<N>();
    ensure!(tail.is_empty(), "malformed decoder fixture buffer");
    Ok(parts.iter().copied().map(read).collect())
}

fn winner(scores: &[f32], mask: &[i32]) -> Option<usize> {
    scores
        .iter()
        .zip(mask)
        .enumerate()
        .filter(|(_, (score, flag))| score.is_finite() && **flag != 0)
        .max_by(|(_, (left, _)), (_, (right, _))| left.total_cmp(right))
        .map(|(index, _)| index)
}

fn rms(a: &[f32], b: &[f32]) -> f64 {
    let (squares, total) = a
        .iter()
        .zip(b)
        .fold((0., 0.), |(squares, total), (&a, &b)| {
            let (a, b) = (f64::from(a), f64::from(b));
            (squares + (a - b).powi(2), total + b.powi(2))
        });
    (squares / total.max(f64::MIN_POSITIVE)).sqrt()
}

#[test]
#[ignore = "requires the original bundled decoder and the registered token and audio fixture"]
fn fixed_capacity_cached_step_preserves_visible_attention() -> Result<()> {
    let root = PathBuf::from(
        std::env::var_os("ONNX_CACHED_STEP_FIXTURE")
            .context("missing cached-step replay directory")?,
    );
    let fixture: Fixture = serde_json::from_slice(&fs::read(root.join("fixture.json"))?)?;
    let original = fs::read(&fixture.decoder)?;
    let cross: Vec<_> = fixture
        .cross
        .iter()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect();
    let growing: Vec<_> = fixture
        .growing
        .iter()
        .map(|(key, value)| (key.bank(), value.bank()))
        .collect();
    let weighted = super::super::prepare(&original, &fixture.hidden, &cross)?
        .context("decoder compact attention ineligible")?;
    let cpu = || -> Result<_> {
        Ok(crate::execution::cpu_session_builder()?
            .with_intra_threads(1)
            .map_err(ort::Error::<()>::from)?
            .with_optimization_level(GraphOptimizationLevel::Level1)
            .map_err(ort::Error::<()>::from)?)
    };
    let mut reference = cpu()?.commit_from_file(&fixture.weighted_reference)?;
    for (case, replay) in fixture.cases {
        let config = Spec {
            token: "input_ids",
            logits: "logits",
            self_attention: &growing,
            cross_attention: &cross,
            encoder_width: replay.width,
            capacity: replay.capacity,
        };
        let candidate = prepare(&weighted, &config)
            .with_context(|| format!("compile bounded step for {case}"))?;
        if let Some(dump) = std::env::var_os("ONNX_CACHED_STEP_EXPORT_DIR") {
            let output = Path::new(&dump).join(format!("{case}.onnx"));
            fs::write(output, &candidate.onnx)?;
        }
        let [batch, heads, capacity, depth] = candidate.manifest.cache_shape;
        assert_eq!(candidate.manifest.attention_sites, growing.len());
        let mut bounded = cpu()?.commit_from_memory(&candidate.onnx)?;
        let detached = body::prepare(&candidate, config.token, config.logits)
            .with_context(|| format!("lift registered decoder tables for {case}"))?;
        let mut body_cpu = cpu()?.commit_from_memory(&detached.onnx)?;
        let scratch = tempfile::tempdir()?;
        let exported = body::export_cpu(&detached, scratch.path(), body::Precision::Source)
            .with_context(|| format!("export detached decoder for {case} on {}", ort::info()))?;
        let append = body::prepare_append(&candidate, config.token, config.logits, BLOCK_STEPS)
            .with_context(|| format!("derive the append-only decoder for {case}"))?;
        let mut append_cpu = cpu()?.commit_from_memory(&append.onnx)?;
        let append_export = body::export_cpu(&append, scratch.path(), body::Precision::Fp16)
            .with_context(|| format!("export the append-only decoder for {case}"))?;
        if let Some(dump) = std::env::var_os("ONNX_CACHED_STEP_EXPORT_DIR") {
            fs::write(
                Path::new(&dump).join(format!("{case}-append.onnx")),
                &append.onnx,
            )?;
            save_body(
                &Path::new(&dump).join(format!("{case}-body")),
                &detached,
                &exported,
                &candidate.manifest,
            )?;
            let half = body::export_cpu(&detached, scratch.path(), body::Precision::Fp16)
                .with_context(|| format!("export FP16 decoder body for {case}"))?;
            save_body(
                &Path::new(&dump).join(format!("{case}-body-fp16")),
                &detached,
                &half,
                &candidate.manifest,
            )?;
        }
        let bounded_inputs: Vec<_> = bounded
            .inputs()
            .iter()
            .map(|outlet| outlet.name().to_owned())
            .collect();
        let mut state = BTreeMap::<String, DynValue>::new();
        for entry in replay.inputs {
            let value = match entry.kind.as_str() {
                "float32" => {
                    Tensor::from_array((entry.shape, decode(&entry.file, f32::from_le_bytes)?))?
                        .into_dyn()
                }
                "int64" => {
                    Tensor::from_array((entry.shape, decode(&entry.file, i64::from_le_bytes)?))?
                        .into_dyn()
                }
                "bool" => Tensor::from_array((
                    entry.shape,
                    fs::read(entry.file)?
                        .into_iter()
                        .map(|v| v != 0)
                        .collect::<Vec<_>>(),
                ))?
                .into_dyn(),
                other => anyhow::bail!("unknown fixture input dtype {other}"),
            };
            state.insert(entry.name, value);
        }
        let mut fixed = BTreeMap::<String, DynValue>::new();
        let mut position = None;
        const INACTIVE: f32 = 64.0;
        for key in candidate.manifest.banks.keys() {
            let (shape, input) = state[key].try_extract_tensor::<f32>()?;
            let p = usize::try_from(shape[2])?;
            assert_eq!(*position.get_or_insert(p), p);
            ensure!(p < capacity, "fixture prefix exceeds bounded decoder");
            let stride = p * depth;
            let mut filled = vec![INACTIVE; heads * capacity * depth];
            for h in 0..heads {
                let offset = h * capacity * depth;
                filled[offset..offset + stride]
                    .copy_from_slice(&input[h * stride..(h + 1) * stride]);
            }
            fixed.insert(
                key.clone(),
                Tensor::from_array(([batch, heads, capacity, depth], filled))?.into_dyn(),
            );
        }
        let first = position.context("fixture has no cache")?;
        let mut tokens = replay.tokens;
        ensure!(
            !tokens.is_empty() && tokens.len() <= capacity - first,
            "fixture tokens exceed capacity"
        );
        let recorded = tokens.len();
        tokens.resize(
            capacity - first,
            *tokens.last().context("fixture token stream is empty")?,
        );
        let allowed = decode(&replay.allowed, i32::from_le_bytes)?;
        let native_rows = std::env::var_os("ONNX_CACHED_STEP_ANE_BLOCK")
            .filter(|enabled| {
                enabled == "1" || enabled == "verified" || enabled == "verified-packed"
            })
            .map(|mode| {
                use packed::block::{Config, Input, Scoring};
                let eligible = allowed
                    .iter()
                    .enumerate()
                    .filter_map(|(id, &mask)| (mask != 0).then_some(id))
                    .collect::<Vec<_>>();
                let eos = if mode != "1" {
                    let bundle = fixture
                        .decoder
                        .parent()
                        .and_then(Path::parent)
                        .context("missing model bundle")?;
                    let settings: serde_json::Value =
                        serde_json::from_slice(&fs::read(bundle.join("generation_config.json"))?)?;
                    Some(usize::try_from(
                        settings["eos_token_id"]
                            .as_u64()
                            .context("missing stop token")?,
                    )?)
                } else {
                    None
                };
                let scoring = eos.map_or(Scoring::ExplicitTokens, |eos| Scoring::Verify {
                    allowed: &eligible,
                    eos,
                    score_branch: false,
                });
                let artifact = packed::block::assemble(
                    &append,
                    &append_export,
                    &candidate.manifest,
                    config.logits,
                    Config {
                        steps: BLOCK_STEPS,
                        scoring,
                        compress_body: mode == "verified-packed",
                    },
                    scratch.path(),
                )
                .with_context(|| format!("assemble the native decoder block for {case}"))?;
                let backend = native_backend()?;
                let mut block = artifact
                    .compile(&backend, &scratch.path().join("block-cache"))
                    .with_context(|| format!("compile the native decoder block for {case}"))?;
                let inputs = block
                    .inputs()
                    .map(|(port, shape)| {
                        let values = match port {
                            Input::Shared(name) => {
                                let value = fixed
                                    .get(name)
                                    .or_else(|| state.get(name))
                                    .context("missing block input")?;
                                let (_, values) = value.try_extract_tensor::<f32>()?;
                                values.to_vec()
                            }
                            Input::Token(index) => {
                                let token = *tokens
                                    .get(*index)
                                    .context("missing reference block token")?;
                                append
                                    .token_table
                                    .row(usize::try_from(token)?)
                                    .context("missing block token embedding")?
                                    .to_vec()
                            }
                            Input::Position(index) => append
                                .position_table
                                .row(first + index)
                                .context("missing block position embedding")?
                                .to_vec(),
                            Input::Mask(index) => {
                                let last = capacity + BLOCK_STEPS.get() - 1;
                                let mut values = vec![-10000.0; last + 1];
                                values[..first].fill(0.0);
                                values[capacity..capacity + index].fill(0.0);
                                values[last] = 0.0;
                                values
                            }
                        };
                        ensure!(
                            values.len() == shape.iter().product::<usize>(),
                            "wrong block fixture input size"
                        );
                        Ok(values
                            .into_iter()
                            .map(|v| f16::from_f32(v).to_bits())
                            .collect::<Vec<_>>())
                    })
                    .collect::<Result<Vec<_>>>()?;
                let words = inputs.iter().map(Vec::as_slice).collect::<Vec<_>>();
                let outputs = block
                    .run(&words)
                    .with_context(|| format!("execute the native decoder block for {case}"))?;
                let as_f32 = |values: &[u16]| {
                    values
                        .iter()
                        .map(|&v| f16::from_bits(v).to_f32())
                        .collect::<Vec<_>>()
                };
                let (scores, caches, steps) = if let Some(eos) = eos {
                    let [exact, draft, margins, caches @ ..] = outputs else {
                        anyhow::bail!("missing verifier scores")
                    };
                    let checked = verified_prefix(&as_f32(exact), &as_f32(draft), &eligible, eos)?;
                    ensure!(
                        margins[..checked.len()]
                            .iter()
                            .all(|&v| f16::from_bits(v).to_f32() >= 0.0),
                        "invalid verifier score margin"
                    );
                    let steps = checked.len();
                    (NativeScores::Verified(checked), caches, steps)
                } else {
                    let [logits, caches @ ..] = outputs else {
                        anyhow::bail!("missing block logits")
                    };
                    (
                        NativeScores::Logits(as_f32(logits)),
                        caches,
                        BLOCK_STEPS.get(),
                    )
                };
                Ok::<_, anyhow::Error>(NativeReplay {
                    scores,
                    caches: caches.iter().map(|values| as_f32(values)).collect(),
                    steps,
                })
            })
            .transpose()?;
        let mut max_error = 0f64;
        let mut max_append_error = 0f64;
        let mut max_native_error = 0f64;
        for (index, token) in tokens.into_iter().enumerate() {
            let position = first + index;
            state.insert(
                config.token.to_owned(),
                Tensor::from_array(([1, 1], vec![token]))?.into_dyn(),
            );
            let visible: Vec<_> = (0..capacity)
                .map(|at| {
                    if at <= position {
                        0.0f32
                    } else {
                        f32::NEG_INFINITY
                    }
                })
                .collect();
            let update = (0..capacity).map(|at| at == position).collect::<Vec<_>>();
            let logical = [batch, heads, position, depth]
                .map(i64::try_from)
                .into_iter()
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let controls = BTreeMap::from([
                (
                    LOGICAL_SHAPE,
                    Tensor::from_array(([4], logical))?.into_dyn(),
                ),
                (
                    UPDATE_MASK,
                    Tensor::from_array(([1, 1, capacity, 1], update))?.into_dyn(),
                ),
                (
                    CAUSAL_BIAS,
                    Tensor::from_array(([1, 1, capacity], visible))?.into_dyn(),
                ),
            ]);
            let mut golden = reference.run(
                state
                    .iter()
                    .map(|(name, value)| (name.as_str(), SessionInputValue::from(value)))
                    .collect::<Vec<_>>(),
            )?;
            let bindings = bounded_inputs
                .iter()
                .map(|name| {
                    let value = fixed
                        .get(name)
                        .or_else(|| controls.get(name.as_str()))
                        .or_else(|| state.get(name))
                        .with_context(|| format!("no value for {name}"))?;
                    Ok((name.as_str(), SessionInputValue::from(value)))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut actual = bounded.run(bindings)?;
            let columns = detached.token_table.columns;
            let token_row = detached
                .token_table
                .row(usize::try_from(token)?)
                .context("missing selected token embedding")?;
            let position_row = detached
                .position_table
                .row(position)
                .context("missing selected position embedding")?;
            let rows = BTreeMap::from([
                (
                    body::TOKEN_ROW,
                    Tensor::from_array(([1, 1, columns], token_row.to_vec()))?.into_dyn(),
                ),
                (
                    body::POSITION_ROW,
                    Tensor::from_array(([1, columns], position_row.to_vec()))?.into_dyn(),
                ),
                (
                    UPDATE_MASK,
                    Tensor::from_array((
                        [1, 1, capacity, 1],
                        (0..capacity)
                            .map(|at| if at == position { 1.0_f32 } else { 0.0 })
                            .collect::<Vec<_>>(),
                    ))?
                    .into_dyn(),
                ),
            ]);
            let lifted_inputs = detached
                .input_names
                .iter()
                .map(|(name, alias)| {
                    let value = rows
                        .get(name.as_str())
                        .or_else(|| controls.get(name.as_str()))
                        .or_else(|| fixed.get(name))
                        .or_else(|| state.get(name))
                        .context("missing lifted body input")?;
                    Ok((alias.as_str(), SessionInputValue::from(value)))
                })
                .collect::<Result<Vec<_>>>()?;
            let lifted = body_cpu.run(lifted_inputs)?;
            for (name, alias) in &detached.output_names {
                let (shape, old) = actual[name.as_str()].try_extract_tensor::<f32>()?;
                let (next_shape, next) = lifted[alias.as_str()].try_extract_tensor::<f32>()?;
                assert_eq!(shape, next_shape, "{case} {position} {name}");
                assert!(old == next, "{case} {position} {name}");
            }
            let block_offset = index % BLOCK_STEPS.get();
            let prefix = position - block_offset;
            let append_width = capacity + BLOCK_STEPS.get();
            let mut append_inputs = BTreeMap::new();
            let mut bias = vec![f32::NEG_INFINITY; append_width];
            bias[..prefix].fill(0.0);
            bias[capacity..capacity + block_offset].fill(0.0);
            bias[append_width - 1] = 0.0;
            append_inputs.insert(
                CAUSAL_BIAS,
                Tensor::from_array(([1, 1, append_width], bias))?.into_dyn(),
            );
            for cache in candidate.manifest.banks.keys() {
                let (_, values) = fixed[cache].try_extract_tensor::<f32>()?;
                let mut banks = vec![INACTIVE; heads * (append_width - 1) * depth];
                for (old, storage) in values
                    .chunks_exact(capacity * depth)
                    .zip(banks.chunks_exact_mut((append_width - 1) * depth))
                {
                    storage[..prefix * depth].copy_from_slice(&old[..prefix * depth]);
                    storage[capacity * depth..(capacity + block_offset) * depth]
                        .copy_from_slice(&old[prefix * depth..position * depth]);
                }
                append_inputs.insert(
                    cache.as_str(),
                    Tensor::from_array(([batch, heads, append_width - 1, depth], banks))?
                        .into_dyn(),
                );
            }
            let append_bindings = append
                .input_names
                .iter()
                .map(|(name, alias)| {
                    let value = append_inputs
                        .get(name.as_str())
                        .or_else(|| rows.get(name.as_str()))
                        .or_else(|| state.get(name))
                        .context("missing append-only body input")?;
                    Ok((alias.as_str(), SessionInputValue::from(value)))
                })
                .collect::<Result<Vec<_>>>()?;
            let appended = append_cpu.run(append_bindings)?;
            let (_, found) = actual[config.logits].try_extract_tensor::<f32>()?;
            let (_, expected) = golden[config.logits].try_extract_tensor::<f32>()?;
            let (_, block_scores) = appended[append.output_names[config.logits].as_str()]
                .try_extract_tensor::<f32>()?;
            let append_error = rms(block_scores, expected);
            ensure!(
                append_error < 1e-4,
                "{case} block at {position}: {append_error}"
            );
            max_append_error = max_append_error.max(append_error);
            assert_eq!(
                winner(block_scores, &allowed),
                winner(expected, &allowed),
                "{case} block at {position}"
            );
            let check_native = native_rows.as_ref().filter(|native| index < native.steps);
            if let Some(native) = check_native {
                let leading = match &native.scores {
                    NativeScores::Logits(logits) => {
                        let scores =
                            &logits[index * append.vocabulary..(index + 1) * append.vocabulary];
                        let error = rms(scores, expected);
                        ensure!(
                            error.is_finite(),
                            "{case} nonfinite native scores at {position}"
                        );
                        max_native_error = max_native_error.max(error);
                        winner(scores, &allowed)
                    }
                    NativeScores::Verified(tokens) => tokens.get(index).copied(),
                };
                assert_eq!(
                    leading,
                    winner(expected, &allowed),
                    "{case} native scores at {position}"
                );
            }
            let error = rms(found, expected);
            ensure!(
                error.is_finite() && error < 1e-4,
                "{case} decoder score error at {position}: {error}"
            );
            max_error = max_error.max(error);
            assert_eq!(
                winner(found, &allowed),
                winner(expected, &allowed),
                "{case} at {position}"
            );
            for (bank_index, (cache, output)) in candidate.manifest.banks.iter().enumerate() {
                let got = actual
                    .remove(output)
                    .context("missing bounded cache output")?;
                let reference = golden
                    .remove(output)
                    .context("missing original cache output")?;
                let (_, old) = fixed[cache].try_extract_tensor::<f32>()?;
                let (_, v) = got.try_extract_tensor::<f32>()?;
                let (_, r) = reference.try_extract_tensor::<f32>()?;
                let (block_shape, block_row) =
                    appended[append.output_names[output].as_str()].try_extract_tensor::<f32>()?;
                assert_eq!(
                    &block_shape[..],
                    &[batch as i64, heads as i64, 1, depth as i64]
                );
                for h in 0..heads {
                    let start = h * capacity * depth;
                    let next = start + position * depth;
                    let ref_next = (h * (position + 1) + position) * depth;
                    assert_eq!(
                        &v[start..next],
                        &old[start..next],
                        "prior cache changed at {case}/{position}/{cache}"
                    );
                    assert_eq!(
                        &v[next + depth..start + capacity * depth],
                        &old[next + depth..start + capacity * depth],
                        "inactive cache changed at {case}/{position}/{cache}"
                    );
                    let row = &v[next..next + depth];
                    let expected = &r[ref_next..ref_next + depth];
                    if let Some(native) = check_native {
                        let start = (h * BLOCK_STEPS.get() + index) * depth;
                        let row = &native.caches[bank_index][start..start + depth];
                        let error = rms(row, expected);
                        ensure!(
                            error < 0.06,
                            "{case} native bank {cache} at {position}: {error}"
                        );
                    }
                    assert!(
                        row.iter().zip(expected).all(|(a, b)| (a - b).abs() <= 1e-4),
                        "new row differs at {case}/{position}/{cache}"
                    );
                    assert!(
                        block_row[h * depth..(h + 1) * depth]
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| (a - b).abs() <= 1e-4),
                        "block row differs at {case}/{position}/{cache}"
                    );
                }
                state.insert(cache.clone(), reference);
                fixed.insert(cache.clone(), got);
            }
        }
        println!(
            "{case} reference_tokens={recorded} checked_steps={} capacity={capacity} max_relative_rms={max_error:.9}",
            capacity - first
        );
        println!(
            "{case} exact_body_steps={} body_outputs={} coreml_partitions=1",
            capacity - first,
            detached.output_names.len()
        );
        println!(
            "{case} append_body_steps={} max_relative_rms={max_append_error:.9} coreml_fp16_partitions=1",
            capacity - first,
        );
        if let Some(native) = native_rows {
            println!(
                "{case} direct_ane_block_steps={} matched_prefix={} max_logits_relative_rms={max_native_error:.9}",
                BLOCK_STEPS, native.steps,
            );
        }
        if let Some(dump) = std::env::var_os("ONNX_CACHED_STEP_EXPORT_DIR") {
            save_body(
                &Path::new(&dump).join(format!("{case}-append-fp16")),
                &append,
                &append_export,
                &candidate.manifest,
            )?;
        }
    }
    assert_eq!(fs::read(&fixture.decoder)?, original);
    Ok(())
}

fn save_body(
    path: &Path,
    body: &body::Body,
    export: &body::Export,
    manifest: &Manifest,
) -> Result<()> {
    let compiled = export.mil.parent().context("missing compiled directory")?;
    fs::create_dir_all(path.join("weights"))?;
    fs::copy(&export.mil, path.join("model.mil"))?;
    fs::copy(
        compiled.join("weights/weight.bin"),
        path.join("weights/weight.bin"),
    )?;
    fs::copy(&export.onnx, path.join("body.onnx"))?;
    for (name, table) in [
        ("token", &body.token_table),
        ("position", &body.position_table),
    ] {
        let bytes: Vec<_> = table.values.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(path.join(format!("{name}.f32")), bytes)?;
    }
    fs::write(
        path.join("body.json"),
        serde_json::to_vec(&serde_json::json!({
            "input_names": body.input_names, "output_names": body.output_names, "manifest":manifest,
            "columns":body.token_table.columns, "vocabulary":body.vocabulary,
        }))?,
    )?;
    Ok(())
}
