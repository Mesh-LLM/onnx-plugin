use std::{path::PathBuf, sync::atomic::AtomicBool, time::Instant};

use half::f16;
use serde::Deserialize;

use super::*;
use crate::execution::{packed_sequence, temporal_attention};

#[derive(Deserialize)]
struct Fixture {
    decoder: PathBuf,
    dylib: PathBuf,
    hidden: String,
    pairs: Vec<(String, String)>,
    token_input: String,
    logits: String,
    cases: BTreeMap<String, Case>,
}

#[derive(Deserialize)]
struct Case {
    shape: [usize; 3],
    tokens: Vec<i64>,
    outputs: Vec<Reference>,
    hidden_file: PathBuf,
    bias_file: PathBuf,
    start_allowed: Vec<usize>,
    packed: Option<Packed>,
}

#[derive(Deserialize)]
struct Packed {
    encoder: PathBuf,
    package: PathBuf,
    cache: Vec<CacheBinding>,
    allowed: PathBuf,
    features: PathBuf,
    capacity: usize,
    eos: i32,
    expected: Vec<u32>,
}

#[derive(Deserialize)]
struct CacheBinding {
    name: String,
    shape: [usize; 4],
    grows: bool,
    prompt_output: String,
}

#[derive(Deserialize)]
struct Reference {
    name: String,
    file: PathBuf,
    constant: bool,
}

fn read_half(path: &Path) -> Result<Vec<u16>> {
    let bytes = fs::read(path)?;
    let (halves, tail) = bytes.as_chunks::<2>();
    ensure!(tail.is_empty(), "invalid FP16 fixture");
    Ok(halves.iter().copied().map(u16::from_le_bytes).collect())
}

#[test]
#[ignore = "requires an original decoder and captured hidden states"]
fn native_prompt_accepts_runtime_prefix_embeddings() -> Result<()> {
    let root = PathBuf::from(
        std::env::var_os("ONNX_NATIVE_PROMPT_FIXTURE").context("missing fixture directory")?,
    );
    let fixture: Fixture = serde_json::from_slice(&fs::read(root.join("fixture.json"))?)?;
    let source = fs::read(&fixture.decoder)?;
    let pairs = fixture
        .pairs
        .iter()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect::<Vec<_>>();
    let weighted =
        super::super::prepare(&source, &fixture.hidden, &pairs)?.context("decoder ineligible")?;
    let scratch = tempfile::tempdir_in(&root)?;
    // SAFETY: This fixture uses the same trusted native library as the fixed-prefix replay.
    let backend = unsafe { direct_ane::Backend::load(&fixture.dylib) }?;
    for (case, setup) in fixture.cases {
        let prefix = Prefix {
            hidden: &fixture.hidden,
            token_input: &fixture.token_input,
            logits: &fixture.logits,
            hidden_shape: setup.shape,
            tokens: &setup.tokens,
        };
        let (mut compiled, table) = compile_runtime_prefix(
            &backend,
            &weighted,
            &prefix,
            scratch.path(),
            &scratch.path().join("native"),
        )
        .with_context(|| format!("runtime prefix for {case}"))?;
        let hidden = read_half(&root.join(&setup.hidden_file))?;
        let bias = read_half(&root.join(&setup.bias_file))?;
        let logits = compiled
            .outputs
            .get(prefix.logits)
            .context("missing runtime prefix logits")?;
        let Output::Dynamic(slot) = logits else {
            anyhow::bail!("runtime prefix logits became constant");
        };
        let mut predict = |ids: &[i64]| -> Result<Vec<u16>> {
            let mut inputs = Vec::new();
            let mut embeddings = Vec::new();
            for &id in ids {
                let row = table
                    .row(usize::try_from(id)?)
                    .context("invalid test prefix token")?;
                embeddings.extend(row.iter().map(|&value| f16::from_f32(value).to_bits()));
            }
            for port in compiled.program.input_names() {
                inputs.push(match port.to_str()? {
                    name if name == prefix.hidden => hidden.as_slice(),
                    LOG_MULTIPLICITY => bias.as_slice(),
                    TOKEN_EMBEDDINGS => embeddings.as_slice(),
                    name => anyhow::bail!("unexpected runtime prefix port {name}"),
                });
            }
            let values = compiled.program.run(&inputs)?;
            Ok(values[*slot].clone())
        };
        let actual = predict(&setup.tokens)?;
        let original = setup
            .outputs
            .iter()
            .find(|port| port.name == prefix.logits)
            .context("missing captured logits")?;
        let expected = read_half(&root.join(&original.file))?;
        assert_eq!(actual.len(), expected.len(), "{case}");
        assert!(
            actual.iter().all(|&bits| f16::from_bits(bits).is_finite()),
            "{case}"
        );
        let winner =
            |values: &[u16]| {
                setup.start_allowed.iter().copied().max_by(|&a, &b| {
                    f16::from_bits(values[a]).total_cmp(&f16::from_bits(values[b]))
                })
            };
        let rms = actual
            .iter()
            .zip(&expected)
            .map(|(&a, &b)| (f64::from(f16::from_bits(a)) - f64::from(f16::from_bits(b))).powi(2))
            .sum::<f64>();
        let reference_rms = expected
            .iter()
            .map(|&bits| f64::from(f16::from_bits(bits)).powi(2))
            .sum::<f64>();
        let mut alternate = setup.tokens.clone();
        alternate[1] += 1;
        let changed = predict(&alternate)?;
        assert_ne!(
            changed, actual,
            "runtime token change did not affect {case}"
        );
        assert_eq!(
            actual,
            predict(&setup.tokens)?,
            "runtime token values leaked between {case} predictions"
        );
        println!(
            "{case} relative_rms={} first_token={:?} fixed_first_token={:?}",
            (rms / reference_rms).sqrt(),
            winner(&actual),
            winner(&expected)
        );
    }
    assert_eq!(fs::read(fixture.decoder)?, source);
    Ok(())
}

#[test]
fn control_projection_selects_original_scores_in_the_requested_order() -> Result<()> {
    let matrix = TensorProto {
        dims: vec![2, 3],
        data_type: 1,
        float_data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ..Default::default()
    };
    let transposed = TensorProto {
        dims: vec![3, 2],
        float_data: vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
        ..matrix.clone()
    };
    let requested = [2, 0];
    let selected = selected_projection_weights(&matrix, false, &requested)?;
    assert_eq!(selected.dims, [2, 2]);
    assert_eq!(selected.float_data, [3.0, 1.0, 6.0, 4.0]);
    assert_eq!(
        selected_projection_weights(&transposed, true, &requested)?,
        selected
    );
    assert!(selected_projection_weights(&matrix, false, &[3]).is_err());
    Ok(())
}

#[test]
#[ignore = "requires an original decoder, its generation config and captured hidden states"]
fn native_prompt_selects_a_control_token_without_cache_outputs() -> Result<()> {
    let root = PathBuf::from(
        std::env::var_os("ONNX_NATIVE_PROMPT_FIXTURE").context("missing fixture directory")?,
    );
    let fixture: Fixture = serde_json::from_slice(&fs::read(root.join("fixture.json"))?)?;
    let directory = fixture
        .decoder
        .parent()
        .and_then(|path| path.parent())
        .context("missing original bundle")?;
    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(directory.join("generation_config.json"))?)?;
    let candidates = config["lang_to_id"]
        .as_object()
        .context("no language token labels")?
        .values()
        .map(|value| {
            value
                .as_u64()
                .and_then(|id| usize::try_from(id).ok())
                .context("invalid language token")
        })
        .collect::<Result<Vec<_>>>()?;
    let pairs = fixture
        .pairs
        .iter()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect::<Vec<_>>();
    let weighted = super::super::prepare(&fs::read(&fixture.decoder)?, &fixture.hidden, &pairs)?
        .context("decoder ineligible")?;
    let scratch = tempfile::tempdir_in(&root)?;
    // SAFETY: This fixture uses the same trusted native library as the fixed-prefix replay.
    let backend = unsafe { direct_ane::Backend::load(&fixture.dylib) }?;
    for (case, setup) in fixture.cases {
        let prefix = Prefix {
            hidden: &fixture.hidden,
            token_input: &fixture.token_input,
            logits: &fixture.logits,
            hidden_shape: setup.shape,
            tokens: &setup.tokens[..1],
        };
        let hidden = read_half(&root.join(&setup.hidden_file))?;
        let bias = read_half(&root.join(&setup.bias_file))?;
        for (label, eligible) in [("full", None), ("selected", Some(candidates.as_slice()))] {
            let mut compiled = compile_scores_only(
                &backend,
                &weighted,
                &prefix,
                eligible,
                scratch.path(),
                &scratch.path().join("native"),
            )
            .with_context(|| format!("{label} language scores for {case}"))?;
            let bindings = compiled
                .program
                .input_names()
                .map(|name| match name.to_str()? {
                    name if name == prefix.hidden => Ok(hidden.as_slice()),
                    LOG_MULTIPLICITY => Ok(bias.as_slice()),
                    name => anyhow::bail!("unexpected control token input {name}"),
                })
                .collect::<Result<Vec<_>>>()?;
            let start = Instant::now();
            let outputs = compiled.program.run(&bindings)?;
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(compiled.outputs.len(), 1, "{case}");
            let Some(Output::Dynamic(slot)) = compiled.outputs.get(prefix.logits) else {
                anyhow::bail!("missing control token scores for {case}");
            };
            let raw = &outputs[*slot];
            if eligible.is_some() {
                assert_eq!(raw.len(), candidates.len(), "{case}");
            }
            let scores = candidates
                .iter()
                .enumerate()
                .map(|(position, &id)| {
                    let offset = if eligible.is_some() { position } else { id };
                    Ok((
                        id,
                        raw.get(offset)
                            .map(|&bits| f16::from_bits(bits).to_f32())
                            .filter(|score| score.is_finite())
                            .context("invalid control token score")?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            let &(selected, score) = scores
                .iter()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .context("missing control token")?;
            let second = scores
                .iter()
                .filter(|(id, _)| *id != selected)
                .map(|(_, score)| *score)
                .fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(selected, usize::try_from(setup.tokens[1])?, "{case}");
            println!(
                "{case} {label} vocabulary={} language_token={selected} margin={} first_dispatch_ms={elapsed}",
                raw.len(),
                score - second
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an original decoder and trusted native prompt replay fixtures"]
fn rust_compiles_native_prompt_from_original_decoder() -> Result<()> {
    let root =
        std::env::var_os("ONNX_NATIVE_PROMPT_FIXTURE").context("missing fixture directory")?;
    let root = PathBuf::from(root).canonicalize()?;
    let fixture: Fixture = serde_json::from_slice(&fs::read(root.join("fixture.json"))?)?;
    ensure!(!fixture.cases.is_empty(), "missing prompt replay cases");
    let source = fs::read(&fixture.decoder)?;
    let pairs: Vec<_> = fixture
        .pairs
        .iter()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect();
    let weighted =
        super::super::prepare(&source, &fixture.hidden, &pairs)?.context("decoder ineligible")?;
    let cache = tempfile::tempdir_in(&root)?;
    // SAFETY: The developer-provided fixture identifies a trusted implementation
    // of the native ANE dispatch ABI.
    let backend = unsafe { direct_ane::Backend::load(&fixture.dylib) }?;
    for (case, setup) in fixture.cases {
        let prefix = Prefix {
            hidden: &fixture.hidden,
            token_input: &fixture.token_input,
            logits: &fixture.logits,
            hidden_shape: setup.shape,
            tokens: &setup.tokens,
        };
        let start = Instant::now();
        let mut compiled = compile(
            &backend,
            &weighted,
            &prefix,
            cache.path(),
            &cache.path().join("native"),
        )
        .with_context(|| format!("compile prompt for {case}"))?;
        let cold = start.elapsed().as_secs_f64() * 1000.0;
        let values = read_half(&root.join(&setup.hidden_file))?;
        let bias = read_half(&root.join(&setup.bias_file))?;
        let inputs = compiled
            .program
            .input_names()
            .map(|name| {
                let name = name.to_str()?;
                if name == fixture.hidden {
                    Ok(values.as_slice())
                } else if name == LOG_MULTIPLICITY {
                    Ok(bias.as_slice())
                } else {
                    anyhow::bail!("unexpected prefix input {name}")
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let start = Instant::now();
        let live = compiled.program.run(&inputs)?;
        let dispatch = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(compiled.outputs.len(), setup.outputs.len(), "{case}");
        let mut frozen = 0;
        for expected in &setup.outputs {
            let target = read_half(&root.join(&expected.file))?;
            let binding = compiled
                .outputs
                .get(&expected.name)
                .context("missing output binding")?;
            let actual = match binding {
                Output::Constant(values) => {
                    assert!(
                        expected.constant,
                        "expected a dynamic output {}",
                        expected.name
                    );
                    frozen += 1;
                    values.as_ref()
                }
                Output::Dynamic(slot) => {
                    assert!(
                        !expected.constant,
                        "expected a frozen output {}",
                        expected.name
                    );
                    live.get(*slot).context("missing live output")?.as_slice()
                }
            };
            assert_eq!(actual.len(), target.len(), "{case} {}", expected.name);
            ensure!(
                actual == target,
                "{case} {} differs at {} of {} values",
                expected.name,
                actual.iter().zip(&target).filter(|(a, b)| a != b).count(),
                target.len()
            );
        }
        let Some(Output::Dynamic(slot)) = compiled.outputs.get(prefix.logits) else {
            anyhow::bail!("compiled prompt requires a live vocabulary projection");
        };
        let start_token = setup
            .start_allowed
            .iter()
            .copied()
            .map(|id| {
                let value = f16::from_bits(live[*slot][id]).to_f32();
                (id, value)
            })
            .max_by(|left, right| left.1.total_cmp(&right.1))
            .context("missing eligible tokens")?
            .0;
        println!(
            "{case} exact_outputs={} constant_outputs={frozen} first_token={start_token} cold_ms={cold} dispatch_ms={dispatch}",
            setup.outputs.len()
        );
        if let Some(packed) = setup.packed {
            verify_packed(
                &backend,
                compiled,
                &prefix,
                cache.path(),
                &root,
                packed,
                &setup.start_allowed,
            )
            .with_context(|| format!("combined encoder, prompt and cached decoder for {case}"))?;
            println!("{case} exact_packed_sequence=true");
        }
    }
    assert_eq!(fs::read(&fixture.decoder)?, source);
    Ok(())
}

fn verify_packed(
    backend: &direct_ane::Backend,
    mut compiled: Compiled,
    prefix: &Prefix<'_>,
    scratch: &Path,
    root: &Path,
    fixture: Packed,
    start_allowed: &[usize],
) -> Result<()> {
    use packed_sequence::{CachePort, CacheSource, Layout, PromptInput, TokenPolicy};

    let width = prefix.hidden_shape[1];
    let source = fs::read(&fixture.encoder)?;
    let candidate =
        temporal_attention::prepare_for_ane(&source, width)?.context("encoder is ineligible")?;
    let feature_bytes = fs::read(root.join(fixture.features))?;
    let (quarters, tail) = feature_bytes.as_chunks::<4>();
    ensure!(tail.is_empty(), "malformed encoder features");
    let features: Vec<_> = quarters.iter().copied().map(f32::from_le_bytes).collect();
    let positions = temporal_attention::PositionalSums::from_onnx(&source, &candidate.manifest)?;
    let inputs = positions
        .prepare(&candidate.manifest, &features)
        .context("feature tensor cannot use compact encoder")?;
    let encoder = backend.compile_onnx_fp16(&candidate.onnx, scratch, &scratch.join("native"))?;
    let buffers = encoder
        .input_names()
        .map(|name| {
            let name = name.to_str()?;
            let data = if name == candidate.manifest.feature_input {
                &inputs.features
            } else if name == candidate.manifest.position_input {
                &inputs.positions
            } else if name == candidate.manifest.multiplicity_input {
                &inputs.log_multiplicity
            } else {
                anyhow::bail!("unexpected encoder port {name}");
            };
            Ok(data
                .iter()
                .map(|&v| f16::from_f32(v).to_bits())
                .collect::<Vec<_>>())
        })
        .collect::<Result<Vec<_>>>()?;
    let buffers: Vec<_> = buffers.iter().map(Vec::as_slice).collect();
    let cache = fixture
        .cache
        .into_iter()
        .map(|entry| {
            let source = match compiled
                .outputs
                .remove(&entry.prompt_output)
                .context("missing prompt output for cache binding")?
            {
                Output::Dynamic(slot) => CacheSource::PromptOutput(slot),
                Output::Constant(values) => CacheSource::Constant(values),
            };
            Ok(CachePort {
                name: entry.name,
                shape: entry.shape,
                grows: entry.grows,
                source,
            })
        })
        .collect::<Result<_>>()?;
    let Some(Output::Dynamic(logits)) = compiled.outputs.remove(prefix.logits) else {
        anyhow::bail!("missing dynamic score output")
    };
    let prompt_inputs = compiled
        .program
        .input_names()
        .map(|name| {
            let name = name.to_str()?;
            if name == prefix.hidden {
                Ok(PromptInput::EncoderOutput(0))
            } else if name == LOG_MULTIPLICITY {
                Ok(PromptInput::AttentionBias)
            } else {
                anyhow::bail!("unexpected prompt port {name}")
            }
        })
        .collect::<Result<_>>()?;
    let allowed_bytes = fs::read(root.join(fixture.allowed))?;
    let (quarters, tail) = allowed_bytes.as_chunks::<4>();
    ensure!(tail.is_empty(), "malformed vocabulary mask");
    let allowed: Vec<_> = quarters.iter().copied().map(i32::from_le_bytes).collect();
    let mut first = vec![0; allowed.len()];
    for &token in start_allowed {
        *first.get_mut(token).context("invalid start token")? = 1;
    }
    let (prompt_length, capacity) = (prefix.tokens.len(), fixture.capacity);
    let mut sequence = packed_sequence::Program::load(
        encoder,
        compiled.program,
        &fixture.package,
        Layout {
            prompt_inputs,
            logits,
            cache,
            prompt_length,
            capacity,
            cross_width: width,
            vocabulary: allowed.len(),
        },
    )?;
    let policy = TokenPolicy {
        allowed_at_start: &first,
        allowed: &allowed,
        eos: fixture.eos,
        limit: 128,
    };
    let tokens = sequence.run(
        &buffers,
        &inputs.log_multiplicity,
        &policy,
        &AtomicBool::new(false),
    )?;
    assert_eq!(
        tokens, fixture.expected,
        "packed sequence differs from benchmark reference"
    );
    Ok(())
}
