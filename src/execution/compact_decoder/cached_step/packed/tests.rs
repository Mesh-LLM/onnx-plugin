use std::{path::PathBuf, time::Instant};

use serde::Deserialize;

use super::*;
use crate::execution::{
    compact_decoder::{self, cached_step},
    packed_sequence, temporal_attention,
};

#[derive(Deserialize)]
struct Fixture {
    decoder: PathBuf,
    dylib: PathBuf,
    hidden: String,
    pairs: Vec<(String, String)>,
    logits: String,
    token_input: String,
    cases: BTreeMap<String, Case>,
}

#[derive(Deserialize)]
struct Case {
    shape: [usize; 3],
    tokens: Vec<i64>,
    outputs: Vec<Tensor>,
    start_allowed: Vec<usize>,
    packed: Capture,
}

#[derive(Deserialize)]
struct Tensor {
    name: String,
    file: PathBuf,
}

#[derive(Deserialize)]
struct Capture {
    encoder: PathBuf,
    features: PathBuf,
    package: PathBuf,
    allowed: PathBuf,
    capacity: usize,
    eos: i32,
    expected: Vec<u32>,
    cache: Vec<Bank>,
}

#[derive(Deserialize)]
struct Bank {
    name: String,
    shape: [usize; 4],
    grows: bool,
    prompt_output: String,
}

fn read<T, const N: usize>(path: &Path, decode: impl Fn([u8; N]) -> T) -> Result<Vec<T>> {
    let bytes = fs::read(path)?;
    let (values, tail) = bytes.as_chunks::<N>();
    ensure!(tail.is_empty(), "malformed packed fixture tensor");
    Ok(values.iter().copied().map(decode).collect())
}

#[test]
#[ignore = "requires the original ONNX decoder and the trusted packed benchmark fixtures"]
fn rust_assembled_loop_replays_registered_tokens() -> Result<()> {
    let root = PathBuf::from(
        std::env::var_os("ONNX_NATIVE_PROMPT_FIXTURE")
            .context("missing packed replay directory")?,
    );
    let fixture: Fixture = serde_json::from_slice(&fs::read(root.join("fixture.json"))?)?;
    let source = fs::read(&fixture.decoder)?;
    let cross = fixture
        .pairs
        .iter()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect::<Vec<_>>();
    let weighted = compact_decoder::prepare(&source, &fixture.hidden, &cross)?
        .context("decoder has no compact weighted branch")?;
    // SAFETY: The replay bundle identifies the trusted native dispatch library
    // used by the fixed benchmark, with the same ABI used for ANE.
    let backend = unsafe { direct_ane::Backend::load(&fixture.dylib) }?;
    let workspace = tempfile::tempdir_in(&root)?;
    for (case, profile) in &fixture.cases {
        let bindings = profile
            .packed
            .cache
            .iter()
            .map(|bank| {
                let stem = bank
                    .prompt_output
                    .strip_prefix("present.")
                    .context("bad prompt cache binding")?;
                Ok((format!("past_key_values.{stem}"), bank))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        let grown = bindings
            .iter()
            .filter(|(_, bank)| bank.grows)
            .filter_map(|(name, key)| {
                let paired = name.strip_suffix(".key")?;
                Some((name, key, format!("{paired}.value")))
            })
            .collect::<Vec<_>>();
        let growing = grown
            .iter()
            .map(|(name, key, pair)| {
                let value = bindings.get(pair).context("missing cached value binding")?;
                Ok((
                    cached_step::Bank {
                        input: name,
                        output: &key.prompt_output,
                    },
                    cached_step::Bank {
                        input: pair,
                        output: &value.prompt_output,
                    },
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let spec = cached_step::Spec {
            token: &fixture.token_input,
            logits: &fixture.logits,
            self_attention: &growing,
            cross_attention: &cross,
            encoder_width: profile.shape[1],
            capacity: profile.packed.capacity,
        };
        let built = cached_step::prepare(&weighted, &spec)?;
        let body = body::prepare(&built, spec.token, spec.logits)?;
        let fp16 = body::export_cpu(&body, workspace.path(), body::Precision::Fp16)?;
        let artifact = assemble(&body, &fp16, &built.manifest, spec.logits, workspace.path())
            .with_context(|| format!("assemble packed loop for {case}"))?;
        let model_digest = crate::execution::cache::digest(&fs::read(
            artifact.directory.path().join("model.mil"),
        )?);
        println!("{case} packed_mil_sha256={model_digest}");
        let mut candidate = artifact
            .compile(
                &backend,
                &workspace.path().join(format!("{case}-candidate")),
            )
            .with_context(|| format!("compile generated packed program for {case}"))?;

        let outputs: BTreeMap<_, _> = profile
            .outputs
            .iter()
            .map(|item| (item.name.as_str(), &item.file))
            .collect();
        let mask = read(&root.join(&profile.packed.allowed), i32::from_le_bytes)?;
        let encoder = fs::read(&profile.packed.encoder)?;
        let temporal = temporal_attention::prepare_for_ane(&encoder, profile.shape[1])?
            .context("fixture cannot use the compact encoder")?;
        let positions =
            temporal_attention::PositionalSums::from_onnx(&encoder, &temporal.manifest)?;
        let features = read(&root.join(&profile.packed.features), f32::from_le_bytes)?;
        let prepared = positions
            .prepare(&temporal.manifest, &features)
            .context("fixture has no eligible compact features")?;
        let bias = &prepared.log_multiplicity;
        let logits = read(&root.join(&outputs[spec.logits]), u16::from_le_bytes)?;
        let first = profile
            .start_allowed
            .iter()
            .copied()
            .map(|i| (i, f16::from_bits(logits[i]).to_f32()))
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .context("no allowed prefix token")?
            .0;
        assert_eq!(first, usize::try_from(profile.packed.expected[0])?);
        let past = profile.tokens.len();
        let mut caches = Vec::new();
        for bank in candidate.cache_ports() {
            let meta = bindings[&bank.name];
            assert_eq!(meta.shape, bank.shape);
            assert_eq!(meta.grows, bank.grows);
            let values = read(
                &root.join(outputs[meta.prompt_output.as_str()]),
                u16::from_le_bytes,
            )?;
            let values = if bank.grows {
                let [1, heads, cap, width] = bank.shape else {
                    anyhow::bail!("bad growing cache rank")
                };
                let stride = past * width;
                ensure!(values.len() == heads * stride && past < cap);
                let mut padded = vec![0; heads * cap * width];
                for head in 0..heads {
                    let start = head * cap * width;
                    padded[start..start + stride]
                        .copy_from_slice(&values[head * stride..(head + 1) * stride]);
                }
                padded
            } else {
                values
            };
            caches.push(values);
        }
        let cache = caches.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let req = || Request {
            first: first as i32,
            past_length: past as i32,
            eos: profile.packed.eos,
            allowed: &mask,
            attention_bias: &bias,
            cache: &cache,
        };
        let expected = profile.packed.expected[1..]
            .iter()
            .map(|&token| token as i32)
            .chain([profile.packed.eos])
            .collect::<Vec<_>>();
        let mut control_inputs = vec![
            direct_ane::Port::new(CONTROLS[0], 2)?,
            direct_ane::Port::new(CONTROLS[1], 2)?,
            direct_ane::Port::new(CONTROLS[2], 2)?,
            direct_ane::Port::new(CONTROLS[3], words32(mask.len())?)?,
            direct_ane::Port::new(CONTROLS[4], words32(bias.len())?)?,
        ];
        for port in candidate.cache_ports() {
            control_inputs.push(direct_ane::Port::new(
                &bindings[&port.name].name,
                count(&port.shape)?,
            )?);
        }
        let control_outputs = vec![
            direct_ane::Port::new(OUTPUTS[0], words32(spec.capacity)?)?,
            direct_ane::Port::new(OUTPUTS[1], 2)?,
            direct_ane::Port::new(OUTPUTS[2], 2)?,
        ];
        // SAFETY: the trusted archived benchmark package has the fixed
        // mixed-precision ABI described by the matching cache fixture.
        let mut control = unsafe {
            backend.compile_cpu_words(
                &profile.packed.package.join("model.mil"),
                &workspace.path().join(format!("{case}-reference")),
                control_inputs,
                control_outputs,
            )
        }
        .with_context(|| format!("compile benchmark packed program for {case}"))?;
        let first = [i32::try_from(first)?];
        let position = [i32::try_from(past)?];
        let eos = [profile.packed.eos];
        let mut reference_input = vec![
            i32_words(&first),
            i32_words(&position),
            i32_words(&eos),
            i32_words(&mask),
            f32_words(&bias),
        ];
        reference_input.extend(cache.iter().copied());
        let mut pairs = Vec::new();
        for turn in 0..15 {
            let mut current = [0; 2];
            let order = if turn % 2 == 0 { [0, 1] } else { [1, 0] };
            for arm in order {
                let start = Instant::now();
                if arm == 0 {
                    let generated = candidate.run(req())?;
                    current[arm] = start.elapsed().as_nanos();
                    assert_eq!(generated.cache_health, 1, "{case}");
                    assert_eq!(
                        generated.final_length,
                        i32::try_from(past + expected.len())?,
                        "{case}"
                    );
                    assert_eq!(&generated.tokens[..expected.len()], expected, "{case}");
                    assert!(
                        generated.tokens[expected.len()..]
                            .iter()
                            .all(|&token| token == -1)
                    );
                } else {
                    let outputs = control.run(&reference_input)?;
                    current[arm] = start.elapsed().as_nanos();
                    assert_eq!(
                        outputs[1].as_chunks::<2>().0[0],
                        i32_words(&[i32::try_from(past + expected.len())?])
                    );
                    let tokens: Vec<_> = outputs[0]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .copied()
                        .map(decode_i32)
                        .collect();
                    assert_eq!(&tokens[..expected.len()], expected, "{case} reference");
                }
            }
            if turn >= 3 {
                pairs.push(current);
            }
        }
        let cancelled_by_eos = candidate.run(Request {
            first: profile.packed.eos,
            ..req()
        })?;
        assert_eq!(cancelled_by_eos.final_length, i32::try_from(past)?);
        assert!(cancelled_by_eos.tokens.iter().all(|&token| token == -1));
        let slot = candidate
            .cache_ports()
            .iter()
            .position(|port| port.grows)
            .context("missing growing bank")?;
        let mut damaged = cache[slot].to_vec();
        damaged[0] = f16::NAN.to_bits();
        let mut invalid_cache = cache.clone();
        invalid_cache[slot] = &damaged;
        let invalid = candidate.run(Request {
            first: profile.packed.eos,
            cache: &invalid_cache,
            ..req()
        })?;
        assert_eq!(invalid.cache_health, 0, "{case} nonfinite cache guard");
        println!("{case} {}", serde_json::to_string(&pairs)?);
        let generated = linked_replay(
            &backend,
            candidate,
            &weighted,
            &fixture,
            profile,
            temporal,
            prepared,
            &mask,
            workspace.path(),
        )
        .with_context(|| format!("complete all-Rust compiled sequence for {case}"))?;
        assert_eq!(
            generated, profile.packed.expected,
            "{case} linked Rust sequence"
        );
        println!("{case} exact_linked_sequence=true");
    }
    assert_eq!(fs::read(&fixture.decoder)?, source);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // The test supplies model assets and fixture controls explicitly.
fn linked_replay(
    backend: &direct_ane::Backend,
    decoder: Program,
    weighted: &[u8],
    fixture: &Fixture,
    profile: &Case,
    temporal: temporal_attention::Candidate,
    prepared: temporal_attention::PreparedInput,
    mask: &[i32],
    workspace: &Path,
) -> Result<Vec<u32>> {
    use crate::execution::compact_decoder::prompt::{self, Output};
    use packed_sequence::{CachePort, CacheSource, Layout, PromptInput, TokenPolicy};

    let native_cache = workspace.join("linked-native");
    let encoder = backend.compile_onnx_fp16(&temporal.onnx, workspace, &native_cache)?;
    let ready = encoder
        .input_names()
        .map(|name| {
            let name = name.to_str()?;
            let values = if name == temporal.manifest.feature_input {
                &prepared.features
            } else if name == temporal.manifest.position_input {
                &prepared.positions
            } else if name == temporal.manifest.multiplicity_input {
                &prepared.log_multiplicity
            } else {
                anyhow::bail!("unexpected encoder port {name}");
            };
            Ok(values
                .iter()
                .map(|&value| f16::from_f32(value).to_bits())
                .collect::<Vec<_>>())
        })
        .collect::<Result<Vec<_>>>()?;
    let ready = ready.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let prefix = prompt::Prefix {
        hidden: &fixture.hidden,
        token_input: &fixture.token_input,
        logits: &fixture.logits,
        hidden_shape: profile.shape,
        tokens: &profile.tokens,
    };
    let mut bound = prompt::compile(backend, weighted, &prefix, workspace, &native_cache)?;
    let mut cache = Vec::new();
    for port in decoder.cache_ports() {
        let suffix = port
            .name
            .strip_prefix("past_key_values.")
            .context("unexpected benchmark cache naming")?;
        let values = bound
            .outputs
            .remove(&format!("present.{suffix}"))
            .context("missing compact prompt cache")?;
        let source = match values {
            Output::Dynamic(slot) => CacheSource::PromptOutput(slot),
            Output::Constant(values) => CacheSource::Constant(values),
        };
        cache.push(CachePort {
            name: port.name.clone(),
            shape: port.shape,
            grows: port.grows,
            source,
        });
    }
    let Some(Output::Dynamic(logits)) = bound.outputs.remove(&fixture.logits) else {
        anyhow::bail!("compact prompt has no dynamic projection");
    };
    let prompt_inputs = bound
        .program
        .input_names()
        .map(|name| {
            let name = name.to_str()?;
            if name == fixture.hidden {
                Ok(PromptInput::EncoderOutput(0))
            } else if name == LOG_MULTIPLICITY {
                Ok(PromptInput::AttentionBias)
            } else {
                anyhow::bail!("unexpected native prompt port {name}");
            }
        })
        .collect::<Result<_>>()?;
    let layout = Layout {
        prompt_inputs,
        logits,
        cache,
        prompt_length: profile.tokens.len(),
        capacity: profile.packed.capacity,
        cross_width: profile.shape[1],
        vocabulary: mask.len(),
    };
    let mut program =
        packed_sequence::Program::load_native(encoder, bound.program, decoder, layout)?;
    let mut start = vec![0; mask.len()];
    for &token in &profile.start_allowed {
        *start
            .get_mut(token)
            .context("unknown prefix token binding")? = 1;
    }
    let policy = TokenPolicy {
        allowed_at_start: &start,
        allowed: mask,
        eos: profile.packed.eos,
        limit: 128,
    };
    program.run(
        &ready,
        &prepared.log_multiplicity,
        &policy,
        &std::sync::atomic::AtomicBool::new(false),
    )
}
