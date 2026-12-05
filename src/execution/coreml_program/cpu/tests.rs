use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::Instant,
};

use serde::Deserialize;

use super::*;
use crate::execution::{direct_ane, packed_sequence};

#[derive(Deserialize)]
struct Fixture {
    package: PathBuf,
    inputs: Vec<FixturePort>,
    outputs: BTreeMap<String, Vec<i32>>,
    sequence: Option<SequenceFixture>,
}

#[derive(Deserialize)]
struct SequenceFixture {
    dylib: PathBuf,
    encoder_mil: PathBuf,
    prompt_mil: PathBuf,
    encoder_inputs: Vec<NativePort>,
    encoder_output: NativePort,
    prompt_inputs: Vec<NativePort>,
    prompt_outputs: Vec<NativePort>,
    logits_slot: usize,
    cache: Vec<CacheFixture>,
    start_allowed: Vec<usize>,
}

#[derive(Deserialize)]
struct NativePort {
    name: String,
    size: usize,
    file: Option<PathBuf>,
    source: Option<String>,
}

#[derive(Deserialize)]
struct CacheFixture {
    name: String,
    shape: [usize; 4],
    grows: bool,
    output_slot: Option<usize>,
    constant_port: Option<String>,
}

#[derive(Deserialize)]
struct FixturePort {
    name: String,
    shape: Vec<usize>,
    kind: String,
    file: PathBuf,
    length: Option<usize>,
}

enum Values {
    Fp16(Vec<u16>),
    Fp32(Vec<f32>),
    I32(Vec<i32>),
}

impl Values {
    fn load(root: &Path, port: &FixturePort) -> Result<Self> {
        let bytes = fs::read(root.join(&port.file))?;
        Ok(match port.kind.as_str() {
            "f16" => Self::Fp16(decode(&bytes, u16::from_le_bytes)?),
            "f32" => Self::Fp32(decode(&bytes, f32::from_le_bytes)?),
            "i32" => Self::I32(decode(&bytes, i32::from_le_bytes)?),
            other => anyhow::bail!("unknown fixture port {other}"),
        })
    }

    fn data_type(&self) -> DataType {
        match self {
            Self::Fp16(_) => DataType::Float16,
            Self::Fp32(_) => DataType::Float32,
            Self::I32(_) => DataType::Int32,
        }
    }

    fn binding(&self, port: &FixturePort) -> Input<'_> {
        match (self, port.length) {
            (Self::Fp16(values), Some(length)) => Input::PaddedCache { values, length },
            (Self::Fp16(values), None) => Input::Fp16(values),
            (Self::Fp32(values), _) => Input::Fp32(values),
            (Self::I32(values), _) => Input::I32(values),
        }
    }
}

fn decode<T, const N: usize>(bytes: &[u8], parse: impl Fn([u8; N]) -> T) -> Result<Vec<T>> {
    let (values, tail) = bytes.as_chunks::<N>();
    ensure!(tail.is_empty(), "truncated fixture port");
    Ok(values.iter().copied().map(parse).collect())
}

#[test]
#[ignore = "requires a trusted compiled CPU loop and reference cache fixture"]
fn compiled_cpu_loop_preserves_tokens_and_cursor() -> Result<()> {
    let root = std::env::var_os("ONNX_PACKED_CPU_FIXTURE").context("missing fixture directory")?;
    let root = Path::new(&root);
    let fixtures: BTreeMap<String, Fixture> =
        serde_json::from_slice(&fs::read(root.join("fixture.json"))?)?;
    ensure!(!fixtures.is_empty(), "missing compiled model fixtures");
    for (case, fixture) in fixtures {
        let values = fixture
            .inputs
            .iter()
            .map(|port| Values::load(root, port))
            .collect::<Result<Vec<_>>>()?;
        let ports: Vec<_> = values
            .iter()
            .zip(&fixture.inputs)
            .map(|(values, port)| Port {
                name: &port.name,
                shape: &port.shape,
                data_type: values.data_type(),
            })
            .collect();
        let mut program = Program::load(&fixture.package, &ports)?;
        let mut inputs: Vec<_> = values
            .iter()
            .zip(&fixture.inputs)
            .map(|(values, port)| values.binding(port))
            .collect();
        let names: Vec<_> = fixture
            .outputs
            .keys()
            .map(|name| NSString::from_str(name))
            .collect();
        let mut tensors: Vec<_> = fixture
            .outputs
            .values()
            .map(|values| vec![0; values.len()])
            .collect();
        let mut run = |inputs: &[Input<'_>]| -> Result<()> {
            let mut outputs: Vec<_> = names
                .iter()
                .zip(&mut tensors)
                .map(|(name, values)| (&**name, values.as_mut_slice()))
                .collect();
            program.predict_i32(inputs, &mut outputs)?;
            for (actual, expected) in tensors.iter().zip(fixture.outputs.values()) {
                assert_eq!(actual, expected, "{case}");
            }
            Ok(())
        };
        run(&inputs)?;
        let pad_port = inputs
            .iter()
            .position(|input| matches!(input, Input::PaddedCache { .. }))
            .context("fixture must exercise a padded cache port")?;
        let correct = std::mem::replace(
            &mut inputs[pad_port],
            Input::PaddedCache {
                values: &[],
                length: 1,
            },
        );
        ensure!(
            run(&inputs).is_err(),
            "undersized decoder cache should fail before prediction"
        );
        inputs[pad_port] = correct;
        let mut times = Vec::new();
        for _ in 0..24 {
            let start = Instant::now();
            run(&inputs)?;
            times.push(start.elapsed().as_nanos());
        }
        println!("{case} {times:?}");
    }
    Ok(())
}

#[test]
#[ignore = "requires a trusted fixture of compiled ANE and CPU programs"]
fn packed_sequence_runs_encoder_prompt_and_decode() -> Result<()> {
    use packed_sequence::{CachePort, CacheSource, Layout, PromptInput, TokenPolicy};

    let root = std::env::var_os("ONNX_PACKED_CPU_FIXTURE").context("missing fixture directory")?;
    let root = Path::new(&root);
    let fixtures: BTreeMap<String, Fixture> =
        serde_json::from_slice(&fs::read(root.join("fixture.json"))?)?;
    ensure!(!fixtures.is_empty(), "missing packed sequence fixtures");
    let compile_ports = |ports: &[NativePort]| {
        ports
            .iter()
            .map(|port| direct_ane::Port::new(&port.name, port.size))
            .collect::<Result<_>>()
    };
    for (case, fixture) in fixtures {
        let sequence = fixture.sequence.context("missing compiled stages")?;
        // SAFETY: The environment points to a trusted fixture exported by the
        // native compiler and containing the pinned shim implementing this ABI.
        let backend = unsafe { direct_ane::Backend::load(&sequence.dylib) }?;
        let native_cache = root.join("native-cache");
        // SAFETY: The trusted exporter reads the exact names and buffer sizes
        // from the corresponding compiled encoder and prompt MIL programs.
        let (encoder, prompt) = unsafe {
            let encoder = backend.compile(
                &sequence.encoder_mil,
                &native_cache,
                compile_ports(&sequence.encoder_inputs)?,
                compile_ports(std::slice::from_ref(&sequence.encoder_output))?,
            )?;
            let prompt = backend.compile(
                &sequence.prompt_mil,
                &native_cache,
                compile_ports(&sequence.prompt_inputs)?,
                compile_ports(&sequence.prompt_outputs)?,
            )?;
            (encoder, prompt)
        };
        let read = |name: &str| {
            let port = fixture
                .inputs
                .iter()
                .find(|port| port.name == name)
                .context("missing fixture input")?;
            Values::load(root, port)
        };
        let cache = sequence
            .cache
            .into_iter()
            .map(|port| {
                let source = match (port.output_slot, port.constant_port) {
                    (Some(slot), None) => CacheSource::PromptOutput(slot),
                    (None, Some(name)) => {
                        let Values::Fp16(values) = read(&name)? else {
                            anyhow::bail!("cache constant is not FP16")
                        };
                        CacheSource::Constant(values.into_boxed_slice())
                    }
                    _ => anyhow::bail!("ambiguous fixture cache binding"),
                };
                Ok(CachePort {
                    name: port.name,
                    shape: port.shape,
                    grows: port.grows,
                    source,
                })
            })
            .collect::<Result<_>>()?;
        let prompt_inputs = sequence
            .prompt_inputs
            .iter()
            .map(|port| match port.source.as_deref() {
                Some("encoder") => Ok(PromptInput::EncoderOutput(0)),
                Some("bias") => Ok(PromptInput::AttentionBias),
                _ => anyhow::bail!("unexpected prompt binding"),
            })
            .collect::<Result<_>>()?;
        let Values::I32(allowed) = read("allowed")? else {
            anyhow::bail!("expected an integer vocabulary mask")
        };
        let Values::Fp32(bias) = read("cross_bias")? else {
            anyhow::bail!("expected FP32 bias")
        };
        let scalar = |name: &str| {
            let Values::I32(value) = read(name)? else {
                anyhow::bail!("expected integer scalar")
            };
            let [value] = value.as_slice() else {
                anyhow::bail!("expected scalar value")
            };
            Ok(*value)
        };
        let eos = scalar("end_token")?;
        let initial = scalar("input_token")?;
        let prompt_length = usize::try_from(scalar("past_length")?)?;
        let tokens = &fixture.outputs["tokens"];
        let cursor = usize::try_from(fixture.outputs["final_length"][0])?;
        let expected: Vec<_> = std::iter::once(initial)
            .chain(tokens[..cursor - prompt_length].iter().copied())
            .take_while(|&token| token != eos)
            .map(u32::try_from)
            .collect::<std::result::Result<_, _>>()?;
        let mut program = packed_sequence::Program::load(
            encoder,
            prompt,
            &fixture.package,
            Layout {
                prompt_inputs,
                logits: sequence.logits_slot,
                cache,
                prompt_length,
                capacity: tokens.len(),
                cross_width: bias.len(),
                vocabulary: allowed.len(),
            },
        )?;
        let encoder_inputs = sequence
            .encoder_inputs
            .into_iter()
            .map(|port| {
                let file = port.file.context("encoder port has no fixture data")?;
                decode(&fs::read(root.join(file))?, u16::from_le_bytes)
            })
            .collect::<Result<Vec<_>>>()?;
        let encoder_inputs: Vec<_> = encoder_inputs.iter().map(Vec::as_slice).collect();
        let mut start = vec![0; allowed.len()];
        for token in sequence.start_allowed {
            start[token] = 1;
        }
        let mut policy = TokenPolicy {
            allowed_at_start: &start,
            allowed: &allowed,
            eos,
            limit: 128,
        };
        let cancel = AtomicBool::new(false);
        let mut times = Vec::new();
        for round in 0..28 {
            let begin = Instant::now();
            let actual = program.run(&encoder_inputs, &bias, &policy, &cancel)?;
            if round >= 4 {
                times.push(begin.elapsed().as_nanos());
            }
            assert_eq!(actual, expected, "{case}");
        }
        for limit in [1, 2, 8] {
            policy.limit = limit;
            assert_eq!(
                program.run(&encoder_inputs, &bias, &policy, &cancel)?,
                expected[..expected.len().min(limit)],
                "{case}, limit {limit}"
            );
        }
        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        ensure!(
            program
                .run(&encoder_inputs, &bias, &policy, &cancel)
                .is_err()
        );
        println!("{case} {times:?}");
    }
    Ok(())
}
