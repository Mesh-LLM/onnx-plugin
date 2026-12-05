//! Build a resident CPU greedy loop around the guarded, provider-exported body.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{BufWriter, Seek, Write},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use half::f16;

use super::{CAUSAL_BIAS, LOG_MULTIPLICITY, Manifest, UPDATE_MASK, body};
use crate::execution::direct_ane;

#[cfg(any(test, target_arch = "aarch64"))]
pub(crate) mod block;
mod mil;
mod rescore;
#[cfg(test)]
mod tests;

use mil::{Op, Writer, tensor};

const CONTROLS: [&str; 5] = [
    "input_token",
    "past_length",
    "end_token",
    "allowed",
    "cross_bias",
];
const OUTPUTS: [&str; 3] = ["tokens", "final_length", "cache_health"];
const MARGINS: &str = "token_score_margins";

pub struct CachePort {
    pub name: String,
    pub shape: [usize; 4],
    pub grows: bool,
    body: String,
    native: String,
}

pub struct Artifact {
    directory: tempfile::TempDir,
    pub cache: Vec<CachePort>,
    capacity: usize,
    width: usize,
    vocabulary: usize,
    score_trace: bool,
}

pub struct Program {
    // Drop the dispatch handle before removing its MIL and associated blobs.
    native: direct_ane::Program,
    artifact: Artifact,
}

pub struct Request<'a> {
    pub first: i32,
    pub past_length: i32,
    pub eos: i32,
    pub allowed: &'a [i32],
    pub attention_bias: &'a [f32],
    /// Already padded row-major cache storage in `Program::cache_ports` order.
    pub cache: &'a [&'a [u16]],
}

pub struct Output {
    pub tokens: Vec<i32>,
    pub final_length: i32,
    pub cache_health: i32,
    pub(crate) score_margins: Option<Vec<f32>>,
    pub(crate) branch_window: Option<std::ops::Range<usize>>,
}

impl Artifact {
    pub fn compile(self, backend: &direct_ane::Backend, cache: &Path) -> Result<Program> {
        let mut inputs = vec![
            direct_ane::Port::new(CONTROLS[0], 2)?,
            direct_ane::Port::new(CONTROLS[1], 2)?,
            direct_ane::Port::new(CONTROLS[2], 2)?,
            direct_ane::Port::new(CONTROLS[3], words32(self.vocabulary)?)?,
            direct_ane::Port::new(CONTROLS[4], words32(self.width)?)?,
        ];
        for port in &self.cache {
            inputs.push(direct_ane::Port::new(&port.native, count(&port.shape)?)?);
        }
        let mut outputs = vec![
            direct_ane::Port::new(OUTPUTS[0], words32(self.capacity)?)?,
            direct_ane::Port::new(OUTPUTS[1], 2)?,
            direct_ane::Port::new(OUTPUTS[2], 2)?,
        ];
        if self.score_trace {
            outputs.push(direct_ane::Port::new(MARGINS, self.capacity)?);
        }
        // SAFETY: assemble emits these exact named ports and dimensions from
        // the validated body, with its own trusted weights in the same directory.
        let native = unsafe {
            backend.compile_cpu_words(
                &self.directory.path().join("model.mil"),
                cache,
                inputs,
                outputs,
            )
        }?;
        Ok(Program {
            native,
            artifact: self,
        })
    }
}

impl Program {
    pub fn cache_ports(&self) -> &[CachePort] {
        &self.artifact.cache
    }

    pub(crate) fn traces_scores(&self) -> bool {
        self.artifact.score_trace
    }

    pub fn run(&mut self, request: Request<'_>) -> Result<Output> {
        ensure!(
            usize::try_from(request.past_length).is_ok_and(|p| p < self.artifact.capacity)
                && usize::try_from(request.first).is_ok_and(|t| t < self.artifact.vocabulary)
                && usize::try_from(request.eos).is_ok_and(|t| t < self.artifact.vocabulary)
                && request.allowed.len() == self.artifact.vocabulary
                && request.attention_bias.len() == self.artifact.width,
            "invalid packed CPU controls"
        );
        let token = [request.first];
        let length = [request.past_length];
        let eos = [request.eos];
        let mut inputs = Vec::with_capacity(CONTROLS.len() + request.cache.len());
        for control in [&token[..], &length, &eos, request.allowed] {
            inputs.push(i32_words(control));
        }
        inputs.push(f32_words(request.attention_bias));
        inputs.extend_from_slice(request.cache);
        let [tokens, cursor, health, extra @ ..] = self.native.run(&inputs)? else {
            anyhow::bail!("invalid packed CPU output count")
        };
        let [cursor] = cursor.as_chunks::<2>().0 else {
            anyhow::bail!("invalid packed CPU cursor")
        };
        let [health] = health.as_chunks::<2>().0 else {
            anyhow::bail!("invalid packed CPU cache health")
        };
        Ok(Output {
            tokens: tokens
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(decode_i32)
                .collect(),
            final_length: decode_i32(*cursor),
            cache_health: decode_i32(*health),
            score_margins: extra.first().map(|values| {
                values
                    .iter()
                    .map(|&bits| f16::from_bits(bits).to_f32())
                    .collect()
            }),
            branch_window: None,
        })
    }
}

fn words32(values: usize) -> Result<usize> {
    values.checked_mul(2).context("oversized packed CPU port")
}

fn i32_words(values: &[i32]) -> &[u16] {
    // SAFETY: infallible byte view of a borrowed i32 buffer. Its alignment
    // meets u16's alignment and every bit pattern is a valid u16.
    unsafe {
        std::slice::from_raw_parts(
            values.as_ptr().cast(),
            size_of_val(values) / size_of::<u16>(),
        )
    }
}

fn f32_words(values: &[f32]) -> &[u16] {
    // SAFETY: infallible byte view of a borrowed f32 buffer. Its alignment
    // meets u16's alignment and every bit pattern is a valid u16.
    unsafe {
        std::slice::from_raw_parts(
            values.as_ptr().cast(),
            size_of_val(values) / size_of::<u16>(),
        )
    }
}

fn decode_i32(words: [u16; 2]) -> i32 {
    let [[a, b], [c, d]] = words.map(u16::to_ne_bytes);
    i32::from_ne_bytes([a, b, c, d])
}

pub fn assemble(
    body: &body::Body,
    export: &body::Export,
    manifest: &Manifest,
    logits: &str,
    scratch: &Path,
) -> Result<Artifact> {
    assemble_with_options(body, export, manifest, logits, scratch, Options::default())
}

#[derive(Default)]
pub(crate) struct Options {
    pub score_trace: bool,
    pub recheck_projection: bool,
    pub stop_gap: Option<f16>,
}

pub(crate) fn assemble_with_options(
    body: &body::Body,
    export: &body::Export,
    manifest: &Manifest,
    logits: &str,
    scratch: &Path,
    options: Options,
) -> Result<Artifact> {
    let score_trace = options.score_trace;
    ensure!(
        options.stop_gap.is_none() || score_trace,
        "packed score checks require continuation margins"
    );
    let source = fs::read_to_string(&export.mil).context("read exported cached body MIL")?;
    let flat = mil::flat(&source)?;
    ensure!(
        flat.inputs.keys().copied().collect::<BTreeSet<_>>()
            == body.input_names.values().map(String::as_str).collect()
            && flat.outputs.iter().copied().collect::<BTreeSet<_>>()
                == body.output_names.values().map(String::as_str).collect(),
        "packed loop does not match the exported body boundary"
    );
    let ty = |semantic: &str| -> Result<&[usize]> {
        let alias = body
            .input_names
            .get(semantic)
            .with_context(|| format!("missing body input {semantic}"))?;
        Ok(flat
            .inputs
            .get(alias.as_str())
            .context("missing MIL input")?)
    };
    let [1, 1, width] = ty(LOG_MULTIPLICITY)? else {
        anyhow::bail!("invalid cross-attention bias shape")
    };
    let width = *width;
    let capacity = manifest.cache_shape[2];
    let columns = body.token_table.columns;
    ensure!(
        ty(CAUSAL_BIAS)? == [1, 1, capacity]
            && ty(UPDATE_MASK)? == [1, 1, capacity, 1]
            && ty(body::TOKEN_ROW)? == [1, 1, columns]
            && ty(body::POSITION_ROW)? == [1, columns],
        "incompatible packed loop controller shape"
    );
    let controls = [
        LOG_MULTIPLICITY,
        CAUSAL_BIAS,
        UPDATE_MASK,
        body::TOKEN_ROW,
        body::POSITION_ROW,
    ];
    let mut cache = Vec::new();
    for name in body
        .input_names
        .keys()
        .filter(|name| !controls.contains(&name.as_str()))
    {
        let shape: [usize; 4] = ty(name)?
            .try_into()
            .context("packed cache requires rank four")?;
        let grows = manifest.banks.contains_key(name);
        ensure!(
            shape[0] == 1 && shape[2] == if grows { capacity } else { width },
            "packed cache time axis differs from its control input"
        );
        ensure!(
            !grows || shape == manifest.cache_shape,
            "packed cache layouts disagree"
        );
        cache.push(CachePort {
            body: body.input_names[name].clone(),
            name: name.clone(),
            native: format!("__pack_cache_{}", cache.len()),
            shape,
            grows,
        });
    }
    let growing: Vec<_> = cache.iter().filter(|port| port.grows).collect();
    ensure!(
        growing.len() == manifest.banks.len()
            && !growing.is_empty()
            && growing.len().checked_mul(2) == Some(cache.len()),
        "incomplete packed key/value cache boundary"
    );
    let vocabulary = body.vocabulary;
    let score = body
        .output_names
        .get(logits)
        .context("missing packed vocabulary projection")?;
    let bank_outputs: Vec<_> = growing
        .iter()
        .map(|port| {
            body.output_names
                .get(&manifest.banks[&port.name])
                .context("missing packed cache output")
        })
        .collect::<Result<_>>()?;
    ensure!(
        bank_outputs.len() + 1 == flat.outputs.len(),
        "unexpected packed output arity"
    );

    let directory = tempfile::Builder::new()
        .prefix("packed-cpu-mil-")
        .tempdir_in(scratch)?;
    let weights = directory.path().join("weights");
    fs::create_dir(&weights)?;
    let original_weights = export
        .mil
        .parent()
        .context("missing exported body directory")?
        .join("weights/weight.bin");
    fs::copy(original_weights, weights.join("weight.bin"))?;
    let lookups = lookup_file(&weights.join("lookup.bin"), body)?;
    let recheck = options
        .recheck_projection
        .then(|| rescore::Projection::new(body, &flat.ops, score, &weights))
        .transpose()?;
    let mut output = BufWriter::new(fs::File::create(directory.path().join("model.mil"))?);
    let [cap, vocab, channel] = [capacity, vocabulary, columns];
    let mut inputs = vec![
        (CONTROLS[0], tensor("int32", &[1])),
        (CONTROLS[1], tensor("int32", &[1])),
        (CONTROLS[2], tensor("int32", &[1])),
        (CONTROLS[3], tensor("int32", &[1, 1, vocab])),
        (CONTROLS[4], tensor("fp32", &[1, 1, width])),
    ];
    inputs.extend(
        cache
            .iter()
            .map(|port| (port.native.as_str(), tensor("fp16", &port.shape))),
    );
    for line in flat.header {
        writeln!(output, "{line}")?;
    }
    writeln!(
        output,
        "func main<ios18>({}) {{",
        inputs
            .iter()
            .map(|(name, ty)| format!("{ty} {name}"))
            .collect::<Vec<_>>()
            .join(", ")
    )?;
    for op in flat.ops.iter().filter(|op| op.kind == "const") {
        writeln!(output, "{}", op.line)?;
    }

    let mut writer = Writer::default();
    let [tokens, positions, ids] = lookups.map(|(kind, dims, offset)| {
        let ty = tensor(kind, &dims);
        writer.literal(&ty, &format!("{ty}(BLOBFILE(path = string(\"@model_path/weights/lookup.bin\"), offset = uint64({offset})))"))
    });
    let original_projection = recheck
        .as_ref()
        .map(|projection| projection.literal(&mut writer));
    let zero = writer.integer(0);
    let one = writer.integer(1);
    let axis2 = writer.integer(2);
    let invalid = writer.integer(-1);
    let capacity_bound = writer.integer(i32::try_from(cap)?);
    let vocabulary_bound = writer.integer(i32::try_from(vocab)?);
    let offsets = writer.vector(&(0..i32::try_from(cap)?).collect::<Vec<_>>());
    let empty = writer.vector(&vec![-1; cap]);
    let squeeze_axis = writer.vector(&[0]);
    let max_axis = writer.vector(&[-1]);
    let row_shape = writer.vector(&[1, 1, i32::try_from(channel)?]);
    let flag_shape = writer.vector(&[1]);
    let bias_shape = writer.vector(&[1, 1, i32::try_from(cap)?]);
    // After indexed cache-write lowering the temporary update tensor is dead.
    let flag = writer.bool(true);
    let no = writer.bool(false);
    let positive_inf = writer.literal("fp16", "fp16(inf)");
    let negative_inf = writer.literal("fp16", "fp16(-inf)");
    let half_zero = writer.literal("fp16", "fp16(0)");
    let stop_gap = options
        .stop_gap
        .map(|value| writer.literal("fp16", &format!("fp16({})", value.to_f32())));
    let half_dtype = writer.literal("string", "string(\"fp16\")");
    let bool_dtype = writer.literal("string", "string(\"bool\")");
    let int_dtype = writer.literal("string", "string(\"int32\")");
    let scatter_mode = writer.literal("string", "string(\"update\")");
    let allowed = writer.cast(CONTROLS[3], &tensor("bool", &[1, 1, vocab]), &bool_dtype);
    writer.operation(
        &tensor("fp16", &[1, 1, width]),
        "cast",
        &body.input_names[LOG_MULTIPLICITY],
        &[("dtype", &half_dtype), ("x", CONTROLS[4])],
    );
    for port in cache.iter().filter(|port| !port.grows) {
        writer.operation(
            &tensor("fp16", &port.shape),
            "identity",
            &port.body,
            &[("x", &port.native)],
        );
    }
    let scalar_bool = tensor("bool", &[1]);
    let scalar_int = tensor("int32", &[1]);
    let output_tokens = tensor("int32", &[cap]);
    let output_margins = tensor("fp16", &[cap]);
    let initial_margins = if score_trace {
        let shape = writer.vector(&[i32::try_from(cap)?]);
        Some(writer.emit(
            &output_margins,
            "fill",
            &[("shape", &shape), ("value", &half_zero)],
        ))
    } else {
        None
    };
    let state_types: Vec<_> = [
        scalar_int.clone(),
        scalar_int.clone(),
        output_tokens.clone(),
    ]
    .into_iter()
    .chain(growing.iter().map(|port| tensor("fp16", &port.shape)))
    .chain(score_trace.then(|| output_margins.clone()))
    .collect();
    let results: Vec<_> = state_types.iter().map(|_| writer.name()).collect();
    let header: Vec<_> = state_types.iter().map(|_| writer.name()).collect();
    let state: Vec<_> = state_types.iter().map(|_| writer.name()).collect();
    let binds = |names: &[String]| {
        state_types
            .iter()
            .zip(names)
            .map(|(ty, name)| format!("{ty} {name}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let initial: Vec<_> = [CONTROLS[0], CONTROLS[1], empty.as_str()]
        .into_iter()
        .chain(growing.iter().map(|port| port.native.as_str()))
        .chain(initial_margins.as_deref())
        .collect();
    writer.line(&format!(
        "{} = while_loop(loop_vars = ({}))[name = string(\"packed_generation\")]",
        binds(&results),
        initial.join(", ")
    ));
    writer.line(&format!("({}) {{", binds(&header)));
    let valid = writer.emit(
        &scalar_bool,
        "greater_equal",
        &[("x", &header[0]), ("y", &zero)],
    );
    let in_vocab = writer.emit(
        &scalar_bool,
        "less",
        &[("x", &header[0]), ("y", &vocabulary_bound)],
    );
    let in_cache = writer.emit(
        &scalar_bool,
        "less",
        &[("x", &header[1]), ("y", &capacity_bound)],
    );
    let unfinished = writer.emit(
        &scalar_bool,
        "not_equal",
        &[("x", &header[0]), ("y", CONTROLS[2])],
    );
    let valid_token = writer.emit(
        &scalar_bool,
        "logical_and",
        &[("x", &valid), ("y", &in_vocab)],
    );
    let can_run = writer.emit(
        &scalar_bool,
        "logical_and",
        &[("x", &valid_token), ("y", &in_cache)],
    );
    let condition = writer.emit(
        &scalar_bool,
        "logical_and",
        &[("x", &can_run), ("y", &unfinished)],
    );
    let condition = writer.emit(
        "bool",
        "squeeze",
        &[("axes", &squeeze_axis), ("x", &condition)],
    );
    writer.line(&format!("}} -> ({condition})"));
    writer.line(&format!("({}) {{", binds(&state)));

    let gather = |writer: &mut Writer, table: &str, index: &str| {
        writer.emit(
            &tensor("fp16", &[1, channel]),
            "gather",
            &[
                ("axis", &zero),
                ("batch_dims", &zero),
                ("indices", index),
                ("validate_indices", &flag),
                ("x", table),
            ],
        )
    };
    let token = gather(&mut writer, &tokens, &state[0]);
    writer.operation(
        &tensor("fp16", &[1, 1, channel]),
        "reshape",
        &body.input_names[body::TOKEN_ROW],
        &[("shape", &row_shape), ("x", &token)],
    );
    let position = gather(&mut writer, &positions, &state[1]);
    writer.operation(
        &tensor("fp16", &[1, channel]),
        "identity",
        &body.input_names[body::POSITION_ROW],
        &[("x", &position)],
    );
    let visible = writer.emit(
        &tensor("bool", &[cap]),
        "less_equal",
        &[("x", &offsets), ("y", &state[1])],
    );
    let causal = writer.emit(
        &tensor("fp16", &[cap]),
        "select",
        &[("cond", &visible), ("a", &half_zero), ("b", &negative_inf)],
    );
    writer.operation(
        &tensor("fp16", &[1, 1, cap]),
        "reshape",
        &body.input_names[CAUSAL_BIAS],
        &[("shape", &bias_shape), ("x", &causal)],
    );
    for (port, current) in growing.iter().zip(&state[3..]) {
        writer.operation(
            &tensor("fp16", &port.shape),
            "identity",
            &port.body,
            &[("x", current)],
        );
    }
    let rewrites = rewrite_body(&flat.ops, body, &growing, &bank_outputs)?;
    let carry = EmitOptimizations {
        axis: &axis2,
        cursor: &state[1],
        mode: &scatter_mode,
        validate: &flag,
    };
    rewrites.emit(&mut writer, &carry)?;

    let scores = tensor("fp16", &[1, 1, vocab]);
    let eligible = tensor("bool", &[1, 1, vocab]);
    let abs = writer.emit(&scores, "abs", &[("x", score)]);
    let finite = writer.emit(&eligible, "less", &[("x", &abs), ("y", &positive_inf)]);
    let permit = writer.emit(&eligible, "logical_and", &[("x", &finite), ("y", &allowed)]);
    let filtered = writer.emit(
        &scores,
        "select",
        &[("cond", &permit), ("a", score), ("b", &negative_inf)],
    );
    let best = writer.emit(
        &tensor("fp16", &[1, 1, 1]),
        "reduce_max",
        &[("axes", &max_axis), ("keep_dims", &flag), ("x", &filtered)],
    );
    let ties = writer.emit(&eligible, "equal", &[("x", score), ("y", &best)]);
    let winners = writer.emit(&eligible, "logical_and", &[("x", &ties), ("y", &permit)]);
    let eligible_ids = writer.emit(
        &tensor("int32", &[1, 1, vocab]),
        "select",
        &[("cond", &winners), ("a", &ids), ("b", &invalid)],
    );
    let chosen = writer.emit(
        &tensor("int32", &[1, 1]),
        "reduce_max",
        &[
            ("axes", &max_axis),
            ("keep_dims", &no),
            ("x", &eligible_ids),
        ],
    );
    let leading = writer.reshape(&chosen, "int32", &[1], &flag_shape);
    let (next_token, projection_gap) =
        if let (Some(projection), Some(weights)) = (recheck, original_projection) {
            projection.pick(
                &mut writer,
                rescore::Choices {
                    table: &weights,
                    scores: &filtered,
                    allowed: &permit,
                    ids: &ids,
                    leading: &leading,
                    best: &best,
                    negative_inf: &negative_inf,
                    capture_gap: score_trace,
                },
            )?
        } else {
            (leading, None)
        };
    let write_at = writer.emit(&scalar_int, "sub", &[("x", &state[1]), ("y", CONTROLS[1])]);
    let new_tokens = writer.emit(
        &output_tokens,
        "scatter",
        &[
            ("axis", &zero),
            ("data", &state[2]),
            ("indices", &write_at),
            ("mode", &scatter_mode),
            ("updates", &next_token),
            ("validate_indices", &flag),
        ],
    );
    let advanced = writer.emit(&scalar_int, "add", &[("x", &state[1]), ("y", &one)]);
    let mut loop_token = next_token.clone();
    let margins = if score_trace {
        let gap = projection_gap.unwrap_or_else(|| {
            let candidate = writer.emit(&eligible, "not_equal", &[("x", &ids), ("y", &next_token)]);
            let other = writer.emit(
                &scores,
                "select",
                &[("cond", &candidate), ("a", &filtered), ("b", &negative_inf)],
            );
            let second = writer.emit(
                &tensor("fp16", &[1, 1, 1]),
                "reduce_max",
                &[("axes", &max_axis), ("keep_dims", &flag), ("x", &other)],
            );
            let gap = writer.emit(
                &tensor("fp16", &[1, 1, 1]),
                "sub",
                &[("x", &best), ("y", &second)],
            );
            writer.reshape(&gap, "fp16", &[1], &flag_shape)
        });
        if let Some(stop_gap) = &stop_gap {
            let confident = writer.emit(&scalar_bool, "greater", &[("x", &gap), ("y", stop_gap)]);
            // Keep the emitted token and its margin for the host's check.
            // The invalid next input stops only the packed continuation.
            loop_token = writer.emit(
                &scalar_int,
                "select",
                &[("cond", &confident), ("a", &next_token), ("b", &invalid)],
            );
        }
        let previous = state.last().context("missing packed score state")?;
        Some(writer.emit(
            &output_margins,
            "scatter",
            &[
                ("axis", &zero),
                ("data", previous),
                ("indices", &write_at),
                ("mode", &scatter_mode),
                ("updates", &gap),
                ("validate_indices", &flag),
            ],
        ))
    } else {
        None
    };
    let returns: Vec<_> = [loop_token.as_str(), advanced.as_str(), new_tokens.as_str()]
        .into_iter()
        .chain(bank_outputs.iter().map(|name| name.as_str()))
        .chain(margins.as_deref())
        .collect();
    writer.line(&format!("}} -> ({});", returns.join(", ")));
    writer.operation(
        &output_tokens,
        "identity",
        OUTPUTS[0],
        &[("x", &results[2])],
    );
    writer.operation(&scalar_int, "identity", OUTPUTS[1], &[("x", &results[1])]);
    let mut healthy = Vec::new();
    for (bank, state) in growing.iter().zip(&results[3..]) {
        let abs = writer.emit(&tensor("fp16", &bank.shape), "abs", &[("x", state)]);
        let finite = writer.emit(
            &tensor("bool", &bank.shape),
            "less",
            &[("x", &abs), ("y", &positive_inf)],
        );
        let bits = writer.cast(&finite, &tensor("int32", &bank.shape), &int_dtype);
        healthy.push(writer.emit("int32", "reduce_min", &[("keep_dims", &no), ("x", &bits)]));
    }
    let stacked = writer.emit(
        &tensor("int32", &[healthy.len()]),
        "stack",
        &[
            ("axis", &zero),
            ("values", &format!("({})", healthy.join(", "))),
        ],
    );
    writer.operation(
        &scalar_int,
        "reduce_min",
        OUTPUTS[2],
        &[("keep_dims", &flag), ("x", &stacked)],
    );
    let mut output_names = OUTPUTS.to_vec();
    if score_trace {
        writer.operation(
            &output_margins,
            "identity",
            MARGINS,
            &[("x", results.last().context("missing packed score result")?)],
        );
        output_names.push(MARGINS);
    }
    writer.line(&format!("}} -> ({});", output_names.join(", ")));
    writer.line("}");
    writer.finish(&mut output)?;
    output.flush()?;
    Ok(Artifact {
        directory,
        cache,
        capacity,
        width,
        vocabulary,
        score_trace,
    })
}

fn count(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |total, size| total.checked_mul(*size))
        .context("packed tensor size overflow")
}

type Blob = (&'static str, Vec<usize>, u64);

fn lookup_file(path: &Path, body: &body::Body) -> Result<[Blob; 3]> {
    let mut file = BufWriter::new(fs::File::create(path)?);
    // Core ML blob storage v2 uses a 64-byte file header and one aligned
    // 64-byte metadata record before each tensor payload.
    file.write_all(&3u32.to_le_bytes())?;
    file.write_all(&2u32.to_le_bytes())?;
    file.write_all(&[0; 56])?;
    let half_table = |file: &mut BufWriter<fs::File>, table: &body::Embeddings| -> Result<Blob> {
        ensure!(
            table.columns > 0 && table.values.len().is_multiple_of(table.columns),
            "bad packed embedding shape"
        );
        let record = blob_record(file, 1, words32(table.values.len())?)?;
        for &value in &table.values {
            ensure!(
                value.is_finite() && value.abs() <= 65504.0,
                "embedding cannot be rounded to finite FP16"
            );
            file.write_all(&f16::from_f32(value).to_bits().to_le_bytes())?;
        }
        Ok((
            "fp16",
            vec![table.values.len() / table.columns, table.columns],
            record,
        ))
    };
    let token = half_table(&mut file, &body.token_table)?;
    let position = half_table(&mut file, &body.position_table)?;
    let bytes = body
        .vocabulary
        .checked_mul(size_of::<i32>())
        .context("oversized token table")?;
    let record = blob_record(&mut file, 14, bytes)?;
    for token in 0..i32::try_from(body.vocabulary)? {
        file.write_all(&token.to_le_bytes())?;
    }
    file.flush()?;
    Ok([
        token,
        position,
        ("int32", vec![1, 1, body.vocabulary], record),
    ])
}

fn blob_record(file: &mut (impl Write + Seek), dtype: u32, bytes: usize) -> Result<u64> {
    let start = file.stream_position()?;
    let padding = ((64 - start % 64) % 64) as usize;
    file.write_all(&[0; 64][..padding])?;
    let record = start + padding as u64;
    file.write_all(&0xdead_beefu32.to_le_bytes())?;
    file.write_all(&dtype.to_le_bytes())?;
    file.write_all(&u64::try_from(bytes)?.to_le_bytes())?;
    file.write_all(&(record + 64).to_le_bytes())?;
    file.write_all(&[0; 40])?;
    Ok(record)
}

enum Edit<'a> {
    Keep,
    Scatter {
        previous: &'a str,
        row: &'a str,
    },
    Attention {
        query: &'a Op<'a>,
        keys: &'a str,
        values: &'a str,
        bias: &'a str,
        scale: usize,
    },
}

struct Rewrites<'a>(Vec<(&'a Op<'a>, Edit<'a>)>);

struct EmitOptimizations<'a> {
    axis: &'a str,
    cursor: &'a str,
    mode: &'a str,
    validate: &'a str,
}

impl Rewrites<'_> {
    fn emit(&self, writer: &mut Writer, scatter: &EmitOptimizations<'_>) -> Result<()> {
        for (op, edit) in &self.0 {
            match *edit {
                Edit::Keep => writer.line(op.line),
                Edit::Scatter { previous, row } => writer.operation(
                    op.ty,
                    "scatter",
                    op.name,
                    &[
                        ("axis", scatter.axis),
                        ("data", previous),
                        ("indices", scatter.cursor),
                        ("mode", scatter.mode),
                        ("updates", row),
                        ("validate_indices", scatter.validate),
                    ],
                ),
                Edit::Attention {
                    query,
                    keys,
                    values,
                    bias,
                    scale,
                } => {
                    // The source query already includes the usual scaled-dot
                    // product factor. Undo it before the fused operation.
                    let factor = writer.literal("fp16", &format!("fp16({scale})"));
                    let q = writer.emit(query.ty, "mul", &[("x", query.name), ("y", &factor)]);
                    writer.operation(
                        op.ty,
                        "scaled_dot_product_attention",
                        op.name,
                        &[
                            ("query", &q),
                            ("key", keys),
                            ("value", values),
                            ("attn_mask", bias),
                        ],
                    );
                }
            }
        }
        Ok(())
    }
}

fn rewrite_body<'a>(
    operations: &'a [Op<'a>],
    body: &body::Body,
    growing: &[&CachePort],
    outputs: &[&String],
) -> Result<Rewrites<'a>> {
    let index: BTreeMap<_, _> = operations.iter().map(|op| (op.name, op)).collect();
    let find = |name: &str| {
        index
            .get(name)
            .copied()
            .with_context(|| format!("missing MIL value producer {name}"))
    };
    let banks: BTreeMap<_, _> = outputs
        .iter()
        .zip(growing)
        .map(|(name, &port)| (name.as_str(), port))
        .collect();
    let write_mask = &body.input_names[UPDATE_MASK];
    let biases = [
        &body.input_names[LOG_MULTIPLICITY],
        &body.input_names[CAUSAL_BIAS],
    ];
    let mut edits = Vec::new();
    let mut stores = 0;
    let mut fused = 0;
    for op in operations {
        let edit = if let Some(port) = banks.get(op.name) {
            ensure!(
                op.kind == "add" && mil::half_shape(op.ty)? == port.shape,
                "invalid exported cache update"
            );
            let (mut new, mut old) = (find(op.input("x")?)?, find(op.input("y")?)?);
            if new.name.ends_with("_old_rows") {
                std::mem::swap(&mut new, &mut old);
            }
            ensure!(
                new.kind == "mul"
                    && old.kind == "mul"
                    && new.name.ends_with("_new_row")
                    && old.name.ends_with("_old_rows")
                    && new.input("y")? == write_mask
                    && old.input("x")? == port.body
                    && old.input("y")? == "__mesh_body_update_retain",
                "unexpected cache write arithmetic"
            );
            let row = find(new.input("x")?)?;
            ensure!(
                mil::half_shape(row.ty)? == [1, port.shape[1], 1, port.shape[3]],
                "cache update is not one row"
            );
            stores += 1;
            Edit::Scatter {
                previous: old.input("x")?,
                row: row.name,
            }
        } else if op.kind == "matmul"
            && index
                .get(op.input("x")?)
                .is_some_and(|op| op.kind == "softmax")
        {
            let probabilities = find(op.input("x")?)?;
            let scores = find(probabilities.input("x")?)?;
            ensure!(
                scores.kind == "add",
                "packed attention requires a supported bias"
            );
            let (mut dot, mut bias) = (scores.input("x")?, scores.input("y")?);
            if biases.iter().any(|name| *name == dot) {
                std::mem::swap(&mut dot, &mut bias);
            }
            ensure!(
                biases.iter().any(|name| *name == bias),
                "unrecognized packed attention bias"
            );
            let dot = find(dot)?;
            ensure!(dot.kind == "matmul", "unexpected score producer");
            let softmax_axis = find(probabilities.input("axis")?)?;
            ensure!(
                softmax_axis.kind == "const"
                    && (softmax_axis.line.contains("val = int32(2)")
                        || softmax_axis.line.contains("val = int32(-1)")),
                "unsupported packed attention softmax axis"
            );
            for multiplication in [op, dot] {
                for key in ["transpose_x", "transpose_y"] {
                    let flag = find(multiplication.input(key)?)?;
                    ensure!(
                        flag.kind == "const" && flag.line.contains("val = bool(false)"),
                        "unexpected packed attention transpose flag"
                    );
                }
            }
            let transpose = find(dot.input("y")?)?;
            ensure!(
                transpose.kind == "transpose",
                "missing packed attention key transpose"
            );
            let permutation = find(transpose.input("perm")?)?;
            ensure!(
                permutation.kind == "const" && permutation.line.contains("([0, 2, 1])"),
                "unsupported packed attention key permutation"
            );
            let query = find(dot.input("x")?)?;
            let key = find(transpose.input("x")?)?;
            let payload = find(op.input("y")?)?;
            let query_shape = mil::half_shape(query.ty)?;
            let [heads, 1, dim] = query_shape.as_slice() else {
                anyhow::bail!("unsupported packed query layout")
            };
            let key_shape = mil::half_shape(key.ty)?;
            let [key_heads, _, key_dim] = key_shape.as_slice() else {
                anyhow::bail!("unsupported packed key layout")
            };
            ensure!(
                heads == key_heads
                    && dim == key_dim
                    && mil::half_shape(payload.ty)? == key_shape
                    && mil::half_shape(op.ty)? == query_shape,
                "incompatible attention operands"
            );
            let scale = dim.isqrt();
            ensure!(
                scale * scale == *dim,
                "packed convention requires an exact query scale"
            );
            fused += 1;
            Edit::Attention {
                query,
                keys: key.name,
                values: payload.name,
                bias,
                scale,
            }
        } else {
            Edit::Keep
        };
        edits.push((op, edit));
    }
    ensure!(
        stores == growing.len() && fused == growing.len(),
        "incomplete packed cache or attention lowering"
    );
    let mut live: BTreeSet<_> = body.output_names.values().map(String::as_str).collect();
    let mut kept = Vec::new();
    for (op, edit) in edits.into_iter().rev() {
        if !live.contains(op.name) || op.kind == "const" {
            continue;
        }
        match &edit {
            Edit::Keep => live.extend(op.operands()),
            Edit::Scatter { previous, row } => live.extend([*previous, *row]),
            Edit::Attention {
                query,
                keys,
                values,
                bias,
                ..
            } => live.extend([query.name, *keys, *values, *bias]),
        }
        kept.push((op, edit));
    }
    ensure!(
        !live.contains(write_mask.as_str()),
        "unlowered packed cache update mask use"
    );
    kept.reverse();
    Ok(Rewrites(kept))
}
