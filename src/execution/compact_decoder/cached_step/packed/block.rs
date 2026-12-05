//! Compose provider-exported decoder steps into a flat, fixed-width program.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{BufWriter, Write},
    num::NonZeroUsize,
    path::Path,
};

use anyhow::{Context, Result, ensure};

use super::{CAUSAL_BIAS, Manifest, body, count, direct_ane, mil, rescore};
use mil::{Writer, half_shape, tensor};

#[cfg(target_arch = "aarch64")]
mod branch_projection;
#[cfg(target_arch = "aarch64")]
mod continuation;
mod head;
mod weights;
#[cfg(target_arch = "aarch64")]
pub(crate) use continuation::{BranchPolicy, Continuation, ContinuationContract};
// Every tile and slot index must be exactly representable on an FP16 port.
pub(in crate::execution::compact_decoder::cached_step) const PAGE: usize = 2048;

pub(in crate::execution::compact_decoder::cached_step) enum Input {
    Shared(String),
    Token(usize),
    Position(usize),
    Mask(usize),
}

pub(in crate::execution::compact_decoder::cached_step) enum Scoring<'a> {
    #[cfg(test)]
    ExplicitTokens,
    Verify {
        allowed: &'a [usize],
        eos: usize,
        score_branch: bool,
    },
}

pub(in crate::execution::compact_decoder::cached_step) struct Config<'a> {
    pub steps: NonZeroUsize,
    pub scoring: Scoring<'a>,
    pub compress_body: bool,
}

struct Port<T> {
    role: T,
    name: String,
    shape: Vec<usize>,
}

impl<T> Port<T> {
    fn native(&self) -> Result<direct_ane::Port> {
        direct_ane::Port::new(&self.name, count(&self.shape)?)
    }
}

pub(in crate::execution::compact_decoder::cached_step) struct Artifact {
    directory: tempfile::TempDir,
    inputs: Vec<Port<Input>>,
    outputs: Vec<Port<()>>,
}

pub(in crate::execution::compact_decoder::cached_step) struct Program {
    native: direct_ane::Program,
    artifact: Artifact,
}

impl Program {
    #[cfg(test)]
    pub fn inputs(&self) -> impl Iterator<Item = (&Input, &[usize])> {
        self.artifact
            .inputs
            .iter()
            .map(|port| (&port.role, port.shape.as_slice()))
    }

    #[cfg(all(test, target_arch = "aarch64"))]
    pub fn run(&mut self, values: &[&[u16]]) -> Result<&[Vec<u16>]> {
        ensure!(
            values.len() == self.artifact.inputs.len(),
            "missing device inputs"
        );
        for (index, source) in values.iter().enumerate() {
            let target = self.native.input_mut(index)?;
            ensure!(
                target.len() == source.len(),
                "wrong device fixture input size"
            );
            target.copy_from_slice(source);
        }
        self.native.execute_bound()
    }
    #[cfg(all(test, not(target_arch = "aarch64")))]
    pub fn run(&mut self, values: &[&[u16]]) -> Result<&[Vec<u16>]> {
        self.native.run(values)
    }
}

impl Artifact {
    pub fn compile(self, backend: &direct_ane::Backend, cache: &Path) -> Result<Program> {
        let mil = self.directory.path().join("model.mil");
        let inputs = self
            .inputs
            .iter()
            .map(Port::native)
            .collect::<Result<_>>()?;
        let outputs = self
            .outputs
            .iter()
            .map(Port::native)
            .collect::<Result<_>>()?;
        // SAFETY: The guarded provider export and generated operations define
        // these exact FP16 ports. The copied provider blob remains in scope.
        let native = unsafe { backend.compile(&mil, cache, inputs, outputs) }?;
        Ok(Program {
            native,
            artifact: self,
        })
    }
}

struct Bank<'a> {
    input: &'a str,
    output: &'a str,
    prefix: String,
    rows: Vec<String>,
}

/// Assemble a fixed block from guarded decoder operations and original weights.
pub(in crate::execution::compact_decoder::cached_step) fn assemble(
    body: &body::Body,
    export: &body::Export,
    manifest: &Manifest,
    logits: &str,
    config: Config<'_>,
    scratch: &Path,
) -> Result<Artifact> {
    let steps = config.steps.get();
    let source = fs::read_to_string(&export.mil).context("read append-only decoder MIL")?;
    let flat = mil::flat(&source)?;
    ensure!(
        flat.inputs.keys().copied().collect::<BTreeSet<_>>()
            == body.input_names.values().map(String::as_str).collect()
            && flat.outputs.iter().copied().collect::<BTreeSet<_>>()
                == body.output_names.values().map(String::as_str).collect(),
        "device decoder does not match the guarded body boundary"
    );
    let alias = |semantic: &str| -> Result<(&str, &[usize])> {
        let name = body
            .input_names
            .get(semantic)
            .context("missing device decoder input")?;
        let (&name, shape) = flat
            .inputs
            .get_key_value(name.as_str())
            .context("missing exported body input")?;
        Ok((name, shape))
    };
    let output = |semantic: &str, shape: &[usize]| -> Result<&str> {
        let name = body
            .output_names
            .get(semantic)
            .context("missing device decoder output")?;
        let op = flat
            .ops
            .iter()
            .find(|op| op.name == name)
            .context("undefined exported body output")?;
        ensure!(
            half_shape(op.ty)? == shape,
            "unexpected exported decoder output shape"
        );
        Ok(op.name)
    };
    let [batch, heads, capacity, depth] = manifest.cache_shape;
    let tail = capacity
        .checked_add(steps - 1)
        .context("decoder block cache extent overflows")?;
    let width = tail
        .checked_add(1)
        .context("decoder block bias extent overflows")?;
    let columns = body.token_table.columns;
    let (token_alias, token_shape) = alias(body::TOKEN_ROW)?;
    let (position_alias, position_shape) = alias(body::POSITION_ROW)?;
    let (mask_alias, mask_shape) = alias(CAUSAL_BIAS)?;
    ensure!(
        batch == 1
            && steps <= capacity
            && token_shape == [1, 1, columns]
            && position_shape == [1, columns]
            && mask_shape == [1, 1, width],
        "unsupported append-only decoder controller shape"
    );
    let mut inputs = Vec::new();
    let mut shared = BTreeMap::new();
    let mut banks = Vec::new();
    for semantic in body.input_names.keys().map(String::as_str) {
        let (name, shape) = alias(semantic)?;
        if [token_alias, position_alias, mask_alias].contains(&name) {
            continue;
        }
        if let Some(bank) = manifest.banks.get(semantic) {
            ensure!(
                shape == [1, heads, tail, depth],
                "wrong append-only cache shape"
            );
            banks.push(Bank {
                input: name,
                output: output(bank, &[1, heads, 1, depth])?,
                prefix: port(
                    &mut inputs,
                    Input::Shared(semantic.into()),
                    &[1, heads, capacity, depth],
                ),
                rows: Vec::with_capacity(steps),
            });
        } else {
            shared.insert(
                name,
                port(&mut inputs, Input::Shared(semantic.into()), shape),
            );
        }
    }
    ensure!(
        !banks.is_empty() && banks.len() == manifest.banks.len(),
        "missing growing cache banks"
    );
    let directory = tempfile::Builder::new()
        .prefix("device-decoder-")
        .tempdir_in(scratch)?;
    let weights = directory.path().join("weights");
    fs::create_dir(&weights)?;
    let mut writer = Writer::default();
    let original = export
        .mil
        .parent()
        .context("missing exported body directory")?
        .join("weights/weight.bin");
    if config.compress_body {
        let count = weights::pack_expanded(
            &flat,
            columns,
            &original,
            &weights.join("decoder-packed.bin"),
            &mut writer,
            &mut shared,
        )?;
        ensure!(
            count > 0,
            "decoder has no eligible expanded projection matrices"
        );
        tracing::debug!(target: "mesh_onnx::device_block", count, "packed expanded decoder matrices");
    }
    let full_scores = output(logits, &[1, 1, body.vocabulary])?;
    let (scores_output, verifier, score_branch) = match config.scoring {
        #[cfg(test)]
        Scoring::ExplicitTokens => (full_scores, None, false),
        Scoring::Verify {
            allowed,
            eos,
            score_branch,
        } => {
            let hidden = rescore::tied_projection(body, &flat.ops, full_scores)?;
            let verifier = head::Head::new(
                &mut writer,
                &weights.join("verifier.bin"),
                &body.token_table,
                allowed,
                eos,
            )?;
            (hidden, Some(verifier), score_branch)
        }
    };
    let fixed = |inputs: &mut Vec<_>, index| {
        let mut ports = BTreeMap::from([
            (
                position_alias,
                port(inputs, Input::Position(index), position_shape),
            ),
            (mask_alias, port(inputs, Input::Mask(index), mask_shape)),
        ]);
        if index == 0 || verifier.is_none() {
            ports.insert(token_alias, port(inputs, Input::Token(index), token_shape));
        }
        ports
    };
    let controls = (0..steps)
        .map(|index| fixed(&mut inputs, index))
        .collect::<Vec<_>>();
    let targets = std::iter::once(scores_output)
        .chain(banks.iter().map(|bank| bank.output))
        .collect();
    let fragment = flat.fragment(targets)?;
    let mut scores = Vec::with_capacity(steps);
    let mut proposed = Vec::with_capacity(steps);
    let mut next_token = None;
    let column = i32::try_from(columns)?;
    for (index, mut local) in controls.into_iter().enumerate() {
        let remaining = steps - index - 1;
        if let Some(token) = next_token.take() {
            local.insert(token_alias, token);
        }
        let pad = (remaining > 0)
            .then(|| zeros(&mut writer, &[1, heads, remaining, depth]))
            .transpose()?;
        for bank in &banks {
            let pieces = std::iter::once(bank.prefix.as_str())
                .chain(bank.rows.iter().map(String::as_str))
                .chain(pad.as_deref());
            let value = concat(&mut writer, pieces, &[1, heads, tail, depth], 2);
            local.insert(bank.input, value);
        }
        let mut result = fragment.emit(&mut writer, &mut shared, local)?.into_iter();
        let state = result.next().context("missing block scores")?;
        for (bank, row) in banks.iter_mut().zip(result) {
            bank.rows.push(row);
        }
        if let Some(verifier) = &verifier {
            let dims = writer.vector(&[1, column]);
            let state = writer.reshape(&state, "fp16", &[1, columns], &dims);
            if remaining > 0 {
                let (choice, token) = verifier.draft(&mut writer, &state);
                proposed.push(pair(&mut writer, &choice, 1));
                let dims = writer.vector(&[1, 1, column]);
                next_token = Some(writer.reshape(&token, "fp16", token_shape, &dims));
            }
            scores.push(state);
        } else {
            scores.push(state);
        }
    }
    let score_names = scores.iter().map(String::as_str);
    let mut outputs = if let Some(verifier) = &verifier {
        let states = concat(&mut writer, score_names, &[steps, columns], 0);
        let verification = verifier.verify(&mut writer, &states, steps, false)?;
        let exact = pair(&mut writer, &verification.choice, steps);
        let draft = if steps == 1 {
            // Use a distinct output binding for the identical serial choice.
            writer.emit(&tensor("fp16", &[1, 2]), "identity", &[("x", &exact)])
        } else {
            let begin = writer.vector(&[i32::try_from(steps - 1)?, 0]);
            let size = writer.vector(&[1, 2]);
            let last = writer.emit(
                &tensor("fp16", &[1, 2]),
                "slice_by_size",
                &[("x", &exact), ("begin", &begin), ("size", &size)],
            );
            proposed.push(last);
            concat(
                &mut writer,
                proposed.iter().map(String::as_str),
                &[steps, 2],
                0,
            )
        };
        let mut output = vec![
            result_port(exact, [steps, 2]),
            result_port(draft, [steps, 2]),
            result_port(verification.gap, [steps, 1]),
        ];
        if score_branch {
            output.push(result_port(states, [steps, columns]));
        }
        output
    } else {
        let shape = [1, steps, body.vocabulary];
        vec![result_port(
            concat(&mut writer, score_names, &shape, 1),
            shape,
        )]
    };
    for bank in banks {
        let shape = vec![1, heads, steps, depth];
        let name = concat(&mut writer, bank.rows.iter().map(String::as_str), &shape, 2);
        outputs.push(result_port(name, shape));
    }

    fs::copy(original, weights.join("weight.bin"))?;
    let mut file = BufWriter::new(fs::File::create(directory.path().join("model.mil"))?);
    for line in &flat.header {
        writeln!(file, "{line}")?;
    }
    let signature = inputs
        .iter()
        .map(|port| format!("{} {}", tensor("fp16", &port.shape), port.name))
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(file, "func main<ios18>({signature}) {{")?;
    writer.finish(&mut file)?;
    let results = outputs
        .iter()
        .map(|port| port.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(file, "}} -> ({results});\n}}")?;
    file.flush()?;
    Ok(Artifact {
        directory,
        inputs,
        outputs,
    })
}

fn result_port(name: String, shape: impl Into<Vec<usize>>) -> Port<()> {
    Port {
        role: (),
        name,
        shape: shape.into(),
    }
}

fn pair(writer: &mut Writer, choice: &head::Coordinates, batch: usize) -> String {
    concat(
        writer,
        [choice.page.as_str(), choice.slot.as_str()].into_iter(),
        &[batch, 2],
        1,
    )
}

fn port(inputs: &mut Vec<Port<Input>>, role: Input, shape: &[usize]) -> String {
    let name = format!("__pack_input_{}", inputs.len());
    inputs.push(Port {
        role,
        name: name.clone(),
        shape: shape.to_vec(),
    });
    name
}

fn concat<'a>(
    writer: &mut Writer,
    values: impl Iterator<Item = &'a str>,
    shape: &[usize],
    axis: i32,
) -> String {
    let values = values.collect::<Vec<_>>();
    if let [value] = values.as_slice() {
        return (*value).into();
    }
    let values = format!("({})", values.join(", "));
    let axis = writer.integer(axis);
    let interleave = writer.bool(false);
    writer.emit(
        &tensor("fp16", shape),
        "concat",
        &[
            ("values", &values),
            ("axis", &axis),
            ("interleave", &interleave),
        ],
    )
}

fn zeros(writer: &mut Writer, shape: &[usize]) -> Result<String> {
    let dims = shape
        .iter()
        .copied()
        .map(i32::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let dims = writer.vector(&dims);
    let zero = writer.literal("fp16", "fp16(0)");
    Ok(writer.emit(
        &tensor("fp16", shape),
        "fill",
        &[("shape", &dims), ("value", &zero)],
    ))
}
