use std::path::Path;

use anyhow::{Context, Result, ensure};
use half::f16;

use super::{PromptInput, compile::Spec, finite};
use crate::execution::{
    compact_decoder::{LOG_MULTIPLICITY, prompt},
    direct_ane,
};

/// A runtime-selected prefix token and the scorer's fixed query prefix.
#[derive(Clone)]
pub(crate) struct Selection {
    pub query: Vec<i64>,
    pub position: usize,
    pub candidates: Vec<i64>,
}

pub(super) struct ControlToken {
    program: direct_ane::Program,
    inputs: Vec<PromptInput>,
    output: usize,
    pub position: usize,
    candidates: Vec<usize>,
}

impl ControlToken {
    pub(super) fn compile(
        backend: &direct_ane::Backend,
        spec: &Spec<'_>,
        choice: &Selection,
        encoder_output: usize,
        vocabulary: usize,
        scratch: &Path,
        cache: &Path,
    ) -> Result<Self> {
        ensure!(
            choice.position < spec.prefix.tokens.len(),
            "invalid selected token position"
        );
        let mut candidates = choice
            .candidates
            .iter()
            .copied()
            .map(usize::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        candidates.sort_unstable();
        candidates.dedup();
        ensure!(
            candidates.len() > 1 && candidates.iter().all(|&id| id < vocabulary),
            "invalid selectable tokens"
        );
        let prefix = prompt::Prefix {
            tokens: &choice.query,
            ..spec.prefix
        };
        let compiled = prompt::compile_scores_only(
            backend,
            spec.weighted_decoder,
            &prefix,
            Some(&candidates),
            scratch,
            cache,
        )?;
        let Some(prompt::Output::Dynamic(output)) = compiled.outputs.get(prefix.logits) else {
            anyhow::bail!("control-token scores are unavailable");
        };
        let inputs = prompt_inputs(&compiled.program, prefix.hidden, encoder_output, false)?;
        Ok(Self {
            program: compiled.program,
            inputs,
            output: *output,
            position: choice.position,
            candidates,
        })
    }

    pub(super) fn choose(
        &mut self,
        encoded: &direct_ane::Outputs<'_>,
        bias: &[u16],
    ) -> Result<i64> {
        let inputs = self
            .inputs
            .iter()
            .map(|port| match *port {
                PromptInput::EncoderOutput(slot) => {
                    let hidden = encoded
                        .get(slot)
                        .context("missing control-token hidden state")?;
                    ensure!(finite(hidden), "nonfinite control-token hidden state");
                    Ok(hidden)
                }
                PromptInput::AttentionBias => Ok(bias),
                PromptInput::TokenEmbeddings => {
                    anyhow::bail!("control-token scorer requires a fixed query")
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let output = self.program.run(&inputs)?;
        let scores = output
            .get(self.output)
            .context("missing control-token scores")?;
        ensure!(
            scores.len() == self.candidates.len(),
            "incorrect control-token score width"
        );
        let mut selected = None;
        let mut best = f32::NEG_INFINITY;
        let mut runner_up = f32::NEG_INFINITY;
        for (&id, &bits) in self.candidates.iter().zip(scores) {
            let score = f16::from_bits(bits).to_f32();
            ensure!(score.is_finite(), "nonfinite control-token score");
            if score > best {
                selected = Some(id);
                runner_up = best;
                best = score;
            } else if score > runner_up {
                runner_up = score;
            }
        }
        let gap = best - runner_up;
        tracing::trace!(gap, "native control-token choice");
        // An automatic choice controls the entire continuation. Ask the source
        // graph when the leading token has less than four times the score mass
        // of its strongest alternative.
        ensure!(gap >= 4.0f32.ln(), "control-token choice is uncertain");
        Ok(i64::try_from(
            selected.context("no selected control token")?,
        )?)
    }
}

pub(super) fn prompt_inputs(
    program: &direct_ane::Program,
    hidden: &str,
    encoder_output: usize,
    runtime_prefix: bool,
) -> Result<Vec<PromptInput>> {
    program
        .input_names()
        .map(|name| {
            let name = name.to_str()?;
            if name == hidden {
                Ok(PromptInput::EncoderOutput(encoder_output))
            } else if name == LOG_MULTIPLICITY {
                Ok(PromptInput::AttentionBias)
            } else if name == prompt::TOKEN_EMBEDDINGS && runtime_prefix {
                Ok(PromptInput::TokenEmbeddings)
            } else {
                anyhow::bail!("unexpected packed prompt port {name}");
            }
        })
        .collect()
}
