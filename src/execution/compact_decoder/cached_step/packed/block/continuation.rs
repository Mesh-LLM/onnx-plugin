//! Execute a verified block and retain only cache rows on the accepted path.

use std::{
    num::NonZeroUsize,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

use anyhow::{Context, Result, ensure};
use half::f16;

use super::super::{CachePort, LOG_MULTIPLICITY, Output, Request, direct_ane};
use super::{Config, Input, PAGE, Program, Scoring, assemble, body, branch_projection::Projection};
use crate::execution::{compact_decoder::cached_step::Candidate, packed_sequence::finite};

struct Bank {
    port: usize,
    cache: usize,
    geometry: Option<[usize; 4]>,
    rows: Vec<u16>,
}

const BRANCH_DEPTH: usize = 3;

pub(crate) struct BranchPolicy<'a> {
    pub lexical: &'a [bool],
    pub classes: &'a [u32],
}

#[derive(Clone, Copy)]
struct Choice {
    token: usize,
    gap: f32,
}

#[derive(Clone, Copy)]
struct ChoiceScore {
    runner_up: usize,
    log_probability: f32,
}

#[derive(Clone, Copy)]
enum CaptureActivations<'a> {
    None,
    Candidate(&'a BranchPolicy<'a>),
    ScoreBranch,
}

impl BranchPolicy<'_> {
    fn allows(&self, choice: Choice, eos: usize) -> bool {
        choice.gap <= 1.5_f32.ln()
            && choice.token != eos
            && self.lexical.get(choice.token) == Some(&true)
    }

    fn allows_alternate(&self, winner: usize, runner_up: usize, eos: usize) -> bool {
        runner_up != eos
            && self.lexical.get(runner_up) == Some(&true)
            && self
                .classes
                .get(winner)
                .zip(self.classes.get(runner_up))
                .is_some_and(|(winner, alternate)| winner != alternate)
    }
}

pub(crate) struct ContinuationContract<'a> {
    pub decoder: &'a Candidate,
    pub token_input: &'a str,
    pub logits: &'a str,
    pub cache_ports: &'a [CachePort],
    pub allowed_mask: &'a [i32],
    pub eos: i32,
}

pub(crate) struct Continuation {
    program: Program,
    banks: Vec<Bank>,
    positions: Vec<usize>,
    masks: Vec<usize>,
    token: usize,
    bias: usize,
    embeddings: Vec<u16>,
    position_rows: Vec<u16>,
    allowed: Vec<usize>,
    allowed_mask: Box<[i32]>,
    eos: i32,
    capacity: usize,
    vocabulary: usize,
    columns: usize,
    score_branch: bool,
    projection: Option<Projection>,
    branch_hidden: Vec<u16>,
}

impl Continuation {
    pub(crate) fn compile(
        backend: &direct_ane::Backend,
        contract: ContinuationContract<'_>,
        steps: NonZeroUsize,
        score_branch: bool,
        scratch: &Path,
    ) -> Result<Self> {
        let ContinuationContract {
            decoder,
            token_input,
            logits,
            cache_ports,
            allowed_mask,
            eos,
        } = contract;
        let allowed = allowed_mask
            .iter()
            .enumerate()
            .filter_map(|(id, &mask)| (mask != 0).then_some(id))
            .collect::<Vec<_>>();
        let body = body::prepare_append(decoder, token_input, logits, steps)?;
        let export = body::export_cpu(&body, scratch, body::Precision::Fp16)?;
        let artifact = assemble(
            &body,
            &export,
            &decoder.manifest,
            logits,
            Config {
                steps,
                scoring: Scoring::Verify {
                    allowed: &allowed,
                    eos: usize::try_from(eos)?,
                    score_branch,
                },
                compress_body: !cfg!(feature = "coreml-cpu-control")
                    || std::env::var_os("ONNX_PACKED_COMPILED_BODY_INT8")
                        .is_none_or(|value| value != "0"),
            },
            scratch,
        )?;
        let program = artifact.compile(backend, &scratch.join("verified-device-cache"))?;
        let projection = score_branch.then(|| {
            Projection::compile(backend, &body.token_table, &allowed, eos as usize, scratch)
        }).and_then(|result| match result {
            Ok(projection) => Some(projection),
            Err(error) => {
                tracing::debug!(target: "mesh_onnx::branch_trace", %error, "on-demand branch projection unavailable");
                None
            }
        });
        let channels = body.token_table.columns;
        let capacity = decoder.manifest.cache_shape[2];
        let mut token = None;
        let mut bias = None;
        let mut positions = Vec::with_capacity(steps.get());
        let mut masks = Vec::with_capacity(steps.get());
        let mut banks = Vec::with_capacity(cache_ports.len());
        for (index, port) in program.artifact.inputs.iter().enumerate() {
            match &port.role {
                Input::Token(0) => token = Some(index),
                Input::Token(_) => anyhow::bail!("verified block requires another initial token"),
                Input::Position(step) => {
                    ensure!(*step == positions.len(), "unordered decoder positions");
                    positions.push(index);
                }
                Input::Mask(step) => {
                    ensure!(*step == masks.len(), "unordered decoder masks");
                    masks.push(index);
                }
                Input::Shared(name) if name == LOG_MULTIPLICITY => bias = Some(index),
                Input::Shared(name) => {
                    let (cache, contract) = cache_ports
                        .iter()
                        .enumerate()
                        .find(|(_, cache)| &cache.name == name)
                        .context("unexpected decoder cache")?;
                    ensure!(
                        port.shape == contract.shape,
                        "incompatible verified cache layout"
                    );
                    banks.push(Bank {
                        port: index,
                        cache,
                        geometry: contract.grows.then_some(contract.shape),
                        rows: Vec::new(),
                    });
                }
            }
        }
        ensure!(
            positions.len() == steps.get()
                && masks.len() == steps.get()
                && banks.len() == cache_ports.len()
                && body.vocabulary > 0,
            "incomplete verified decoder controls"
        );
        let table = |values: &[f32]| -> Result<Vec<u16>> {
            values
                .iter()
                .map(|&value| {
                    let value = f16::from_f32(value);
                    ensure!(value.is_finite(), "nonfinite verified embedding");
                    Ok(value.to_bits())
                })
                .collect()
        };
        Ok(Self {
            program,
            banks,
            positions,
            masks,
            token: token.context("missing initial decoder token")?,
            bias: bias.context("missing decoder cross-attention bias")?,
            embeddings: table(&body.token_table.values)?,
            position_rows: table(&body.position_table.values)?,
            allowed,
            allowed_mask: allowed_mask.into(),
            eos,
            capacity,
            vocabulary: body.vocabulary,
            columns: channels,
            score_branch,
            projection,
            branch_hidden: Vec::new(),
        })
    }

    pub(crate) fn run(
        &mut self,
        request: &Request<'_>,
        limit: usize,
        cancel: &AtomicBool,
        branch: Option<BranchPolicy<'_>>,
    ) -> Result<Output> {
        let mut cursor = usize::try_from(request.past_length)?;
        let mut token = usize::try_from(request.first)?;
        let eos = usize::try_from(request.eos)?;
        ensure!(
            limit > 1
                && cursor < self.capacity
                && token < self.vocabulary
                && request.allowed.len() == self.vocabulary
                && request.eos == self.eos
                && request.cache.len() == self.banks.len()
                && (request.allowed == &*self.allowed_mask
                    || request
                        .allowed
                        .iter()
                        .enumerate()
                        .filter_map(|(id, &mask)| (mask != 0).then_some(id))
                        .eq(self.allowed.iter().copied())),
            "unsupported verified decoder request"
        );
        let native = &mut self.program.native;
        let bias = native.input_mut(self.bias)?;
        ensure!(
            bias.len() == request.attention_bias.len(),
            "invalid verified attention bias size"
        );
        for (word, &value) in bias.iter_mut().zip(request.attention_bias) {
            let value = f16::from_f32(value);
            ensure!(value.is_finite(), "nonfinite verified attention bias");
            *word = value.to_bits();
        }
        for bank in &self.banks {
            let target = native.input_mut(bank.port)?;
            let source = request.cache[bank.cache];
            ensure!(source.len() == target.len(), "invalid verified cache size");
            target.copy_from_slice(source);
        }
        let mut tokens = vec![-1; self.capacity];
        let mut margins = vec![f32::NAN; self.capacity];
        let mut produced = 0;
        let mut branch_window = None;
        let mut branch_attempted = false;
        let mut block = Vec::with_capacity(self.positions.len());
        let mut trial = Vec::new();
        while cursor < self.capacity && produced < limit - 1 && token != eos {
            let remaining = (limit - 1 - produced).min(self.capacity - cursor);
            let branch_policy = branch
                .as_ref()
                .filter(|_| !branch_attempted && self.projection.is_some());
            let capture =
                branch_policy.map_or(CaptureActivations::None, CaptureActivations::Candidate);
            self.decode_block(cursor, token, remaining, cancel, capture, &mut block)?;
            let cached = block.len();
            let pivot =
                if let Some(policy) = branch_policy.filter(|_| !self.branch_hidden.is_empty()) {
                    self.select_pivot(&block, policy, remaining, eos)?
                } else {
                    None
                };
            if let Some((pivot, score)) = pivot {
                branch_attempted = true;
                let choice = block[pivot];
                block.truncate(pivot + 1);
                self.commit(cursor, cached, block.len())?;
                let shared = cursor + block.len();
                let greedy = self.branch_score(shared, choice.token, eos, cancel, &mut trial)?;
                let alternate =
                    self.branch_score(shared, score.runner_up, eos, cancel, &mut trial)?;
                if let (Some(greedy), Some(alternate)) = (greedy, alternate) {
                    let difference = (alternate - greedy - choice.gap) / BRANCH_DEPTH as f32;
                    if difference.abs() > 1.25_f32.ln() {
                        if difference > 0.0 {
                            block[pivot].token = score.runner_up;
                        }
                        let position = produced + pivot;
                        branch_window = Some(position..position + BRANCH_DEPTH);
                        tracing::trace!(target: "mesh_onnx::branch_trace", position, difference,
                            chose_runner_up = difference > 0.0, "verified native branch resolved");
                    }
                }
            }
            for choice in &block {
                token = choice.token;
                margins[produced] = choice.gap;
                tokens[produced] = i32::try_from(token)?;
                produced += 1;
            }
            if token == eos || produced == limit - 1 || cursor + block.len() == self.capacity {
                break;
            }
            if pivot.is_none() {
                self.commit(cursor, cached, block.len())?;
            }
            cursor += block.len();
        }
        Ok(Output {
            tokens,
            final_length: request.past_length + i32::try_from(produced)?,
            cache_health: 1,
            score_margins: Some(margins),
            branch_window,
        })
    }

    fn select_pivot(
        &mut self,
        block: &[Choice],
        policy: &BranchPolicy<'_>,
        remaining: usize,
        eos: usize,
    ) -> Result<Option<(usize, ChoiceScore)>> {
        for (position, &choice) in block.iter().enumerate() {
            if remaining - position < BRANCH_DEPTH {
                break;
            }
            if policy.allows(choice, eos)
                && let Some(score) = self.score_choice(position, choice.token)?
                && policy.allows_alternate(choice.token, score.runner_up, eos)
            {
                return Ok(Some((position, score)));
            }
        }
        Ok(None)
    }

    fn score_choice(&mut self, position: usize, token: usize) -> Result<Option<ChoiceScore>> {
        let hidden = row(&self.branch_hidden, position, self.columns)?;
        let projection = self
            .projection
            .as_mut()
            .context("missing native probability projection")?;
        let scores = projection.score(hidden)?;
        let lookup = |[page, slot]: [u16; 2]| {
            self.allowed
                .get(ordinal(page)? * PAGE + ordinal(slot)?)
                .copied()
                .context("invalid projected vocabulary coordinate")
        };
        let winner = lookup(scores.winner)?;
        let runner_up = lookup(scores.runner_up)?;
        let normalizer = f16::from_bits(scores.log_normalizer).to_f32();
        Ok(
            (winner == token && runner_up != winner && normalizer.is_finite() && normalizer >= 0.0)
                .then_some(ChoiceScore {
                    runner_up,
                    log_probability: -normalizer,
                }),
        )
    }

    fn decode_block(
        &mut self,
        cursor: usize,
        token: usize,
        remaining: usize,
        cancel: &AtomicBool,
        capture: CaptureActivations<'_>,
        block: &mut Vec<Choice>,
    ) -> Result<()> {
        let eos = usize::try_from(self.eos)?;
        ensure!(!cancel.load(Ordering::Relaxed), "inference cancelled");
        block.clear();
        let steps = self.positions.len();
        let native = &mut self.program.native;
        let masked = f16::from_f32(-10000.0).to_bits();
        native
            .input_mut(self.token)?
            .copy_from_slice(row(&self.embeddings, token, self.columns)?);
        for (step, (&position, &mask)) in self.positions.iter().zip(&self.masks).enumerate() {
            // Positions beyond the remaining capacity are never accepted.
            let index = (cursor + step).min(self.capacity - 1);
            native.input_mut(position)?.copy_from_slice(row(
                &self.position_rows,
                index,
                self.columns,
            )?);
            let mask = native.input_mut(mask)?;
            mask.fill(masked);
            mask[..cursor].fill(0);
            mask[self.capacity..self.capacity + step].fill(0);
            mask[self.capacity + steps - 1] = 0;
        }
        let outputs = native.execute_with_outputs(true)?;
        let exact = outputs.get(0)?;
        let draft = outputs.get(1)?;
        let scores = outputs.get(2)?;
        let accepted = accept_block(
            (exact, draft, scores),
            &self.allowed,
            eos,
            remaining.min(steps),
            |token, gap| {
                block.push(Choice { token, gap });
                Ok(())
            },
        )?;
        let eligible_pivot = match capture {
            CaptureActivations::Candidate(policy) => block
                .iter()
                .take(remaining.saturating_sub(BRANCH_DEPTH - 1))
                .any(|&choice| policy.allows(choice, eos)),
            _ => false,
        };
        let mut next_output = 3;
        self.branch_hidden.clear();
        if self.score_branch {
            let hidden = outputs.get(next_output)?;
            next_output += 1;
            ensure!(
                hidden.len() == steps * self.columns,
                "invalid verified activation layout"
            );
            if eligible_pivot || matches!(capture, CaptureActivations::ScoreBranch) {
                self.branch_hidden.extend_from_slice(hidden);
            }
        }
        let retain_cache = eligible_pivot
            || (accepted < remaining && block.last().is_some_and(|choice| choice.token != eos));
        for bank in self.banks.iter_mut().filter(|bank| bank.geometry.is_some()) {
            let [_, heads, _, channels] =
                bank.geometry.context("missing verified cache geometry")?;
            let source = outputs
                .get(next_output)
                .context("missing verified cache output")?;
            next_output += 1;
            ensure!(
                source.len() == heads * steps * channels,
                "invalid verified cache output size"
            );
            bank.rows.clear();
            for values in source.chunks_exact(steps * channels) {
                let prefix = &values[..accepted * channels];
                ensure!(finite(prefix), "nonfinite verified cache row");
                if retain_cache {
                    bank.rows.extend_from_slice(prefix);
                }
            }
        }
        ensure!(
            next_output == outputs.len(),
            "unexpected verified cache output"
        );
        Ok(())
    }

    fn commit(&mut self, cursor: usize, cached: usize, accepted: usize) -> Result<()> {
        for bank in &self.banks {
            if let Some(geometry) = bank.geometry {
                let target = self.program.native.input_mut(bank.port)?;
                commit_prefix(
                    target,
                    &bank.rows,
                    geometry,
                    cursor..cursor + accepted,
                    cached,
                );
            }
        }
        Ok(())
    }

    fn branch_score(
        &mut self,
        mut cursor: usize,
        mut token: usize,
        eos: usize,
        cancel: &AtomicBool,
        choices: &mut Vec<Choice>,
    ) -> Result<Option<f32>> {
        // Scores use fresh branch-local rows. The shared prefix is never overwritten.
        // A subsequent branch starts with the same prefix mask and ignores these rows.
        let mut remaining = BRANCH_DEPTH - 1;
        let mut sum = 0.0;
        while remaining > 0 {
            if token == eos {
                return Ok(None);
            }
            self.decode_block(
                cursor,
                token,
                remaining,
                cancel,
                CaptureActivations::ScoreBranch,
                choices,
            )?;
            for (position, choice) in choices.iter().enumerate() {
                let Some(score) = self.score_choice(position, choice.token)? else {
                    return Ok(None);
                };
                sum += score.log_probability;
                token = choice.token;
            }
            remaining -= choices.len();
            if remaining > 0 {
                if token == eos {
                    return Ok(None);
                }
                self.commit(cursor, choices.len(), choices.len())?;
                cursor += choices.len();
            }
        }
        Ok(Some(sum))
    }
}

fn commit_prefix(
    target: &mut [u16],
    rows: &[u16],
    [_, _, capacity, channels]: [usize; 4],
    destination: std::ops::Range<usize>,
    captured: usize,
) {
    let elements = destination.len() * channels;
    for (head, values) in target
        .chunks_exact_mut(capacity * channels)
        .zip(rows.chunks_exact(captured * channels))
    {
        head[destination.start * channels..destination.end * channels]
            .copy_from_slice(&values[..elements]);
    }
}

fn accept_block(
    (exact, draft, scores): (&[u16], &[u16], &[u16]),
    allowed: &[usize],
    eos: usize,
    available: usize,
    mut accept: impl FnMut(usize, f32) -> Result<()>,
) -> Result<usize> {
    let exact = exact.as_chunks::<2>().0;
    let draft = draft.as_chunks::<2>().0;
    ensure!(
        available > 0
            && exact.len() >= available
            && draft.len() >= available
            && scores.len() >= available,
        "missing verified decoder choices"
    );
    for step in 0..available {
        let [page, slot] = exact[step];
        let index = ordinal(page)? * PAGE + ordinal(slot)?;
        let token = *allowed.get(index).context("invalid verified token")?;
        let margin = f16::from_bits(scores[step]).to_f32();
        ensure!(
            margin.is_finite() && margin >= 0.0,
            "invalid verified score margin"
        );
        accept(token, margin)?;
        if token == eos || exact[step] != draft[step] {
            return Ok(step + 1);
        }
    }
    Ok(available)
}

fn row(values: &[u16], index: usize, columns: usize) -> Result<&[u16]> {
    values
        .chunks_exact(columns)
        .nth(index)
        .context("missing verified embedding row")
}

fn ordinal(word: u16) -> Result<usize> {
    let value = f16::from_bits(word).to_f32();
    ensure!(
        value.is_finite() && value >= 0.0 && value < PAGE as f32 && value.fract() == 0.0,
        "invalid verified token coordinate"
    );
    Ok(value as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn committing_a_branch_prefix_preserves_each_heads_captured_stride() {
        let mut cache = [1, 2, 3, 4, 5, 6, 7, 8];
        let captured = [10, 11, 12, 20, 21, 22];
        commit_prefix(&mut cache, &captured, [1, 2, 4, 1], 1..3, 3);
        assert_eq!(cache, [1, 10, 11, 4, 5, 20, 21, 8]);
    }

    #[test]
    fn verified_prefix_stops_after_the_first_replaced_draft() -> Result<()> {
        let zero = f16::ZERO.to_bits();
        let one = f16::ONE.to_bits();
        let two = f16::from_f32(2.0).to_bits();
        let bad = f16::NAN.to_bits();
        let exact = [zero, one, zero, two, bad, bad];
        let draft = [zero, one, zero, one, bad, bad];
        let margins = [one, two, bad];
        let allowed = [2, 5, 7, 9];
        let mut accepted = Vec::new();
        let mut accept = |token, margin| {
            accepted.push((token, margin));
            Ok(())
        };
        assert_eq!(
            accept_block((&exact, &draft, &margins), &allowed, 9, 3, &mut accept)?,
            2
        );
        assert_eq!(
            accept_block((&exact, &draft, &margins), &allowed, 9, 1, &mut accept)?,
            1
        );
        assert_eq!(
            accept_block((&exact, &draft, &margins), &allowed, 5, 3, &mut accept)?,
            1
        );
        assert_eq!(accepted, [(5, 1.0), (7, 2.0), (5, 1.0), (5, 1.0)]);
        Ok(())
    }
}
