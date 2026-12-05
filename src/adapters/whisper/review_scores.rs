//! Compare the ANE and CPU hypotheses using the original decoder after a review.

use super::{DecodeState, Generation, Session, TokenRanges, check_cancel};
use crate::execution::packed_sequence::Review;
use anyhow::{Context, Result};
use ort::value::{DynValue, Tensor};
use std::{ops::Range, sync::atomic::AtomicBool};

const COMPARISON_TOKENS: usize = 3;

type VerifiedPrefix = (DecodeState, i64, String, Vec<u32>);

pub(super) fn resume_greedy(
    decoder: &mut Session,
    generation: &Generation,
    hidden: &DynValue,
    requested_language: &str,
    candidate: &[u32],
    candidate_language: &str,
    cancel: &AtomicBool,
) -> Result<Option<VerifiedPrefix>> {
    let prompt = generation.prefix(candidate_language)?;
    if candidate.is_empty() || candidate.len() + prompt.len() > generation.max_positions {
        return Ok(None);
    }
    check_cancel(cancel)?;
    let mut inputs = prompt.to_vec();
    inputs.extend(candidate.iter().copied().map(i64::from));
    let mut state = DecodeState::new(generation)?;
    let mut detected = requested_language.to_owned();
    let validated = state.prefill_scores(decoder, &inputs, hidden, |logits, vocabulary| {
        generation.language_token(requested_language, &logits[..vocabulary], &mut detected)?;
        if detected != candidate_language {
            return Ok(None);
        }
        let rows = logits.chunks_exact(vocabulary).skip(prompt.len() - 1);
        for (index, row) in rows.enumerate() {
            check_cancel(cancel)?;
            let tokens = if index == 0 {
                &generation.first_text_tokens
            } else {
                &generation.text_tokens
            };
            let next = tokens.select(row)?;
            if candidate.get(index).copied().map(i64::from) != Some(next) {
                return Ok(Some((index, next)));
            }
        }
        anyhow::bail!("verified prefix returned no continuation token");
    })?;
    let Some((matched, next)) = validated else {
        return Ok(None);
    };
    if matched < candidate.len() {
        let keep = prompt.len() + matched;
        for slot in state.cache.iter_mut().filter(|slot| !slot.keep_when_empty) {
            let (shape, cells) = slot.value.try_extract_tensor::<f32>()?;
            let heads = usize::try_from(shape[1])?;
            let positions = usize::try_from(shape[2])?;
            let channels = usize::try_from(shape[3])?;
            let prefix = cells
                .chunks_exact(positions * channels)
                .flat_map(|head| head[..keep * channels].iter().copied())
                .collect::<Vec<_>>();
            slot.value = Tensor::from_array(([1, heads, keep, channels], prefix))?.into_dyn();
        }
    }
    tracing::trace!(target: "mesh_onnx::execution::packed_sequence::service",
        matched, "original CPU decoder accepted a verified transcript prefix");
    Ok(Some((state, next, detected, candidate[..matched].to_vec())))
}

pub(super) fn prefer_native(
    decoder: &mut Session,
    generation: &Generation,
    hidden: &DynValue,
    language: &str,
    (native, cpu): (&[u32], &[u32]),
    reason: Review,
    cancel: &AtomicBool,
) -> Result<bool> {
    if native == cpu {
        return Ok(false);
    }
    let prefix = generation.prefix(language)?;
    let local_advantage =
        local_score_advantage(decoder, generation, hidden, &prefix, (native, cpu), cancel)?;
    if !needs_whole_transcripts(local_advantage, reason) {
        return Ok(local_advantage > 0.0);
    }
    let native = score(
        decoder,
        generation,
        hidden,
        &prefix,
        native,
        0..native.len() + 1,
        cancel,
    )?;
    let cpu = score(
        decoder,
        generation,
        hidden,
        &prefix,
        cpu,
        0..cpu.len() + 1,
        cancel,
    )?;
    Ok(native > cpu)
}

pub(super) fn reference_breaks_local_tie(
    decoder: &mut Session,
    generation: &Generation,
    hidden: &DynValue,
    language: &str,
    (reference, selected): (&[u32], &[u32]),
    cancel: &AtomicBool,
) -> Result<bool> {
    if reference == selected {
        return Ok(false);
    }
    let prefix = generation.prefix(language)?;
    let advantage = local_score_advantage(
        decoder,
        generation,
        hidden,
        &prefix,
        (reference, selected),
        cancel,
    )?;
    // Preserve the selected hypothesis unless the original decoder assigns
    // nearly equal probability to both continuations at their divergence.
    Ok(advantage.abs() <= 1.02_f64.ln())
}

fn local_score_advantage(
    decoder: &mut Session,
    generation: &Generation,
    hidden: &DynValue,
    prefix: &[i64],
    (a, b): (&[u32], &[u32]),
    cancel: &AtomicBool,
) -> Result<f64> {
    let first_difference = a.iter().zip(b).take_while(|(a, b)| a == b).count();
    let remaining = a.len().min(b.len()) + 1 - first_difference;
    let window = first_difference..first_difference + remaining.min(COMPARISON_TOKENS);
    let left = score(
        decoder,
        generation,
        hidden,
        prefix,
        a,
        window.clone(),
        cancel,
    )?;
    let right = score(decoder, generation, hidden, prefix, b, window, cancel)?;
    Ok(left - right)
}

fn needs_whole_transcripts(local_advantage: f64, reason: Review) -> bool {
    reason == Review::Cpu && (-1.1_f64.ln()..=0.0).contains(&local_advantage)
}

fn score(
    decoder: &mut Session,
    generation: &Generation,
    hidden: &DynValue,
    prefix: &[i64],
    proposed: &[u32],
    window: Range<usize>,
    cancel: &AtomicBool,
) -> Result<f64> {
    check_cancel(cancel)?;
    let mut inputs = prefix.to_vec();
    inputs.extend(proposed[..window.end - 1].iter().copied().map(i64::from));
    let mut state = DecodeState::new(generation)?;
    state.prefill_scores(decoder, &inputs, hidden, |logits, vocabulary| {
        let targets = proposed
            .iter()
            .map(|&id| id as usize)
            .chain(std::iter::once(generation.eos as usize))
            .skip(window.start);
        let rows = logits
            .chunks_exact(vocabulary)
            .skip(prefix.len() - 1 + window.start);
        let total = window.clone().zip(targets.zip(rows)).try_fold(
            0.0,
            |sum, (index, (target, row))| {
                let eligible = if index == 0 {
                    &generation.first_text_tokens
                } else {
                    &generation.text_tokens
                };
                Ok::<_, anyhow::Error>(sum + token_log_probability(eligible, row, target)?)
            },
        )?;
        Ok(total / window.len() as f64)
    })
}

fn token_log_probability(tokens: &TokenRanges, logits: &[f32], target: usize) -> Result<f64> {
    let target_score = logits
        .get(target)
        .copied()
        .filter(|value| value.is_finite())
        .filter(|_| tokens.0.iter().any(|range| range.contains(&target)))
        .context("reviewed transcription contains an invalid token")?;
    let eligible = || {
        tokens
            .0
            .iter()
            .take_while(|range| range.start < logits.len())
            .flat_map(|range| {
                logits[range.start..range.end.min(logits.len())]
                    .iter()
                    .copied()
            })
            .filter(|score| score.is_finite())
    };
    let peak = eligible()
        .reduce(f32::max)
        .context("review decoder returned no usable scores")?;
    let mass = eligible()
        .map(|value| (f64::from(value) - f64::from(peak)).exp())
        .sum::<f64>();
    Ok(f64::from(target_score) - f64::from(peak) - mass.ln())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_tie_uses_whole_transcript_score_only_for_moderate_review() {
        assert!(needs_whole_transcripts(-0.08, Review::Cpu));
        assert!(!needs_whole_transcripts(-0.08, Review::Context));
        assert!(!needs_whole_transcripts(-0.2, Review::Cpu));
        assert!(!needs_whole_transcripts(0.2, Review::Cpu));
    }

    #[test]
    fn transcript_probability_uses_the_original_token_mask() -> Result<()> {
        let tokens = TokenRanges::new(3, [1].into_iter());
        let scores = [8.0, 90.0, 8.0];
        let probability = token_log_probability(&tokens, &scores, 2)?;
        assert!((probability.exp() - 0.5).abs() < 1e-12);
        assert!(token_log_probability(&tokens, &scores, 1).is_err());
        Ok(())
    }
}
