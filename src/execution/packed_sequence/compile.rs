use std::{num::NonZeroUsize, path::Path, sync::atomic::AtomicBool};

use anyhow::{Context, Result, ensure};
use half::{f16, slice::HalfFloatSliceExt};

use super::{
    CachePort, CacheSource, InitialChoice, Layout, Program, Review, TokenPolicy,
    control_token::{ControlToken, Selection, prompt_inputs},
};
use crate::execution::{
    compact_decoder::{
        cached_step,
        cached_step::{body, packed},
        prompt,
    },
    direct_ane, temporal_attention,
};

pub(crate) struct Spec<'a> {
    pub encoder: temporal_attention::Candidate,
    pub weighted_decoder: &'a [u8],
    pub prefix: prompt::Prefix<'a>,
    pub self_attention: &'a [(cached_step::Bank<'a>, cached_step::Bank<'a>)],
    pub cross_attention: &'a [(cached_step::Bank<'a>, cached_step::Bank<'a>)],
    pub capacity: usize,
    pub score_trace: bool,
    pub recheck_projection: bool,
    pub full_norm: bool,
    pub stop_gap: Option<f16>,
    pub runtime_prefix: bool,
    pub selection: Option<&'a Selection>,
    pub verified_policy: Option<(&'a [std::ops::Range<usize>], i32, NonZeroUsize)>,
    pub branch_scores: bool,
}

enum EncoderInput {
    Features,
    Positions,
    AttentionBias,
}

pub(crate) struct Compiled {
    sequence: Program,
    inputs: Vec<(EncoderInput, Vec<f16>)>,
    encoded_geometry_rows: Option<usize>,
    runtime_prefix: Option<RuntimePrefix>,
    pub vocabulary: usize,
}

pub(crate) struct Generated {
    pub tokens: Vec<u32>,
    pub selected: Option<i64>,
    pub review: Review,
    pub opening_alternative: Option<u32>,
}

struct RuntimePrefix {
    rows: body::Embeddings,
    buffer: Vec<u16>,
    selector: Option<ControlToken>,
}

impl Compiled {
    pub(crate) fn has_verified(&self) -> bool {
        self.sequence.has_verified()
    }

    pub(crate) fn new(
        backend: &direct_ane::Backend,
        spec: Spec<'_>,
        scratch: &Path,
    ) -> Result<Self> {
        let manifest = &spec.encoder.manifest;
        let width = manifest.retained_rows;
        ensure!(
            spec.prefix.hidden_shape[1] == width,
            "wrong packed encoder width"
        );
        let cache = scratch.join("native-cache");
        let joined = if spec.verified_policy.is_some() && !spec.runtime_prefix {
            match prompt::compile_joined(
                backend,
                &spec.encoder,
                spec.weighted_decoder,
                &spec.prefix,
                scratch,
                &cache,
            ) {
                Ok(program) => {
                    tracing::trace!(target: "mesh_onnx::sequence_timing", width, "joined encoder prefill ready");
                    Some(program)
                }
                Err(error) => {
                    tracing::debug!(%error, "joined encoder prefill unavailable");
                    None
                }
            }
        } else {
            None
        };
        let (encoder, mut prefill, prefix_table) = if let Some(program) = joined {
            (None, program, None)
        } else {
            let encoder = backend.compile_onnx_fp16(&spec.encoder.onnx, scratch, &cache)?;
            if spec.runtime_prefix {
                let (program, rows) = prompt::compile_runtime_prefix(
                    backend,
                    spec.weighted_decoder,
                    &spec.prefix,
                    scratch,
                    &cache,
                )?;
                (Some(encoder), program, Some(rows))
            } else {
                (
                    Some(encoder),
                    prompt::compile(
                        backend,
                        spec.weighted_decoder,
                        &spec.prefix,
                        scratch,
                        &cache,
                    )?,
                    None,
                )
            }
        };
        let encoder_output = encoder
            .as_ref()
            .map(|program| {
                program
                    .output_names()
                    .position(|name| name.to_bytes() == manifest.output.as_bytes())
                    .context("packed encoder has no hidden output")
            })
            .transpose()?;
        let inputs = encoder
            .as_ref()
            .unwrap_or(&prefill.program)
            .input_names()
            .map(|name| {
                let name = name.to_str()?;
                let port = if name == manifest.feature_input {
                    EncoderInput::Features
                } else if name == manifest.position_input {
                    EncoderInput::Positions
                } else if name == manifest.multiplicity_input {
                    EncoderInput::AttentionBias
                } else {
                    anyhow::bail!("unexpected packed encoder port {name}");
                };
                Ok((port, Vec::new()))
            })
            .collect::<Result<Vec<_>>>()?;
        let cross = spec
            .cross_attention
            .iter()
            .map(|(key, value)| (key.input, value.input))
            .collect::<Vec<_>>();
        let step = cached_step::prepare(
            spec.weighted_decoder,
            &cached_step::Spec {
                token: spec.prefix.token_input,
                logits: spec.prefix.logits,
                self_attention: spec.self_attention,
                cross_attention: &cross,
                encoder_width: width,
                capacity: spec.capacity,
            },
        )?;
        let body = body::prepare(&step, spec.prefix.token_input, spec.prefix.logits)?;
        let body_precision = if spec.full_norm {
            body::Precision::Fp16WithFullNorm
        } else {
            body::Precision::Fp16
        };
        let exported = body::export_cpu(&body, scratch, body_precision)?;
        let artifact = packed::assemble_with_options(
            &body,
            &exported,
            &step.manifest,
            spec.prefix.logits,
            scratch,
            packed::Options {
                score_trace: spec.score_trace,
                recheck_projection: spec.recheck_projection,
                stop_gap: spec.stop_gap,
            },
        )?;
        let cache_ports = artifact
            .cache
            .iter()
            .map(|port| {
                let output = step
                    .manifest
                    .banks
                    .get(&port.name)
                    .map(String::as_str)
                    .or_else(|| {
                        spec.cross_attention
                            .iter()
                            .flat_map(|&(key, value)| [key, value])
                            .find(|bank| bank.input == port.name)
                            .map(|bank| bank.output)
                    })
                    .context("unknown packed cache compiler binding")?;
                let source = prefill
                    .outputs
                    .remove(output)
                    .context("missing packed prefill cache")?;
                Ok(CachePort {
                    name: port.name.clone(),
                    shape: port.shape,
                    grows: port.grows,
                    source: match source {
                        prompt::Output::Dynamic(slot) => CacheSource::PromptOutput(slot),
                        prompt::Output::Constant(values) => CacheSource::Constant(values),
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let Some(prompt::Output::Dynamic(logits)) = prefill.outputs.remove(spec.prefix.logits)
        else {
            anyhow::bail!("packed prefill has no dynamic logits");
        };
        let joined_hidden = match prefill.outputs.remove(prompt::JOINED_HIDDEN) {
            Some(prompt::Output::Dynamic(slot)) if encoder.is_none() => Some(slot),
            None if encoder.is_some() => None,
            _ => anyhow::bail!("packed prefill has an incompatible joined encoder output"),
        };
        let prompt_inputs = encoder_output
            .map(|slot| {
                prompt_inputs(
                    &prefill.program,
                    spec.prefix.hidden,
                    slot,
                    prefix_table.is_some(),
                )
            })
            .transpose()?
            .unwrap_or_default();
        let runtime_prefix = prefix_table.map(|rows| RuntimePrefix {
            rows,
            buffer: Vec::new(),
            selector: spec.selection.and_then(|selection| {
                match ControlToken::compile(
                    backend,
                    &spec,
                    selection,
                    encoder_output?,
                    body.vocabulary,
                    scratch,
                    &cache,
                ) {
                    Ok(selector) => Some(selector),
                    Err(error) => {
                        tracing::debug!(%error, "native control-token scorer unavailable");
                        None
                    }
                }
            }),
        });
        let layout = Layout {
            prompt_inputs,
            logits,
            cache: cache_ports,
            prompt_length: spec.prefix.tokens.len(),
            capacity: spec.capacity,
            cross_width: width,
            vocabulary: body.vocabulary,
        };
        let decoder = artifact.compile(backend, &cache)?;
        let verified = spec.verified_policy.and_then(|(ranges, eos, steps)| {
            let allowed = super::service::mask(ranges, body.vocabulary);
            match packed::block::Continuation::compile(
                backend,
                packed::block::ContinuationContract {
                    decoder: &step,
                    token_input: spec.prefix.token_input,
                    logits: spec.prefix.logits,
                    cache_ports: decoder.cache_ports(),
                    allowed_mask: &allowed,
                    eos,
                },
                steps, spec.branch_scores, scratch,
            ) {
                Ok(continuation) => Some(continuation),
                Err(error) => {
                    tracing::debug!(target: "mesh_onnx::device_block", %error, "compiled device block unavailable");
                    None
                }
            }
        });
        let sequence =
            Program::load_native_stage(encoder, prefill.program, joined_hidden, decoder, layout)?;
        let sequence = if let Some(verified) = verified {
            sequence.with_verified(verified)
        } else {
            sequence
        };
        Ok(Self {
            sequence,
            inputs,
            encoded_geometry_rows: None,
            runtime_prefix,
            vocabulary: body.vocabulary,
        })
    }

    pub(crate) fn run(
        &mut self,
        prepared: &temporal_attention::PreparedInput,
        tokens: &[i64],
        select: bool,
        policy: &TokenPolicy<'_>,
        cancel: &AtomicBool,
        initial: Option<&InitialChoice<'_>>,
    ) -> Result<Generated> {
        let geometry_changed = self.encoded_geometry_rows != Some(prepared.active_rows);
        for (port, buffer) in &mut self.inputs {
            let values = match port {
                EncoderInput::Features => &prepared.features,
                EncoderInput::Positions if geometry_changed => &prepared.positions,
                EncoderInput::AttentionBias if geometry_changed => &prepared.log_multiplicity,
                _ => continue,
            };
            buffer.resize(values.len(), f16::ZERO);
            buffer.convert_from_f32_slice(values);
        }
        self.encoded_geometry_rows = Some(prepared.active_rows);
        let inputs = self
            .inputs
            .iter()
            .map(|(_, values)| values.reinterpret_cast())
            .collect::<Vec<_>>();
        let mut selected = None;
        let runtime_prefix = &mut self.runtime_prefix;
        let decoded = self.sequence.run_with_prefix(
            &inputs,
            &prepared.log_multiplicity,
            policy,
            cancel,
            initial,
            |encoded, bias| {
                let Some(runtime) = runtime_prefix else {
                    ensure!(!select, "missing runtime prefill");
                    return Ok(None);
                };
                let chosen = if select {
                    let selector = runtime
                        .selector
                        .as_mut()
                        .context("native control-token scorer unavailable")?;
                    let token = selector.choose(encoded, bias)?;
                    selected = Some(token);
                    Some((selector.position, token))
                } else {
                    None
                };
                runtime.buffer.clear();
                for (position, &id) in tokens.iter().enumerate() {
                    let id = chosen
                        .filter(|(slot, _)| *slot == position)
                        .map_or(id, |(_, token)| token);
                    let row = runtime
                        .rows
                        .row(usize::try_from(id)?)
                        .context("runtime prefix token is outside its table")?;
                    runtime
                        .buffer
                        .extend(row.iter().map(|&value| f16::from_f32(value).to_bits()));
                }
                Ok(Some(runtime.buffer.as_slice()))
            },
        )?;
        Ok(Generated {
            tokens: decoded.tokens,
            selected,
            review: decoded.review,
            opening_alternative: decoded.opening_alternative,
        })
    }
}
