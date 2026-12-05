//! Whisper Tiny encoder/merged-decoder transcription with request-local KV state.

mod audio;
#[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
mod review_scores;

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::Path;
#[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail};
use ort::session::SessionInputValue;
use ort::value::{DynValue, Tensor, ValueType};
use serde::Serialize;
use tokenizers::Tokenizer;

use super::{Variant, graph, read_json};
#[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
use crate::execution::packed_sequence::service;
use crate::execution::{Graph as Session, SessionOptions};

/// A completed short-audio transcription. Streaming/timestamps are not advertised.
#[derive(Debug, Clone, Serialize)]
pub struct Transcription {
    pub text: String,
    pub language: String,
    pub generated_tokens: usize,
}

/// Validate a bounded supported WAV upload before acquiring model residency.
///
/// Supports 16 kHz PCM16 or float32, mono/stereo, up to 30 seconds.
pub fn validate_wav(bytes: &[u8]) -> Result<()> {
    audio::decode_wav(bytes).map(|_| ())
}

struct Generation {
    start: i64,
    eos: i64,
    transcribe: i64,
    no_timestamps: i64,
    languages: BTreeMap<String, i64>,
    text_tokens: TokenRanges,
    first_text_tokens: TokenRanges,
    max_positions: usize,
    layers: usize,
    heads: usize,
    head_dim: usize,
}

pub struct Whisper {
    encoder: Session,
    decoder: Session,
    tokenizer: Tokenizer,
    generation: Generation,
    frontend_threads: usize,
    #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
    native: Option<service::Worker>,
    #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
    reference_review: Option<service::Worker>,
    #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
    cpu_retry: Option<CpuRetry>,
}

#[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
struct CpuRetry {
    encoder: PathBuf,
    decoder: PathBuf,
    options: SessionOptions,
    sessions: Option<(Session, Session)>,
}

#[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
impl CpuRetry {
    fn sessions(&mut self) -> Result<(&mut Session, &mut Session)> {
        if self.sessions.is_none() {
            let encoder = self.options.load(&self.encoder)?;
            let decoder = self.options.load(&self.decoder)?;
            self.sessions = Some((encoder, decoder));
        }
        let (encoder, decoder) = self
            .sessions
            .as_mut()
            .context("missing CPU retry sessions")?;
        Ok((encoder, decoder))
    }
}

impl Whisper {
    pub fn load(directory: &Path, threads: usize, variant: Variant) -> Result<Self> {
        Self::load_with_execution(directory, &SessionOptions::cpu(threads), variant)
    }

    pub fn load_with_execution(
        directory: &Path,
        options: &SessionOptions,
        variant: Variant,
    ) -> Result<Self> {
        options.validate()?;
        let config = read_json(directory, "config.json")?;
        let generation = read_json(directory, "generation_config.json")?;
        let preprocessor = read_json(directory, "preprocessor_config.json")?;
        if preprocessor["sampling_rate"].as_u64() != Some(16_000)
            || preprocessor["feature_size"].as_u64() != Some(80)
            || preprocessor["n_fft"].as_u64() != Some(400)
            || preprocessor["hop_length"].as_u64() != Some(160)
        {
            bail!(
                "unsupported Whisper feature extractor; this recipe requires 16 kHz/80 Mel/400 FFT/160 hop"
            );
        }
        let tokenizer = Tokenizer::from_file(directory.join("tokenizer.json"))
            .map_err(|error| anyhow::anyhow!("load Whisper tokenizer: {error}"))?;
        let encoder_path = graph(directory, "encoder_model", variant);
        let decoder_path = graph(directory, "decoder_model_merged", variant);
        #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
        let verified = matches!(variant, Variant::Fp32)
            && options.device == crate::execution::Device::Ane
            && service::verified_enabled(options.coreml_cpu_only_control()?);
        let load_fallback = |path: &Path| {
            #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
            if verified {
                return options.load_coreml_cpu_fallback(path);
            }
            options.load(path)
        };
        let decoder = load_fallback(&decoder_path)?;
        if !decoder
            .inputs()
            .iter()
            .any(|input| input.name() == "use_cache_branch")
        {
            bail!("Whisper recipe requires the merged decoder with use_cache_branch");
        }
        let encoder = load_fallback(&encoder_path)?;
        let generation = Generation::from_config(&config, &generation)?;
        #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
        let (native, reference_review) = if matches!(variant, Variant::Fp32) {
            let contract = generation.sequence_contract(
                &tokenizer,
                verified || service::experimental_opening_guard(),
            )?;
            let reference = if verified {
                service::Worker::for_cpu_review(
                    encoder_path.clone(),
                    decoder_path.clone(),
                    contract.clone(),
                )?
            } else {
                None
            };
            let native = service::Worker::for_execution(
                options,
                encoder_path.clone(),
                decoder_path.clone(),
                contract,
            )?;
            (native, reference)
        } else {
            (None, None)
        };
        Ok(Self {
            encoder,
            #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
            cpu_retry: (verified
                || (cfg!(feature = "coreml-cpu-control")
                    && std::env::var_os("ONNX_PACKED_RETRY_ON_CPU")
                        .is_some_and(|value| value == "1")))
            .then(|| CpuRetry {
                encoder: encoder_path.clone(),
                decoder: decoder_path.clone(),
                options: SessionOptions::cpu(options.cpu_threads),
                sessions: None,
            }),
            #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
            native,
            #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
            reference_review,
            decoder,
            tokenizer,
            generation,
            frontend_threads: options.cpu_threads,
        })
    }

    /// Transcribe at most 30 seconds of PCM16/float32 WAV at 16 kHz.
    pub fn transcribe_wav(
        &mut self,
        wav: &[u8],
        language: &str,
        max_output_tokens: usize,
        cancel: &AtomicBool,
    ) -> Result<Transcription> {
        check_cancel(cancel)?;
        self.validate_request(language, max_output_tokens)?;
        let samples = audio::decode_wav(wav)?;
        let features = audio::log_mel_with_threads(&samples, cancel, self.frontend_threads)?;
        check_cancel(cancel)?;
        #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
        let mut review = None;
        #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
        let mut uncertain_opening = false;
        #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
        let features = if let Some(worker) = &self.native
            && (language != "auto" || worker.supports_selection())
        {
            let automatic = language == "auto";
            let prefix = if automatic {
                self.generation.prefix_tokens(self.generation.start)
            } else {
                self.generation.prefix(language)?
            };
            // Ask the original decoder to check an exceptionally sparse
            // result, while honoring the caller's requested token limit.
            let seconds = samples.len() / audio::SAMPLE_RATE;
            let minimum_completion = if seconds >= 4 {
                seconds.min(max_output_tokens)
            } else {
                0
            };
            match worker.run(
                features,
                &prefix,
                automatic,
                max_output_tokens,
                minimum_completion,
                cancel,
            )? {
                service::Outcome::Tokens(result) => {
                    let detected = match result.selected {
                        Some(token) => self.generation.language_name(token)?.to_owned(),
                        None => language.to_owned(),
                    };
                    return self.finish(result.tokens, detected, cancel);
                }
                service::Outcome::Review {
                    candidate,
                    features,
                } => {
                    let detected = match candidate.selected {
                        Some(token) => self.generation.language_name(token)?.to_owned(),
                        None => language.to_owned(),
                    };
                    review = Some((candidate.tokens, detected, candidate.review));
                    features
                }
                service::Outcome::Uncertain(features) => {
                    uncertain_opening = true;
                    features
                }
                service::Outcome::Fallback(features) => features,
            }
        } else {
            features
        };
        #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
        let reference_review = if let Some(worker) = &self.reference_review
            && let Some((candidate, detected, reason)) = &review
            && *reason != crate::execution::packed_sequence::Review::Completion
            && candidate.len() < max_output_tokens
        {
            let prefix = self.generation.prefix(detected)?;
            match worker.run(
                features.clone(),
                &prefix,
                false,
                max_output_tokens,
                0,
                cancel,
            )? {
                service::Outcome::Tokens(result) if result.tokens.len() < max_output_tokens => {
                    Some(result.tokens)
                }
                _ => None,
            }
        } else {
            None
        };
        let (encoder, decoder) = (&mut self.encoder, &mut self.decoder);
        #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
        let mut original_review = false;
        #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
        let (encoder, decoder) = if (review.is_some() || uncertain_opening)
            && let Some(cpu) = &mut self.cpu_retry
        {
            match cpu.sessions() {
                Ok(sessions) => {
                    original_review = true;
                    if uncertain_opening {
                        tracing::trace!(target: "mesh_onnx::execution::packed_sequence::service",
                            "uncertain opening retried with original CPU graphs");
                    } else {
                        tracing::trace!(target: "mesh_onnx::execution::packed_sequence::service",
                            "review retry uses original CPU graphs");
                    }
                    sessions
                }
                Err(error) => {
                    tracing::debug!(%error, "CPU review graphs unavailable");
                    (encoder, decoder)
                }
            }
        } else {
            (encoder, decoder)
        };
        let encoder_outputs = encoder.run(ort::inputs!["input_features" => Tensor::from_array(([1, audio::MELS, audio::FRAMES], features))?])?;
        let hidden = encoder_outputs
            .get("last_hidden_state")
            .context("Whisper encoder last_hidden_state missing")?;
        let (shape, values) = hidden.try_extract_tensor::<f32>()?;
        if shape.as_ref() != [1, 1500, 384] || values.iter().any(|value| !value.is_finite()) {
            bail!("invalid Whisper Tiny encoder output: expected finite [1, 1500, 384]");
        }
        #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
        let reviewed_prefix = if original_review
            && let Some((candidate, candidate_language, _)) = &review
            && candidate.len() < max_output_tokens
        {
            match review_scores::resume_greedy(
                decoder,
                &self.generation,
                hidden,
                language,
                candidate,
                candidate_language,
                cancel,
            ) {
                Ok(result) => result,
                Err(error) => {
                    check_cancel(cancel)?;
                    tracing::debug!(%error, "CPU review could not verify the transcript prefix");
                    None
                }
            }
        } else {
            None
        };
        #[cfg(not(all(feature = "coreml", target_os = "macos", target_arch = "aarch64")))]
        let reviewed_prefix = None;
        let (mut state, mut next, detected_language, mut text_tokens) = match reviewed_prefix {
            Some(prefix) => prefix,
            None => {
                let (state, next, detected) =
                    decode_prompt(decoder, &self.generation, hidden, language, cancel)?;
                (state, next, detected, Vec::new())
            }
        };
        for step in text_tokens.len()..max_output_tokens {
            check_cancel(cancel)?;
            if next == self.generation.eos {
                break;
            }
            text_tokens.push(u32::try_from(next).context("invalid Whisper output token")?);
            if step + 1 < max_output_tokens {
                next = state.step(decoder, next, hidden, |logits| {
                    self.generation.text_tokens.select(logits)
                })?;
            }
        }
        #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
        if let Some((candidate, candidate_language, reason)) = review
            && candidate_language == detected_language
        {
            if service::prefer_complete_candidate(&candidate, &text_tokens) {
                tracing::trace!(target: "mesh_onnx::execution::packed_sequence::service", "using complete native transcript after a shorter retry");
                text_tokens = candidate;
            } else if original_review
                && reason != crate::execution::packed_sequence::Review::Completion
                && candidate.len() < max_output_tokens
                && text_tokens.len() < max_output_tokens
            {
                match review_scores::prefer_native(
                    decoder,
                    &self.generation,
                    hidden,
                    &detected_language,
                    (&candidate, &text_tokens),
                    reason,
                    cancel,
                ) {
                    Ok(true) => {
                        tracing::trace!(target: "mesh_onnx::execution::packed_sequence::service", "original decoder preferred the complete native transcript");
                        text_tokens = candidate;
                    }
                    Ok(false) => {}
                    Err(error) => tracing::debug!(%error, "review transcript scoring unavailable"),
                }
            }
            if original_review
                && let Some(reference) = reference_review
                && text_tokens.len() < max_output_tokens
                && reference.len() * 4 >= text_tokens.len() * 3
            {
                match review_scores::reference_breaks_local_tie(
                    decoder,
                    &self.generation,
                    hidden,
                    &detected_language,
                    (&reference, &text_tokens),
                    cancel,
                ) {
                    Ok(true) => {
                        tracing::trace!(target: "mesh_onnx::execution::packed_sequence::service",
                            "using packed CPU transcript after an original-decoder near tie");
                        text_tokens = reference;
                    }
                    Ok(false) => {}
                    Err(error) => {
                        check_cancel(cancel)?;
                        tracing::debug!(%error, "packed CPU transcript comparison unavailable");
                    }
                }
            }
        }
        drop(encoder_outputs);
        self.finish(text_tokens, detected_language, cancel)
    }

    fn finish(
        &self,
        text_tokens: Vec<u32>,
        language: String,
        cancel: &AtomicBool,
    ) -> Result<Transcription> {
        check_cancel(cancel)?;
        let text = self
            .tokenizer
            .decode(&text_tokens, true)
            .map_err(|error| anyhow::anyhow!("decode Whisper tokens: {error}"))?;
        Ok(Transcription {
            text: text.trim().to_owned(),
            language,
            generated_tokens: text_tokens.len(),
        })
    }

    fn validate_request(&self, language: &str, limit: usize) -> Result<()> {
        if limit == 0
            || limit
                .checked_add(4)
                .is_none_or(|total| total > self.generation.max_positions)
        {
            bail!(
                "max_output_tokens must be between 1 and {}",
                self.generation.max_positions - 4
            );
        }
        if language != "auto"
            && !self
                .generation
                .languages
                .contains_key(&format!("<|{language}|>"))
        {
            return Err(super::InvalidRequest(
                "language must be auto or a language code supported by this Whisper model",
            )
            .into());
        }
        Ok(())
    }
}

/// Run the deterministic decoder prefix in its uncached branch. Automatic
/// language selection still uses the original start-token prediction.
fn decode_prompt(
    decoder: &mut Session,
    generation: &Generation,
    hidden: &DynValue,
    language: &str,
    cancel: &AtomicBool,
) -> Result<(DecodeState, i64, String)> {
    let mut detected = language.to_owned();
    let (language_token, detection_state) = if language == "auto" {
        let mut state = DecodeState::new(generation)?;
        let token = state.step(decoder, generation.start, hidden, |logits| {
            generation.language_token(language, logits, &mut detected)
        })?;
        (token, Some(state))
    } else {
        (
            generation.language_token(language, &[], &mut detected)?,
            None,
        )
    };
    let prompt = generation.prefix_tokens(language_token);
    let mut state = DecodeState::new(generation)?;
    let accepts_prompt = decoder.inputs().iter().any(|input| {
        input.name() == "input_ids"
            && matches!(
                input.dtype(),
                ValueType::Tensor { shape, .. }
                    if shape.len() == 2 && (shape[1] < 0 || shape[1] == prompt.len() as i64)
            )
    });
    if accepts_prompt {
        check_cancel(cancel)?;
        match state.prefill(decoder, &prompt, hidden, |logits| {
            generation.first_text_tokens.select(logits)
        }) {
            Ok(first) => return Ok((state, first, detected)),
            Err(error) => {
                tracing::debug!(%error, "batched decoder prompt failed; using token-by-token prompt");
                state = DecodeState::new(generation)?;
            }
        }
    }
    let skip = usize::from(detection_state.is_some());
    let mut state = detection_state.unwrap_or(state);
    for &token in &prompt[skip..prompt.len() - 1] {
        check_cancel(cancel)?;
        state.step(decoder, token, hidden, |_| Ok(()))?;
    }
    check_cancel(cancel)?;
    let first = state.step(decoder, generation.no_timestamps, hidden, |logits| {
        generation.first_text_tokens.select(logits)
    })?;
    Ok((state, first, detected))
}

impl Generation {
    #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
    fn sequence_contract(&self, tokenizer: &Tokenizer, guarded: bool) -> Result<service::Contract> {
        let banks = |attention| {
            (0..self.layers)
                .map(|layer| {
                    (
                        cache_names(layer, attention, "key"),
                        cache_names(layer, attention, "value"),
                    )
                })
                .collect()
        };
        Ok(service::Contract {
            hidden: "encoder_hidden_states",
            token: "input_ids",
            logits: "logits",
            hidden_channels: self.heads * self.head_dim,
            growing: banks("decoder"),
            cross: banks("encoder"),
            eos: i32::try_from(self.eos)?,
            first: self.first_text_tokens.0.clone(),
            next: self.text_tokens.0.clone(),
            selection: Some(service::Selection {
                query: vec![self.start],
                position: 1,
                candidates: self.languages.values().copied().collect(),
            }),
            token_classes: guarded
                .then(|| self.token_classes(tokenizer))
                .flatten()
                .map(std::sync::Arc::new),
        })
    }

    #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
    fn token_classes(&self, tokenizer: &Tokenizer) -> Option<service::TokenClasses> {
        let ranges = self.first_text_tokens.0.iter().chain(&self.text_tokens.0);
        let limit = ranges.clone().map(|range| range.end).max()?;
        let mut classes = (0..u32::try_from(limit).ok()?).collect::<Vec<_>>();
        let mut lexical = vec![true; limit];
        let mut normalized = std::collections::HashMap::new();
        for id in ranges.flat_map(|range| range.clone()) {
            let id_token = u32::try_from(id).ok()?;
            let Ok(text) = tokenizer.decode(&[id_token], true) else {
                continue;
            };
            let word = text.trim();
            if word.contains('\u{fffd}') {
                continue;
            }
            lexical[id] = word.chars().any(char::is_alphanumeric);
            if !word.is_empty() {
                classes[id] = *normalized.entry(word.to_lowercase()).or_insert(id_token);
            }
        }
        Some(service::TokenClasses {
            equivalent: classes,
            lexical,
        })
    }

    fn prefix_tokens(&self, language_token: i64) -> [i64; 4] {
        [
            self.start,
            language_token,
            self.transcribe,
            self.no_timestamps,
        ]
    }

    #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
    fn prefix(&self, language: &str) -> Result<[i64; 4]> {
        self.languages
            .get(&format!("<|{language}|>"))
            .map(|&token| self.prefix_tokens(token))
            .context("unsupported Whisper language")
    }

    #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
    fn language_name(&self, token: i64) -> Result<&str> {
        self.languages
            .iter()
            .rev()
            .find_map(|(name, &id)| (id == token).then_some(name.as_str()))
            .map(|name| name.trim_start_matches("<|").trim_end_matches("|>"))
            .context("native prefill selected an unknown language")
    }

    fn from_config(config: &serde_json::Value, generation: &serde_json::Value) -> Result<Self> {
        let required = |name: &str| {
            generation[name]
                .as_i64()
                .or_else(|| config[name].as_i64())
                .with_context(|| format!("Whisper {name} missing"))
        };
        let heads = config["decoder_attention_heads"]
            .as_u64()
            .context("Whisper decoder heads missing")? as usize;
        let width = config["d_model"]
            .as_u64()
            .context("Whisper model width missing")? as usize;
        let layers = config["decoder_layers"]
            .as_u64()
            .context("Whisper decoder layers missing")? as usize;
        let max_positions = config["max_target_positions"]
            .as_u64()
            .context("Whisper decoder context missing")? as usize;
        if heads != 6 || width != 384 || layers != 4 || max_positions != 448 {
            bail!("invalid Whisper decoder configuration");
        }
        let languages = generation["lang_to_id"]
            .as_object()
            .context("Whisper language token map missing")?
            .iter()
            .map(|(name, id)| {
                Ok((
                    name.clone(),
                    id.as_i64().context("invalid Whisper language token")?,
                ))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        let tokens = |name: &str| -> Result<BTreeSet<i64>> {
            generation[name]
                .as_array()
                .into_iter()
                .flatten()
                .map(|id| id.as_i64().context("invalid suppressed Whisper token"))
                .collect()
        };
        let start = required("decoder_start_token_id")?;
        let suppressed = tokens("suppress_tokens")?;
        let begin_suppressed = tokens("begin_suppress_tokens")?;
        let result = Self {
            start,
            eos: required("eos_token_id")?,
            transcribe: generation["task_to_id"]["transcribe"]
                .as_i64()
                .context("Whisper transcription task token missing")?,
            no_timestamps: required("no_timestamps_token_id")?,
            languages,
            text_tokens: TokenRanges::new(start, suppressed.iter().copied()),
            first_text_tokens: TokenRanges::new(
                start,
                suppressed.union(&begin_suppressed).copied(),
            ),
            max_positions,
            layers,
            heads,
            head_dim: width / heads,
        };
        let valid_token = |token: i64| (0..100_000).contains(&token);
        if !valid_token(result.start)
            || !valid_token(result.eos)
            || !valid_token(result.transcribe)
            || !valid_token(result.no_timestamps)
            || result.start <= result.eos
            || result.no_timestamps <= result.start
            || result.languages.is_empty()
            || result.languages.values().any(|token| !valid_token(*token))
        {
            bail!("invalid Whisper generation token configuration");
        }
        Ok(result)
    }

    fn language_token(&self, language: &str, logits: &[f32], detected: &mut String) -> Result<i64> {
        if language != "auto" {
            return self
                .languages
                .get(&format!("<|{language}|>"))
                .copied()
                .context("unsupported Whisper language");
        }
        let (name, token) = self
            .languages
            .iter()
            .filter(|(_, token)| **token >= 0)
            .filter_map(|(name, token)| {
                logits
                    .get(*token as usize)
                    .filter(|score| score.is_finite())
                    .map(|score| (name, *token, *score))
            })
            .max_by(|a, b| a.2.total_cmp(&b.2))
            .map(|(name, token, _)| (name, token))
            .context("Whisper returned no usable language logits")?;
        *detected = name
            .trim_start_matches("<|")
            .trim_end_matches("|>")
            .to_owned();
        Ok(token)
    }
}

/// A zero-length cache tensor for the first decoder pass.
///
/// The merged decoder always declares `past_key_values.*` inputs, and the
/// no-cache branch reads them only through its `use_cache_branch` arm, so the
/// first pass must supply them with a zero-length sequence axis. `ort`'s tuple
/// and slice constructors reject that shape — `ToShape` refuses any dimension
/// below 1 — so the tensor is built from an owned `ndarray` array, whose
/// conversion passes the shape straight to `CreateTensorWithDataAsOrtValue`.
fn empty_cache_tensor(generation: &Generation) -> Result<Tensor<f32>> {
    Ok(Tensor::from_array(ndarray::Array4::<f32>::zeros((
        1,
        generation.heads,
        0,
        generation.head_dim,
    )))?)
}

struct DecodeState {
    cache: Vec<CacheSlot>,
    token: Tensor<i64>,
    use_cache_branch: Tensor<bool>,
}

struct CacheSlot {
    input: String,
    output: String,
    keep_when_empty: bool,
    value: DynValue,
}

impl DecodeState {
    fn new(generation: &Generation) -> Result<Self> {
        let mut cache = Vec::with_capacity(generation.layers * 4);
        for layer in 0..generation.layers {
            for attention in ["decoder", "encoder"] {
                for kind in ["key", "value"] {
                    let (input, output) = cache_names(layer, attention, kind);
                    cache.push(CacheSlot {
                        input,
                        output,
                        keep_when_empty: attention == "encoder",
                        value: empty_cache_tensor(generation)?.into_dyn(),
                    });
                }
            }
        }
        Ok(Self {
            cache,
            token: Tensor::from_array(([1, 1], vec![0]))?,
            use_cache_branch: Tensor::from_array(([1], vec![false]))?,
        })
    }

    fn step<R>(
        &mut self,
        decoder: &mut Session,
        token: i64,
        hidden: &DynValue,
        select: impl FnOnce(&[f32]) -> Result<R>,
    ) -> Result<R> {
        self.token.extract_tensor_mut().1[0] = token;
        self.evaluate(decoder, None, 1, hidden, |logits, _| select(logits))
    }

    fn prefill<R>(
        &mut self,
        decoder: &mut Session,
        tokens: &[i64],
        hidden: &DynValue,
        select: impl FnOnce(&[f32]) -> Result<R>,
    ) -> Result<R> {
        self.prefill_scores(decoder, tokens, hidden, |logits, vocabulary| {
            select(&logits[logits.len() - vocabulary..])
        })
    }

    fn prefill_scores<R>(
        &mut self,
        decoder: &mut Session,
        tokens: &[i64],
        hidden: &DynValue,
        select: impl FnOnce(&[f32], usize) -> Result<R>,
    ) -> Result<R> {
        anyhow::ensure!(
            !self.use_cache_branch.extract_tensor().1[0],
            "Whisper prefill requires an empty decoder cache"
        );
        let ids = Tensor::from_array(([1, tokens.len()], tokens.to_vec()))?;
        self.evaluate(decoder, Some(&ids), tokens.len(), hidden, select)
    }

    fn evaluate<R>(
        &mut self,
        decoder: &mut Session,
        ids: Option<&Tensor<i64>>,
        token_count: usize,
        hidden: &DynValue,
        select: impl FnOnce(&[f32], usize) -> Result<R>,
    ) -> Result<R> {
        let has_cache = self.use_cache_branch.extract_tensor().1[0];
        let mut inputs: Vec<(&str, SessionInputValue<'_>)> =
            Vec::with_capacity(3 + self.cache.len());
        inputs.push(("input_ids", ids.unwrap_or(&self.token).view().into()));
        inputs.push(("encoder_hidden_states", hidden.view().into()));
        inputs.push(("use_cache_branch", self.use_cache_branch.view().into()));
        inputs.extend(
            self.cache
                .iter()
                .map(|slot| (slot.input.as_str(), slot.value.view().into())),
        );
        let mut outputs = decoder.run(inputs)?;
        let (shape, logits) = outputs
            .get("logits")
            .context("Whisper decoder logits missing")?
            .try_extract_tensor::<f32>()?;
        if shape.len() != 3
            || shape[0] != 1
            || usize::try_from(shape[1]).ok() != Some(token_count)
            || shape[2] <= 0
            || shape[2] > 100_000
        {
            bail!("invalid Whisper decoder logits shape");
        }
        anyhow::ensure!(!logits.is_empty(), "Whisper decoder returned no score row");
        let selected = select(logits, shape[2] as usize)?;
        let prefill_width = if token_count > 1 {
            Some(hidden.try_extract_tensor::<f32>()?.0[1])
        } else {
            None
        };
        for slot in &mut self.cache {
            let candidate = outputs
                .remove(&slot.output)
                .with_context(|| format!("Whisper cache output {} missing", slot.output))?;
            let (shape, _) = candidate.try_extract_tensor::<f32>()?;
            if let Some(width) = prefill_width {
                let (empty, _) = slot.value.try_extract_tensor::<f32>()?;
                let positions = if slot.keep_when_empty {
                    width
                } else {
                    token_count as i64
                };
                anyhow::ensure!(
                    shape.as_ref() == [empty[0], empty[1], positions, empty[3]],
                    "invalid Whisper prefill cache shape for {}",
                    slot.output
                );
            }
            // The merged cached branch can emit empty encoder placeholders. Retain
            // the first-pass encoder KV instead of replacing it with that placeholder.
            if !slot.keep_when_empty || !has_cache || shape.iter().all(|dimension| *dimension > 0) {
                slot.value = candidate;
            }
        }
        self.use_cache_branch.extract_tensor_mut().1[0] = true;
        Ok(selected)
    }
}

fn cache_names(layer: usize, attention: &str, kind: &str) -> (String, String) {
    let suffix = format!("{layer}.{attention}.{kind}");
    (
        format!("past_key_values.{suffix}"),
        format!("present.{suffix}"),
    )
}

#[derive(Clone)]
struct TokenRanges(Vec<Range<usize>>);

impl TokenRanges {
    fn new(text_end: i64, sorted_suppressed: impl Iterator<Item = i64>) -> Self {
        let text_end = text_end.clamp(0, 100_000) as usize;
        let mut ranges = Vec::new();
        let mut start = 0;
        for token in sorted_suppressed.filter(|&id| (0..text_end as i64).contains(&id)) {
            let token = token as usize;
            if start < token {
                ranges.push(start..token);
            }
            start = token + 1;
        }
        if start < text_end {
            ranges.push(start..text_end);
        }
        Self(ranges)
    }

    fn select(&self, logits: &[f32]) -> Result<i64> {
        self.0
            .iter()
            .take_while(|range| range.start < logits.len())
            .filter_map(|range| {
                logits[range.start..range.end.min(logits.len())]
                    .iter()
                    .enumerate()
                    .filter(|(_, value)| value.is_finite())
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(offset, value)| (range.start + offset, value))
            })
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(index, _)| index as i64)
            .context("Whisper has no usable unsuppressed output token")
    }
}

fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        bail!("transcription cancelled");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_decode_obeys_suppression_and_timestamp_boundary() {
        let logits = [0.1, 2.0, 3.0, f32::NAN, 10.0];
        assert_eq!(
            TokenRanges::new(4, [2].into_iter())
                .select(&logits)
                .unwrap(),
            1
        );
        assert_eq!(
            TokenRanges::new(4, [1, 2].into_iter())
                .select(&logits)
                .unwrap(),
            0
        );
    }

    #[test]
    fn greedy_ranges_preserve_ties_signed_zeros_and_short_logits() {
        let ranges = TokenRanges::new(10, [-1, 1, 3, 42].into_iter());
        assert_eq!(
            ranges
                .select(&[-0.0, 8.0, 0.0, 9.0, -0.0, f32::INFINITY])
                .unwrap(),
            2
        );
        assert_eq!(ranges.select(&[0.5, 8.0, 0.5, 9.0, 0.5]).unwrap(), 4);
        assert!(ranges.select(&[f32::NAN, 8.0, f32::NEG_INFINITY]).is_err());
        assert!(ranges.select(&[]).is_err());
    }

    #[test]
    fn pre_cancelled_requests_fail_without_touching_sessions() {
        assert!(check_cancel(&AtomicBool::new(true)).is_err());
        assert!(check_cancel(&AtomicBool::new(false)).is_ok());
    }

    #[test]
    fn language_detection_uses_only_declared_language_tokens() {
        let config = serde_json::json!({
            "decoder_attention_heads": 6, "d_model": 384,
            "decoder_layers": 4, "max_target_positions": 448,
        });
        let generation = serde_json::json!({
            "decoder_start_token_id": 11, "eos_token_id": 10,
            "no_timestamps_token_id": 20, "task_to_id": {"transcribe": 19},
            "lang_to_id": {"<|en|>": 12, "<|fr|>": 13},
            "suppress_tokens": [], "begin_suppress_tokens": [],
        });
        let parsed = Generation::from_config(&config, &generation).unwrap();
        let mut logits = vec![100.0; 21];
        logits[12] = 0.1;
        logits[13] = 0.5;
        let mut language = "auto".to_string();
        assert_eq!(
            parsed
                .language_token("auto", &logits, &mut language)
                .unwrap(),
            13
        );
        assert_eq!(language, "fr");
        assert_eq!(
            parsed.language_token("en", &logits, &mut language).unwrap(),
            12
        );
        let mut malformed = generation;
        malformed["decoder_start_token_id"] = serde_json::json!(-1);
        assert!(Generation::from_config(&config, &malformed).is_err());
    }

    #[test]
    #[ignore = "requires a Whisper bundle and a short 16 kHz WAV; set ONNX_WHISPER_MODEL_DIR and/or ONNX_WHISPER_INT8_MODEL_DIR, plus ONNX_WHISPER_WAV"]
    fn whisper_transcribes_with_request_local_decoder_state() {
        let audio =
            std::fs::read(std::env::var("ONNX_WHISPER_WAV").expect("ONNX_WHISPER_WAV")).unwrap();
        let mut ran = 0;
        for (variable, variant) in [
            ("ONNX_WHISPER_MODEL_DIR", Variant::Fp32),
            ("ONNX_WHISPER_INT8_MODEL_DIR", Variant::Int8),
        ] {
            let Ok(dir) = std::env::var(variable) else {
                continue;
            };
            let mut engine = Whisper::load(Path::new(&dir), 1, variant).unwrap();
            let first = engine
                .transcribe_wav(&audio, "auto", 128, &AtomicBool::new(false))
                .unwrap();
            let second = engine
                .transcribe_wav(&audio, "auto", 128, &AtomicBool::new(false))
                .unwrap();
            // Request-local decoder state: a second pass over the same audio
            // must reproduce the first transcript exactly. A leaked cache drifts.
            assert_eq!(first.text, second.text, "{variable}");
            assert!(!first.text.is_empty(), "{variable}");
            // The fixture is spoken English and detection runs off the first
            // decoder step's logits, so this pins detection as well as decode.
            assert_eq!(first.language, "en", "{variable}");
            assert_eq!(second.language, "en", "{variable}");
            let explicit = engine
                .transcribe_wav(&audio, "en", 128, &AtomicBool::new(false))
                .unwrap();
            assert_eq!(explicit.text, first.text, "{variable}: explicit language");
            assert_eq!(
                explicit.generated_tokens, first.generated_tokens,
                "{variable}"
            );
            let limited = engine
                .transcribe_wav(&audio, "en", 1, &AtomicBool::new(false))
                .unwrap();
            assert_eq!(limited.generated_tokens, 1, "{variable}: token limit");

            let cancel = AtomicBool::new(false);
            let samples = audio::decode_wav(&audio).unwrap();
            let features = audio::log_mel_with_threads(&samples, &cancel, 1).unwrap();
            let encoded = engine
                .encoder
                .run(ort::inputs![
                    "input_features" => Tensor::from_array(([1, audio::MELS, audio::FRAMES], features)).unwrap()
                ])
                .unwrap();
            let hidden = encoded.get("last_hidden_state").unwrap();
            let generation = &engine.generation;
            let prompt = [
                generation.start,
                generation.languages["<|en|>"],
                generation.transcribe,
                generation.no_timestamps,
            ];
            let mut serial = DecodeState::new(generation).unwrap();
            for &token in &prompt[..3] {
                serial
                    .step(&mut engine.decoder, token, hidden, |_| Ok(()))
                    .unwrap();
            }
            let first_token = serial
                .step(&mut engine.decoder, prompt[3], hidden, |scores| {
                    generation.first_text_tokens.select(scores)
                })
                .unwrap();
            let mut batched = DecodeState::new(generation).unwrap();
            assert_eq!(
                batched
                    .prefill(&mut engine.decoder, &prompt, hidden, |scores| {
                        generation.first_text_tokens.select(scores)
                    })
                    .unwrap(),
                first_token,
                "{variable}: prefill first token",
            );
            let next = |scores: &[f32]| generation.text_tokens.select(scores);
            assert_eq!(
                batched
                    .step(&mut engine.decoder, first_token, hidden, next)
                    .unwrap(),
                serial
                    .step(&mut engine.decoder, first_token, hidden, next)
                    .unwrap(),
                "{variable}: cached continuation",
            );
            // Pin the complete known output, including Tiny's "routes" ->
            // "roots" and "node" -> "note" mistakes. The fixture README records
            // spoken text separately so this is a reproducibility assertion,
            // not a claim of verbatim recognition quality.
            let normalize = |text: &str| {
                text.split(|ch: char| !ch.is_alphanumeric())
                    .filter(|word| !word.is_empty())
                    .map(str::to_lowercase)
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            assert_eq!(
                normalize(&first.text),
                "the quick brown fox jumps over the lazy dog mesh roots speech recognition to whichever note is serving the model",
                "{variable}: complete fixture transcript"
            );
            assert!(first.generated_tokens > 4, "{variable}: no decoder steps");
            ran += 1;
        }
        assert!(
            ran > 0,
            "set ONNX_WHISPER_MODEL_DIR and/or ONNX_WHISPER_INT8_MODEL_DIR"
        );
    }
}
