use std::{
    borrow::Cow,
    collections::VecDeque,
    fs,
    num::NonZeroUsize,
    ops::Range,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError, SyncSender},
    },
    thread,
    time::Duration,
};

use anyhow::{Context, Result};
use half::f16;

pub(crate) use super::control_token::Selection;
use super::{
    Compiled, InitialChoice, Review, Spec, TokenPolicy, UncertainOpening, check_cancel,
    compile::Generated,
};
use crate::execution::{
    Device, SessionOptions,
    compact_decoder::{self, cached_step::Bank, prompt},
    direct_ane,
    temporal_attention::{self, Grouping},
};

const TEMPORAL_ALIGNMENT: usize = 64;
const RETENTION_FRACTIONS: [(usize, usize); 5] = [(1, 5), (1, 4), (1, 3), (9, 20), (1, 2)];
const CACHE_CAPACITY: usize = 64;
const CONTINUATION_TIE_GAP: f16 = f16::from_f32_const(0.10);

#[derive(Clone, Copy, PartialEq, Eq)]
enum SequenceMode {
    Ane,
    CpuControl,
    CpuReview,
}

pub(crate) struct Worker {
    send: SyncSender<Request>,
    busy: Arc<AtomicBool>,
    select: bool,
}

struct Request {
    features: Arc<Vec<f32>>,
    prefix: Vec<i64>,
    select: bool,
    limit: usize,
    minimum_completion: usize,
    cancel: Arc<AtomicBool>,
    reply: mpsc::Sender<Reply>,
}

enum Reply {
    Generated(Generated),
    Uncertain,
    Unavailable,
}

pub(crate) enum Outcome {
    Tokens(Generated),
    Review {
        candidate: Generated,
        features: Vec<f32>,
    },
    Uncertain(Vec<f32>),
    Fallback(Vec<f32>),
}

/// A much shorter retry with the same opening may have ended prematurely.
/// This check is independent of the decoded language and token inventory.
pub(crate) fn prefer_complete_candidate(candidate: &[u32], retry: &[u32]) -> bool {
    if retry.is_empty() || retry.len() >= candidate.len() - candidate.len() / 4 {
        return false;
    }
    let shared_prefix = candidate
        .iter()
        .zip(retry)
        .take_while(|(left, right)| left == right)
        .count();
    shared_prefix >= retry.len().div_ceil(2)
}

#[derive(Clone)]
pub(crate) struct Contract {
    pub hidden: &'static str,
    pub token: &'static str,
    pub logits: &'static str,
    pub hidden_channels: usize,
    pub growing: Vec<BankNames>,
    pub cross: Vec<BankNames>,
    pub eos: i32,
    pub first: Vec<Range<usize>>,
    pub next: Vec<Range<usize>>,
    pub selection: Option<Selection>,
    pub token_classes: Option<Arc<TokenClasses>>,
}

pub(crate) struct TokenClasses {
    pub equivalent: Vec<u32>,
    pub lexical: Vec<bool>,
}

pub(crate) fn verified_enabled(cpu_only: bool) -> bool {
    !cpu_only
        && (!cfg!(feature = "coreml-cpu-control")
            || std::env::var_os("ONNX_PACKED_COMPILED_DEVICE_BLOCK")
                .is_none_or(|setting| setting != "0"))
}

pub(crate) fn experimental_opening_guard() -> bool {
    cfg!(feature = "coreml-cpu-control")
        && std::env::var_os("ONNX_PACKED_CHECK_INITIAL_CHOICE")
            .is_some_and(|setting| setting == "1")
}

impl Worker {
    pub(crate) fn for_execution(
        options: &SessionOptions,
        encoder: PathBuf,
        decoder: PathBuf,
        contract: Contract,
    ) -> Result<Option<Self>> {
        let cpu_only = options.coreml_cpu_only_control()?;
        let native_cpu_reference = cfg!(feature = "coreml-cpu-control")
            && cpu_only
            && std::env::var_os("ONNX_PACKED_NATIVE_CPU_REFERENCE")
                .is_some_and(|value| value == "1");
        if options.device != Device::Ane || (cpu_only && !native_cpu_reference) {
            return Ok(None);
        }
        let select = cfg!(feature = "coreml-cpu-control")
            && contract.selection.is_some()
            && std::env::var_os("ONNX_PACKED_NATIVE_AUTO").is_some_and(|value| value == "1");
        let synchronous = cfg!(feature = "coreml-cpu-control")
            && std::env::var_os("ONNX_PACKED_SYNCHRONOUS_COMPILE")
                .is_some_and(|value| value == "1");
        let mode = if native_cpu_reference {
            SequenceMode::CpuControl
        } else {
            SequenceMode::Ane
        };
        Self::spawn(encoder, decoder, contract, mode, select, synchronous)
    }

    pub(crate) fn for_cpu_review(
        encoder: PathBuf,
        decoder: PathBuf,
        contract: Contract,
    ) -> Result<Option<Self>> {
        Self::spawn(
            encoder,
            decoder,
            contract,
            SequenceMode::CpuReview,
            false,
            false,
        )
    }

    fn spawn(
        encoder: PathBuf,
        decoder: PathBuf,
        contract: Contract,
        mode: SequenceMode,
        select: bool,
        synchronous: bool,
    ) -> Result<Option<Self>> {
        let busy = Arc::new(AtomicBool::new(false));
        let worker_busy = Arc::clone(&busy);
        let (send, receive) = mpsc::sync_channel::<Request>(1);
        // Native handles stay on one worker. The adapter remains movable across
        // the plugin's request threads without moving any runtime handles.
        let worker_name = if mode == SequenceMode::CpuReview {
            "onnx-cpu-review-sequence"
        } else {
            "onnx-native-sequence"
        };
        match thread::Builder::new()
            .name(worker_name.into())
            .spawn(move || {
                let mut compiler = None;
                while let Ok(request) = receive.recv() {
                    let deferred = !synchronous && compiler.is_none();
                    if deferred {
                        if mode == SequenceMode::CpuReview {
                            tracing::trace!("packed CPU review source preparation started");
                        } else {
                            tracing::trace!("native sequence source preparation started");
                        }
                        let _ = request.reply.send(Reply::Unavailable);
                    }
                    let result = if request.cancel.load(Ordering::Relaxed) {
                        Reply::Unavailable
                    } else {
                        let compiler = compiler.get_or_insert_with(|| {
                            match Compiler::new(&encoder, &decoder, &contract, select, mode) {
                                Ok(compiler) => Some(compiler),
                                Err(error) => {
                                    tracing::debug!(%error, "native sequence unavailable");
                                    None
                                }
                            }
                        });
                        compiler.as_mut().map_or(Reply::Unavailable, |compiler| {
                            match compiler.run(&request, &contract, synchronous, deferred) {
                                Ok(Some(tokens)) => Reply::Generated(tokens),
                                Ok(None) => Reply::Unavailable,
                                Err(error) if error.is::<UncertainOpening>() => Reply::Uncertain,
                                Err(error) => {
                                    tracing::debug!(%error, "native sequence using original graph");
                                    Reply::Unavailable
                                }
                            }
                        })
                    };
                    drop(request.features);
                    worker_busy.store(false, Ordering::Release);
                    let _ = request.reply.send(result);
                }
            }) {
            Ok(_) => Ok(Some(Self { send, busy, select })),
            Err(error) => {
                tracing::debug!(%error, "native sequence worker unavailable");
                Ok(None)
            }
        }
    }

    pub(crate) fn supports_selection(&self) -> bool {
        self.select
    }

    pub(crate) fn run(
        &self,
        features: Vec<f32>,
        prefix: &[i64],
        select: bool,
        limit: usize,
        minimum_completion: usize,
        cancel: &AtomicBool,
    ) -> Result<Outcome> {
        check_cancel(cancel)?;
        if (select && !self.select)
            || self
                .busy
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
        {
            return Ok(Outcome::Fallback(features));
        }
        let features = Arc::new(features);
        let worker_cancel = Arc::new(AtomicBool::new(false));
        let (reply, receive) = mpsc::channel();
        if self
            .send
            .try_send(Request {
                features: Arc::clone(&features),
                prefix: prefix.to_vec(),
                select,
                limit,
                minimum_completion,
                cancel: Arc::clone(&worker_cancel),
                reply,
            })
            .is_ok()
        {
            loop {
                if cancel.load(Ordering::Relaxed) {
                    worker_cancel.store(true, Ordering::Relaxed);
                    check_cancel(cancel)?;
                }
                match receive.recv_timeout(Duration::from_millis(20)) {
                    Ok(Reply::Generated(candidate)) if candidate.review != Review::None => {
                        return Ok(Outcome::Review {
                            candidate,
                            features: Arc::unwrap_or_clone(features),
                        });
                    }
                    Ok(Reply::Generated(tokens)) => return Ok(Outcome::Tokens(tokens)),
                    Ok(Reply::Uncertain) => {
                        return Ok(Outcome::Uncertain(Arc::unwrap_or_clone(features)));
                    }
                    Err(RecvTimeoutError::Timeout) => continue,
                    Ok(Reply::Unavailable) | Err(RecvTimeoutError::Disconnected) => break,
                }
            }
        } else {
            self.busy.store(false, Ordering::Release);
        }
        check_cancel(cancel)?;
        Ok(Outcome::Fallback(Arc::unwrap_or_clone(features)))
    }
}

pub(crate) type BankNames = ((String, String), (String, String));

struct Compiler {
    programs: VecDeque<(ProfileKey, Option<Profile>)>,
    backend: direct_ane::Backend,
    encoder: Vec<u8>,
    weighted: Vec<u8>,
    manifest: temporal_attention::Manifest,
    widths: Vec<usize>,
    positions: temporal_attention::PositionalSums,
    positional_geometry: temporal_attention::GeometryCache,
    scratch: tempfile::TempDir,
    score_trace: bool,
    recheck_projection: bool,
    full_norm: bool,
    opening_guard: bool,
    cpu_review: bool,
    continuation_tie_check: bool,
    exit_early_on_tie: bool,
    keep_complete_candidate: bool,
    wider_context: bool,
    grouping: Grouping,
    runtime_prefix: bool,
    select: bool,
    verified: bool,
}

#[derive(PartialEq, Eq)]
struct ProfileKey {
    width: usize,
    prefix: ProfilePrefix,
    verification_steps: Option<NonZeroUsize>,
}

#[derive(PartialEq, Eq)]
enum ProfilePrefix {
    Fixed(Vec<i64>),
    Runtime { len: usize, select: bool },
}

impl ProfilePrefix {
    fn for_request(tokens: &[i64], runtime: bool, select: bool) -> Self {
        if runtime || select {
            Self::Runtime {
                len: tokens.len(),
                select,
            }
        } else {
            Self::Fixed(tokens.to_vec())
        }
    }

    fn selects(&self) -> bool {
        matches!(self, Self::Runtime { select: true, .. })
    }
}

struct Profile {
    compiled: Compiled,
    first: Vec<i32>,
    next: Vec<i32>,
    _scratch: tempfile::TempDir,
}

impl Compiler {
    fn new(
        encoder: &Path,
        decoder: &Path,
        contract: &Contract,
        select: bool,
        mode: SequenceMode,
    ) -> Result<Self> {
        let encoder = fs::read(encoder).context("read original encoder for native lowering")?;
        let decoder = fs::read(decoder).context("read original decoder for native lowering")?;
        let manifest = temporal_attention::inspect(&encoder)?
            .context("encoder cannot group a uniform temporal suffix")?;
        let cpu_only = mode != SequenceMode::Ane;
        let cpu_review = mode == SequenceMode::CpuReview;
        let experimental = cfg!(feature = "coreml-cpu-control") && !cpu_review;
        let verified = verified_enabled(cpu_only);
        let minimum_width = if verified {
            manifest.original_rows.div_ceil(3)
        } else {
            0
        };
        let mut widths = temporal_widths(
            manifest.original_rows,
            manifest.conservative_halo,
            minimum_width,
        );
        let compact_verified_width = verified
            .then(|| verified_compact_width(manifest.original_rows, manifest.conservative_halo))
            .flatten()
            .filter(|width| widths.first().is_some_and(|ordinary| width < ordinary));
        if let Some(width) = compact_verified_width {
            widths.insert(0, width);
        }
        anyhow::ensure!(!widths.is_empty(), "encoder has no supported compact shape");
        let grouping = if let Some(width) = compact_verified_width {
            Grouping::WardThrough(width)
        } else if experimental
            && std::env::var_os("ONNX_PACKED_BALANCE_TAIL_VARIATION")
                .is_some_and(|value| value == "0")
        {
            Grouping::EqualRows
        } else {
            Grouping::Variation
        };
        let mut positions = temporal_attention::PositionalSums::from_onnx(&encoder, &manifest)?;
        if let Some(width) = compact_verified_width {
            positions.precompute_ward(width, manifest.conservative_halo);
        }
        let pairs = contract
            .cross
            .iter()
            .map(|(key, value)| (key.0.as_str(), value.0.as_str()))
            .collect::<Vec<_>>();
        let weighted = compact_decoder::prepare(&decoder, contract.hidden, &pairs)?
            .context("decoder cannot weight grouped cross-attention rows")?;
        Ok(Self {
            programs: VecDeque::new(),
            backend: if cpu_only {
                direct_ane::Backend::bundled().with_cpu_export()
            } else {
                direct_ane::Backend::bundled()
            },
            encoder,
            weighted,
            manifest,
            widths,
            positions,
            positional_geometry: temporal_attention::GeometryCache::default(),
            scratch: tempfile::Builder::new()
                .prefix("onnx-sequence-")
                .tempdir()?,
            score_trace: experimental
                && std::env::var_os("ONNX_PACKED_SCORE_TRACE").is_some_and(|value| value == "1"),
            recheck_projection: cpu_review
                || (experimental
                    && std::env::var_os("ONNX_PACKED_RECHECK_PROJECTION")
                        .is_some_and(|value| value == "1")),
            full_norm: cpu_review
                || (experimental
                    && std::env::var_os("ONNX_PACKED_FULL_NORM").is_some_and(|value| value == "1")),
            opening_guard: cpu_review || experimental_opening_guard(),
            cpu_review,
            continuation_tie_check: experimental
                && std::env::var_os("ONNX_PACKED_CONTINUATION_GAP_CHECK")
                    .is_some_and(|value| value == "1"),
            exit_early_on_tie: experimental
                && std::env::var_os("ONNX_PACKED_EXIT_EARLY_ON_TIE")
                    .is_some_and(|value| value == "1"),
            keep_complete_candidate: experimental
                && std::env::var_os("ONNX_PACKED_REVIEW_TIES").is_some_and(|value| value == "1"),
            wider_context: experimental
                && std::env::var_os("ONNX_PACKED_MORE_CONTEXT").is_some_and(|value| value == "1"),
            grouping,
            runtime_prefix: experimental
                && std::env::var_os("ONNX_PACKED_DYNAMIC_PREFIX").is_some_and(|value| value == "1"),
            select,
            verified,
        })
    }

    fn run(
        &mut self,
        request: &Request,
        contract: &Contract,
        synchronous: bool,
        deferred: bool,
    ) -> Result<Option<Generated>> {
        let Some((width, prepared)) = self.positions.prepare_bucket(
            &self.manifest,
            &request.features,
            &self.widths,
            self.wider_context,
            self.grouping,
            &mut self.positional_geometry,
        ) else {
            return Ok(None);
        };
        let key = ProfileKey {
            width,
            prefix: ProfilePrefix::for_request(
                &request.prefix,
                self.runtime_prefix,
                request.select,
            ),
            verification_steps: self.verified.then(|| {
                let compact =
                    matches!(self.grouping, Grouping::WardThrough(limit) if width <= limit);
                verification_steps(
                    self.manifest.original_rows,
                    width,
                    prepared.active_rows,
                    compact,
                )
            }),
        };
        let cached = self
            .programs
            .iter()
            .position(|(existing, _)| *existing == key);
        if let Some(entry) = cached.and_then(|index| self.programs.remove(index)) {
            self.programs.push_back(entry);
        } else {
            check_cancel(&request.cancel)?;
            if !synchronous && !deferred {
                if self.cpu_review {
                    tracing::trace!(width, "packed CPU review profile preparation started");
                } else {
                    tracing::trace!(
                        width,
                        verification_steps = key.verification_steps.map(NonZeroUsize::get),
                        "native sequence profile preparation started"
                    );
                }
                let _ = request.reply.send(Reply::Unavailable);
            }
            let profile = match self.compile(&key, contract) {
                Ok(profile) => {
                    if self.cpu_review {
                        tracing::trace!(width, "packed CPU review profile ready");
                    } else {
                        tracing::trace!(
                            width,
                            verification_steps = key.verification_steps.map(NonZeroUsize::get),
                            "native sequence profile ready"
                        );
                    }
                    Some(profile)
                }
                Err(error) => {
                    tracing::debug!(%error, width, "native sequence compilation failed");
                    None
                }
            };
            let extra_profile = usize::from(matches!(self.grouping, Grouping::WardThrough(_)));
            let capacity = (self.widths.len() + extra_profile) * (1 + usize::from(self.select));
            if self.programs.len() == capacity {
                self.programs.pop_front();
            }
            self.programs.push_back((key, profile));
            if !synchronous {
                return Ok(None);
            }
        }
        let Some((_, Some(profile))) = self.programs.back_mut() else {
            return Ok(None);
        };
        let policy = TokenPolicy {
            allowed_at_start: &profile.first,
            allowed: &profile.next,
            eos: contract.eos,
            limit: request.limit,
        };
        let guarded_device = profile.compiled.has_verified();
        let compact = matches!(self.grouping, Grouping::WardThrough(limit) if width <= limit);
        let initial = contract
            .token_classes
            .as_ref()
            .filter(|_| guarded_device || self.opening_guard)
            .map(|classes| InitialChoice {
                classes: &classes.equivalent,
                // A close competitor has at least 1/1.35 of the leading token's
                // softmax probability under the same vocabulary mask.
                minimum_gap: 1.35f32.ln(),
                // Check whether the chosen continuation has at least four
                // times the score mass of its strongest alternative.
                continuation_gap: 4.0f32.ln(),
                late_tie_gap: (guarded_device || self.continuation_tie_check)
                    .then(|| CONTINUATION_TIE_GAP.to_f32()),
                compact_lexical: (guarded_device && compact).then_some(classes.lexical.as_slice()),
                keep_complete_candidate: guarded_device || self.keep_complete_candidate,
            });
        let mut tokens = profile.compiled.run(
            &prepared,
            &request.prefix,
            request.select,
            &policy,
            &request.cancel,
            initial.as_ref(),
        )?;
        if tokens.review == Review::None
            && let (Some(alternative), Some(first), Some(guard)) = (
                tokens.opening_alternative,
                tokens.tokens.first(),
                initial.as_ref(),
            )
            && let Some(lexical) = guard.compact_lexical
            && lexical.get(*first as usize) == Some(&true)
            && lexical.get(alternative as usize) == Some(&true)
            && let Some(context) = self.positions.prepare_retry(
                &self.manifest,
                &request.features,
                width,
                prepared.active_rows,
                width,
                self.grouping,
            )
        {
            match profile.compiled.run(
                &context,
                &request.prefix,
                request.select,
                &policy,
                &request.cancel,
                initial.as_ref(),
            ) {
                Ok(retry)
                    if retry.selected == tokens.selected
                        && retry.review == Review::None
                        && retry.opening_alternative.is_none()
                        && retry.tokens.len() >= tokens.tokens.len() - tokens.tokens.len() / 4
                        && retry
                            .tokens
                            .first()
                            .and_then(|id| guard.classes.get(*id as usize))
                            .zip(guard.classes.get(alternative as usize))
                            .is_some_and(|(chosen, expected)| chosen == expected) =>
                {
                    tracing::trace!(
                        width,
                        retained = context.active_rows,
                        alternative,
                        "native opening alternative confirmed with additional context"
                    );
                    tokens = retry;
                }
                Ok(_) => {}
                Err(error) => {
                    check_cancel(&request.cancel)?;
                    tracing::debug!(%error, width, "native opening context unavailable");
                }
            }
        }
        if tokens.review == Review::Context {
            let extra = width.div_ceil(4).next_multiple_of(TEMPORAL_ALIGNMENT);
            let mut retained = prepared.active_rows;
            let mut previous_retry: Option<Generated> = None;
            for extra in [extra, extra.saturating_mul(2)] {
                let Some(context) = self
                    .positions
                    .prepare_retry(
                        &self.manifest,
                        &request.features,
                        width,
                        prepared.active_rows,
                        extra,
                        self.grouping,
                    )
                    .filter(|context| context.active_rows > retained)
                else {
                    break;
                };
                retained = context.active_rows;
                match profile.compiled.run(
                    &context,
                    &request.prefix,
                    request.select,
                    &policy,
                    &request.cancel,
                    initial.as_ref(),
                ) {
                    Ok(mut retry) => {
                        // Require agreement in distinct contexts after the
                        // hard tie clears from both decoded sequences.
                        let confirmed = retry.review != Review::Context
                            && previous_retry.as_ref().is_some_and(|previous| {
                                previous.tokens == retry.tokens
                                    && previous.selected == retry.selected
                            });
                        if confirmed {
                            tracing::trace!(
                                width,
                                retained,
                                confirmed,
                                "native sequence resolved review with additional context"
                            );
                            retry.review = Review::None;
                            tokens = retry;
                            break;
                        }
                        previous_retry = (retry.review != Review::Context).then_some(retry);
                    }
                    Err(error) => {
                        check_cancel(&request.cancel)?;
                        tracing::debug!(%error, width, "native sequence additional context unavailable");
                        break;
                    }
                }
            }
        }
        if guarded_device
            && tokens.review == Review::None
            && tokens.tokens.len() < request.minimum_completion
        {
            tracing::trace!(
                width,
                generated = tokens.tokens.len(),
                minimum = request.minimum_completion,
                "native sequence returned a sparse completion"
            );
            tokens.review = Review::Completion;
        }
        if self.cpu_review {
            tracing::trace!(width, "packed CPU review candidate completed");
        } else if tokens.review != Review::None {
            tracing::trace!(width, "native transcript awaiting comparison");
        } else {
            tracing::trace!(width, selected = ?tokens.selected, "native sequence completed");
        }
        Ok(Some(tokens))
    }

    fn compile(&self, key: &ProfileKey, contract: &Contract) -> Result<Profile> {
        let encoder = temporal_attention::prepare_for_ane(&self.encoder, key.width)?
            .context("encoder rejected the selected temporal width")?;
        let growing = banks(&contract.growing);
        let cross = banks(&contract.cross);
        let scratch = tempfile::Builder::new()
            .prefix("profile-")
            .tempdir_in(self.scratch.path())?;
        let (prefix, runtime_prefix) = match &key.prefix {
            ProfilePrefix::Fixed(tokens) => (Cow::Borrowed(tokens.as_slice()), false),
            // Only the shape is compiled for a runtime prefix. The request supplies the rows.
            ProfilePrefix::Runtime { len, .. } => (Cow::Owned(vec![0; *len]), true),
        };
        let compiled = Compiled::new(
            &self.backend,
            Spec {
                encoder,
                weighted_decoder: &self.weighted,
                prefix: prompt::Prefix {
                    hidden: contract.hidden,
                    token_input: contract.token,
                    logits: contract.logits,
                    hidden_shape: [1, key.width, contract.hidden_channels],
                    tokens: &prefix,
                },
                self_attention: &growing,
                cross_attention: &cross,
                capacity: CACHE_CAPACITY,
                score_trace: self.score_trace || contract.token_classes.is_some(),
                recheck_projection: self.recheck_projection,
                full_norm: self.full_norm,
                stop_gap: (self.continuation_tie_check
                    && self.exit_early_on_tie
                    && !self.keep_complete_candidate
                    && contract.token_classes.is_some())
                .then_some(CONTINUATION_TIE_GAP),
                runtime_prefix,
                selection: contract.selection.as_ref().filter(|_| key.prefix.selects()),
                verified_policy: key
                    .verification_steps
                    .map(|steps| (contract.next.as_slice(), contract.eos, steps)),
                branch_scores: contract.token_classes.is_some()
                    && matches!(self.grouping, Grouping::WardThrough(limit) if key.width <= limit),
            },
            scratch.path(),
        )?;
        let first = mask(&contract.first, compiled.vocabulary);
        let next = mask(&contract.next, compiled.vocabulary);
        Ok(Profile {
            compiled,
            first,
            next,
            _scratch: scratch,
        })
    }
}

fn temporal_widths(original: usize, halo: usize, minimum: usize) -> Vec<usize> {
    let mut widths: Vec<_> = RETENTION_FRACTIONS
        .iter()
        .filter_map(|&(keep, total)| {
            let rows = original.checked_mul(keep)?.div_ceil(total);
            let width = rows
                .div_ceil(TEMPORAL_ALIGNMENT)
                .checked_mul(TEMPORAL_ALIGNMENT)?;
            (minimum <= width && width < original && width > halo.saturating_mul(2))
                .then_some(width)
        })
        .collect();
    widths.dedup();
    widths
}

fn verified_compact_width(original: usize, halo: usize) -> Option<usize> {
    let alignment = TEMPORAL_ALIGNMENT / 2;
    let width = original
        .checked_mul(5)?
        .div_ceil(16)
        .div_ceil(alignment)
        .checked_mul(alignment)?;
    (width < original && width > halo.saturating_mul(2)).then_some(width)
}

fn verification_steps(original: usize, width: usize, active: usize, compact: bool) -> NonZeroUsize {
    // The narrowest encoder profile covers both short requests and requests
    // that benefit from spending one extra draft step per block.
    let steps = if compact {
        if active <= width / 3 { 10 } else { 11 }
    } else if width.saturating_mul(5) >= original.saturating_mul(2) {
        16
    } else {
        12
    };
    NonZeroUsize::new(steps).expect("nonzero verification length")
}

fn banks(pairs: &[BankNames]) -> Vec<(Bank<'_>, Bank<'_>)> {
    pairs
        .iter()
        .map(|(key, value)| {
            (
                Bank {
                    input: &key.0,
                    output: &key.1,
                },
                Bank {
                    input: &value.0,
                    output: &value.1,
                },
            )
        })
        .collect()
}

pub(super) fn mask(ranges: &[Range<usize>], length: usize) -> Vec<i32> {
    let mut mask = vec![0; length];
    for range in ranges {
        mask[range.start.min(length)..range.end.min(length)].fill(1);
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_must_end_early_after_a_shared_opening() {
        let complete = [1, 2, 3, 4, 5, 6, 7, 8];
        assert!(prefer_complete_candidate(&complete, &[1, 2, 3, 9]));
        assert!(!prefer_complete_candidate(&complete, &[1, 2, 3, 4, 5, 6]));
        assert!(!prefer_complete_candidate(&complete, &[9, 2, 3, 4]));
        assert!(!prefer_complete_candidate(&complete, &[]));
    }

    #[test]
    fn retention_shapes_are_derived_from_source_extent() {
        assert_eq!(temporal_widths(1500, 4, 0), [320, 384, 512, 704, 768]);
        assert_eq!(temporal_widths(960, 4, 0), [192, 256, 320, 448, 512]);
        assert_eq!(temporal_widths(160, 40, 0), [128]);
        assert!(temporal_widths(64, 2, 0).is_empty());
        assert_eq!(
            temporal_widths(1500, 4, 1500usize.div_ceil(3)),
            [512, 704, 768]
        );
        assert_eq!(
            temporal_widths(960, 4, 960usize.div_ceil(3)),
            [320, 448, 512]
        );
        assert_eq!(verified_compact_width(1500, 4), Some(480));
        assert_eq!(verification_steps(1500, 480, 160, true).get(), 10);
        assert_eq!(verification_steps(1500, 480, 161, true).get(), 11);
        assert_eq!(verification_steps(1500, 512, 450, false).get(), 12);
        assert_eq!(verification_steps(1500, 704, 656, false).get(), 16);
    }

    #[test]
    fn automatic_selection_keeps_explicit_prefixes_independent() {
        let explicit = ProfilePrefix::for_request(&[0, 1, 2], false, false);
        let explicit_other = ProfilePrefix::for_request(&[0, 8, 2], false, false);
        let runtime = ProfilePrefix::for_request(&[0, 1, 2], true, false);
        let automatic = ProfilePrefix::for_request(&[0, 1, 2], false, true);
        let automatic_other = ProfilePrefix::for_request(&[0, 8, 2], false, true);
        assert!(explicit != explicit_other);
        assert!(explicit != runtime && runtime != automatic);
        assert!(automatic == automatic_other);
        assert!(automatic.selects() && !explicit.selects() && !runtime.selects());
    }

    #[test]
    fn warming_profiles_return_fallback_without_queueing_more_work() -> Result<()> {
        let (send, jobs) = mpsc::sync_channel::<Request>(1);
        let busy = Arc::new(AtomicBool::new(false));
        let worker = Worker {
            send,
            busy: Arc::clone(&busy),
            select: false,
        };
        let (resume, wait) = mpsc::channel();
        let (ready, prepared) = mpsc::channel();
        let task = thread::spawn(move || {
            let cold = jobs.recv().unwrap();
            cold.reply.send(Reply::Unavailable).unwrap();
            wait.recv().unwrap();
            assert!(matches!(jobs.try_recv(), Err(mpsc::TryRecvError::Empty)));
            busy.store(false, Ordering::Release);
            ready.send(()).unwrap();
            let warm = jobs.recv().unwrap();
            warm.reply
                .send(Reply::Generated(Generated {
                    tokens: vec![5],
                    selected: None,
                    review: Review::None,
                    opening_alternative: None,
                }))
                .unwrap();
        });
        let cancel = AtomicBool::new(false);
        let first = worker.run(vec![1.0], &[0], false, 1, 0, &cancel)?;
        assert!(matches!(first, Outcome::Fallback(values) if values == [1.0]));
        let during = worker.run(vec![2.0], &[0], false, 1, 0, &cancel)?;
        assert!(matches!(during, Outcome::Fallback(values) if values == [2.0]));
        resume.send(())?;
        prepared.recv()?;
        let warm = worker.run(vec![3.0], &[0], false, 1, 0, &cancel)?;
        assert!(matches!(warm, Outcome::Tokens(result) if result.tokens == [5]));
        task.join().expect("mock native worker failed");
        Ok(())
    }
}
