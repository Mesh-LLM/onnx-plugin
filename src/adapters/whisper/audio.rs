//! Bounded WAV decoding and Whisper's 16 kHz log-Mel frontend.

use anyhow::{Result, bail};
use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};
use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};

pub(super) const SAMPLE_RATE: usize = 16_000;
pub(super) const SAMPLES: usize = SAMPLE_RATE * 30;
const FFT_SIZE: usize = 400;
const HOP: usize = 160;
const FRAME_TILE: usize = 64;
const MAX_FRONTEND_WORKERS: usize = 4;
const MEL_MIN: f32 = 1e-10;
pub(super) const FRAMES: usize = SAMPLES / HOP;
pub(super) const MELS: usize = 80;

pub(super) fn decode_wav(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("expected a RIFF/WAVE audio upload");
    }
    let declared = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
    if declared.checked_add(8) != Some(bytes.len()) {
        bail!("invalid WAV RIFF length");
    }
    let mut position = 12usize;
    let mut format = None;
    let mut samples = None;
    while position < bytes.len() {
        if bytes.len() - position < 8 {
            bail!("truncated WAV chunk header");
        }
        let length = u32::from_le_bytes(bytes[position + 4..position + 8].try_into()?) as usize;
        let start = position + 8;
        let end = start
            .checked_add(length)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| anyhow::anyhow!("truncated WAV chunk"))?;
        match &bytes[position..position + 4] {
            b"fmt " => {
                if format.is_some() || length < 16 {
                    bail!("invalid/duplicate WAV format chunk");
                }
                format = Some(&bytes[start..end]);
            }
            b"data" => {
                if samples.is_some() {
                    bail!("multiple WAV data chunks are unsupported");
                }
                samples = Some(&bytes[start..end]);
            }
            _ => {}
        }
        position = end
            .checked_add(length & 1)
            .ok_or_else(|| anyhow::anyhow!("invalid WAV chunk length"))?;
        if position > bytes.len() {
            bail!("missing WAV chunk padding");
        }
    }
    let format = format.ok_or_else(|| anyhow::anyhow!("WAV format chunk missing"))?;
    let samples = samples.ok_or_else(|| anyhow::anyhow!("WAV data chunk missing"))?;
    decode_samples(format, samples)
}

fn decode_samples(format: &[u8], data: &[u8]) -> Result<Vec<f32>> {
    let mut encoding = u16::from_le_bytes(format[..2].try_into()?);
    if encoding == 0xfffe {
        if format.len() < 40
            || u16::from_le_bytes(format[16..18].try_into()?) < 22
            || format[26..40] != [0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]
            || u16::from_le_bytes(format[18..20].try_into()?)
                != u16::from_le_bytes(format[14..16].try_into()?)
        {
            bail!("invalid extensible WAV subformat");
        }
        encoding = u16::from_le_bytes(format[24..26].try_into()?);
    }
    let channels = usize::from(u16::from_le_bytes(format[2..4].try_into()?));
    let rate = u32::from_le_bytes(format[4..8].try_into()?);
    let align = usize::from(u16::from_le_bytes(format[12..14].try_into()?));
    let bits = u16::from_le_bytes(format[14..16].try_into()?);
    let sample_bytes = match (encoding, bits) {
        (1, 16) => 2,
        (3, 32) => 4,
        _ => bail!("supported WAV encodings are PCM16 and IEEE float32"),
    };
    if rate != SAMPLE_RATE as u32
        || !(1..=2).contains(&channels)
        || align != channels * sample_bytes
    {
        bail!("WAV must use 16000 Hz, one or two channels, and valid block alignment");
    }
    if data.is_empty() || !data.len().is_multiple_of(align) || data.len() / align > SAMPLES {
        bail!("WAV must contain complete frames and at most 30 seconds of audio");
    }
    data.chunks_exact(align)
        .map(|frame| {
            let mut sum = 0.0;
            for channel in frame.chunks_exact(sample_bytes) {
                let value = if encoding == 1 {
                    f32::from(i16::from_le_bytes(channel.try_into()?)) / 32768.0
                } else {
                    f32::from_le_bytes(channel.try_into()?)
                };
                if !value.is_finite() {
                    bail!("WAV contains nonfinite audio samples");
                }
                sum += value.clamp(-1.0, 1.0);
            }
            Ok(sum / channels as f32)
        })
        .collect()
}

#[derive(Clone, Copy, Default)]
struct Complex {
    re: f32,
    im: f32,
}

// Only immutable transform constants are shared. Samples, working buffers and
// outputs remain owned by each extraction, including concurrent requests.
enum FftPlan {
    Leaf,
    Split {
        radix: usize,
        inner: Box<FftPlan>,
        twiddles: Vec<Complex>,
    },
}

impl FftPlan {
    fn new(size: usize) -> Self {
        if size == 1 {
            return Self::Leaf;
        }
        let radix = if size.is_multiple_of(2) { 2 } else { 5 };
        let twiddles = (0..size)
            .flat_map(|k| {
                (0..radix).map(move |branch| {
                    let angle = -std::f32::consts::TAU * (branch * k) as f32 / size as f32;
                    Complex {
                        re: angle.cos(),
                        im: angle.sin(),
                    }
                })
            })
            .collect();
        Self::Split {
            radix,
            inner: Box::new(Self::new(size / radix)),
            twiddles,
        }
    }

    fn scratch_len(&self) -> usize {
        match self {
            Self::Leaf => 0,
            Self::Split {
                radix,
                inner,
                twiddles,
            } => twiddles.len() / radix + inner.scratch_len(),
        }
    }
}

// Every child writes its complete transform into the first n scratch elements.
// The requested output can be a prefix because the final bins are independent.
// Children run sequentially and reuse the rest of the scratch space.
fn fft_into(
    input: &[Complex],
    stride: usize,
    plan: &FftPlan,
    output: &mut [Complex],
    scratch: &mut [Complex],
) {
    let FftPlan::Split {
        radix,
        inner: inner_plan,
        twiddles,
    } = plan
    else {
        output[0] = input[0];
        return;
    };
    let radix = *radix;
    let size = twiddles.len() / radix;
    let inner = size / radix;
    let (branches, child_scratch) = scratch.split_at_mut(size);
    for branch in 0..radix {
        fft_into(
            &input[branch * stride..],
            stride * radix,
            inner_plan,
            &mut branches[branch * inner..(branch + 1) * inner],
            child_scratch,
        );
    }
    if radix == 2 {
        combine_fft::<2>(branches, twiddles, output, inner);
    } else {
        debug_assert_eq!(radix, 5);
        combine_fft::<5>(branches, twiddles, output, inner);
    }
}

fn combine_fft<const RADIX: usize>(
    branches: &[Complex],
    twiddles: &[Complex],
    output: &mut [Complex],
    inner: usize,
) {
    let inputs: [&[Complex]; RADIX] =
        std::array::from_fn(|branch| &branches[branch * inner..(branch + 1) * inner]);
    let weights = twiddles.as_chunks::<RADIX>().0;
    for (bins, rows) in output.chunks_mut(inner).zip(weights.chunks_exact(inner)) {
        for (offset, (destination, weights)) in bins.iter_mut().zip(rows).enumerate() {
            let mut sum = Complex::default();
            for (input, twiddle) in inputs.iter().zip(weights) {
                let value = input[offset];
                sum.re += value.re * twiddle.re - value.im * twiddle.im;
                sum.im += value.re * twiddle.im + value.im * twiddle.re;
            }
            *destination = sum;
        }
    }
}

#[cfg(test)]
fn fft(input: &[Complex], plan: &FftPlan) -> Vec<Complex> {
    let FftPlan::Split {
        radix,
        inner: inner_plan,
        twiddles,
    } = plan
    else {
        return vec![input[0]];
    };
    let inner = input.len() / radix;
    let branches = (0..*radix)
        .map(|offset| {
            fft(
                &input
                    .iter()
                    .skip(offset)
                    .step_by(*radix)
                    .copied()
                    .collect::<Vec<_>>(),
                inner_plan,
            )
        })
        .collect::<Vec<_>>();
    (0..input.len())
        .map(|k| {
            let mut sum = Complex::default();
            for (branch, values) in branches.iter().enumerate() {
                let twiddle = twiddles[k * radix + branch];
                let value = values[k % inner];
                sum.re += value.re * twiddle.re - value.im * twiddle.im;
                sum.im += value.re * twiddle.im + value.im * twiddle.re;
            }
            sum
        })
        .collect()
}

fn hz_to_mel(hz: f32) -> f32 {
    if hz < 1000.0 {
        hz / (200.0 / 3.0)
    } else {
        15.0 + (hz / 1000.0).ln() / (6.4_f32.ln() / 27.0)
    }
}

fn mel_to_hz(mel: f32) -> f32 {
    if mel < 15.0 {
        mel * (200.0 / 3.0)
    } else {
        1000.0 * ((mel - 15.0) * (6.4_f32.ln() / 27.0)).exp()
    }
}

fn mel_filters() -> Vec<Vec<f32>> {
    let max_mel = hz_to_mel(SAMPLE_RATE as f32 / 2.0);
    let centers = (0..MELS + 2)
        .map(|index| mel_to_hz(index as f32 * max_mel / (MELS + 1) as f32))
        .collect::<Vec<_>>();
    (0..MELS)
        .map(|mel| {
            (0..=FFT_SIZE / 2)
                .map(|bin| {
                    let frequency = bin as f32 * SAMPLE_RATE as f32 / FFT_SIZE as f32;
                    let rising = (frequency - centers[mel]) / (centers[mel + 1] - centers[mel]);
                    let falling =
                        (centers[mel + 2] - frequency) / (centers[mel + 2] - centers[mel + 1]);
                    rising.min(falling).max(0.0) * 2.0 / (centers[mel + 2] - centers[mel])
                })
                .collect()
        })
        .collect()
}

struct MelFilter {
    weights: Vec<f32>,
    support: std::ops::Range<usize>,
}

impl MelFilter {
    fn new(weights: Vec<f32>) -> Self {
        let start = weights
            .iter()
            .position(|weight| *weight != 0.0)
            .unwrap_or(weights.len());
        let end = weights
            .iter()
            .rposition(|weight| *weight != 0.0)
            .map_or(start, |index| index + 1);
        Self {
            weights,
            support: start..end,
        }
    }

    fn energy(&self, power: &[f32], force_dense: bool) -> f32 {
        let range = if force_dense {
            0..self.weights.len()
        } else {
            self.support.clone()
        };
        // A nonfinite power requires the full dense range: even a zero-weight
        // bin can contribute NaN through 0 * Inf. Empty finite support is +0.
        if range.is_empty() {
            return 0.0;
        }
        self.weights[range.clone()]
            .iter()
            .zip(&power[range])
            .map(|(weight, power)| weight * power)
            .sum::<f32>()
    }
}

struct FrontendConstants {
    fft: FftPlan,
    filters: Vec<MelFilter>,
    hann: Vec<f32>,
}

fn frontend_constants() -> &'static FrontendConstants {
    static CONSTANTS: OnceLock<FrontendConstants> = OnceLock::new();
    CONSTANTS.get_or_init(|| FrontendConstants {
        fft: FftPlan::new(FFT_SIZE),
        filters: mel_filters().into_iter().map(MelFilter::new).collect(),
        hann: (0..FFT_SIZE)
            .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / FFT_SIZE as f32).cos())
            .collect(),
    })
}

pub(super) fn log_mel(samples: &[f32], cancel: &AtomicBool) -> Result<Vec<f32>> {
    log_mel_with_pool(samples, cancel, None)
}

pub(super) fn log_mel_with_threads(
    samples: &[f32],
    cancel: &AtomicBool,
    threads: usize,
) -> Result<Vec<f32>> {
    static POOLS: [OnceLock<Option<ThreadPool>>; MAX_FRONTEND_WORKERS - 1] =
        [const { OnceLock::new() }; MAX_FRONTEND_WORKERS - 1];
    if threads < 2 || samples.len() <= FRAME_TILE * HOP - FFT_SIZE / 2 {
        return log_mel(samples, cancel);
    }
    let available = std::thread::available_parallelism().map_or(1, |count| count.get());
    let workers = threads.min(available).min(MAX_FRONTEND_WORKERS);
    if workers < 2 {
        return log_mel(samples, cancel);
    }
    let pool = POOLS[workers - 2]
        .get_or_init(|| {
            ThreadPoolBuilder::new()
                .num_threads(workers)
                .thread_name(|index| format!("onnx-audio-{index}"))
                .build()
                .ok()
        })
        .as_ref();
    log_mel_with_pool(samples, cancel, pool)
}

fn log_mel_with_pool(
    samples: &[f32],
    cancel: &AtomicBool,
    pool: Option<&ThreadPool>,
) -> Result<Vec<f32>> {
    if samples.is_empty()
        || samples.len() > SAMPLES
        || samples.iter().any(|value| !value.is_finite())
    {
        bail!("audio must contain 1..480000 finite 16 kHz samples");
    }
    let mut padded = vec![0.0; SAMPLES];
    padded[..samples.len()].copy_from_slice(samples);
    let constants = frontend_constants();
    let half_window = FFT_SIZE / 2;
    // When the padding covers a half window, reflection at the right edge
    // can only reach padding. A frame starting past the input then has zero
    // power in every bin and contributes the clamped silence value.
    let active_frames = if SAMPLES - samples.len() >= half_window {
        (samples.len() + half_window).div_ceil(HOP).min(FRAMES)
    } else {
        FRAMES
    };
    let frame = |workspace: &mut FrameWorkspace, index| -> Result<[f32; MELS]> {
        if cancel.load(Ordering::Relaxed) {
            bail!("transcription cancelled");
        }
        Ok(workspace.extract(&padded, constants, index))
    };
    let silence = MEL_MIN.log10();
    if let Some(pool) = pool.filter(|_| active_frames > FRAME_TILE) {
        let mut frames = vec![[0.0; MELS]; active_frames];
        pool.install(|| {
            frames
                .par_chunks_mut(FRAME_TILE)
                .enumerate()
                .try_for_each_init(
                    || FrameWorkspace::new(&constants.fft),
                    |workspace, (tile, rows)| -> Result<()> {
                        for (offset, row) in rows.iter_mut().enumerate() {
                            *row = frame(workspace, tile * FRAME_TILE + offset)?;
                        }
                        Ok(())
                    },
                )
        })?;
        if cancel.load(Ordering::Relaxed) {
            bail!("transcription cancelled");
        }
        let floor = frames.iter().flatten().copied().fold(silence, f32::max) - 8.0;
        let mut output = vec![(silence.max(floor) + 4.0) / 4.0; MELS * FRAMES];
        for (mel, band) in output.as_chunks_mut::<FRAMES>().0.iter_mut().enumerate() {
            for (target, frame) in band.iter_mut().zip(&frames) {
                *target = (frame[mel].max(floor) + 4.0) / 4.0;
            }
        }
        return Ok(output);
    }
    let mut workspace = FrameWorkspace::new(&constants.fft);
    let mut output = vec![silence; MELS * FRAMES];
    for index in 0..active_frames {
        for (mel, value) in frame(&mut workspace, index)?.into_iter().enumerate() {
            output[mel * FRAMES + index] = value;
        }
    }
    if cancel.load(Ordering::Relaxed) {
        bail!("transcription cancelled");
    }
    let floor = output.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.0;
    for value in &mut output {
        *value = (value.max(floor) + 4.0) / 4.0;
    }
    Ok(output)
}

struct FrameWorkspace {
    window: [Complex; FFT_SIZE],
    spectrum: [Complex; FFT_SIZE / 2 + 1],
    scratch: Vec<Complex>,
    power: [f32; FFT_SIZE / 2 + 1],
}

impl FrameWorkspace {
    fn new(plan: &FftPlan) -> Self {
        Self {
            window: [Complex::default(); FFT_SIZE],
            spectrum: [Complex::default(); FFT_SIZE / 2 + 1],
            scratch: vec![Complex::default(); plan.scratch_len()],
            power: [0.0; FFT_SIZE / 2 + 1],
        }
    }

    fn extract(
        &mut self,
        padded: &[f32],
        constants: &FrontendConstants,
        frame: usize,
    ) -> [f32; MELS] {
        let half_window = FFT_SIZE / 2;
        let hann = &constants.hann;
        let center = frame * HOP;
        if let Some(start) = center.checked_sub(half_window)
            && let Some(samples) = padded.get(start..start + FFT_SIZE)
        {
            for ((value, &sample), &weight) in self.window.iter_mut().zip(samples).zip(hann) {
                *value = Complex {
                    re: sample * weight,
                    im: 0.0,
                };
            }
        } else {
            for (offset, value) in self.window.iter_mut().enumerate() {
                let position = center as isize + offset as isize - half_window as isize;
                let reflected = if position < 0 {
                    (-position) as usize
                } else if position >= SAMPLES as isize {
                    2 * SAMPLES - position as usize - 2
                } else {
                    position as usize
                };
                *value = Complex {
                    re: padded[reflected] * hann[offset],
                    im: 0.0,
                };
            }
        }
        fft_into(
            &self.window,
            1,
            &constants.fft,
            &mut self.spectrum,
            &mut self.scratch,
        );
        for (destination, value) in self.power.iter_mut().zip(&self.spectrum) {
            *destination = value.re * value.re + value.im * value.im;
        }
        let force_dense = self.power.iter().any(|value| !value.is_finite());
        std::array::from_fn(|mel| {
            constants.filters[mel]
                .energy(&self.power, force_dense)
                .max(MEL_MIN)
                .log10()
        })
    }
}

#[cfg(test)]
fn reference_cached_sparse_log_mel(samples: &[f32], cancel: &AtomicBool) -> Result<Vec<f32>> {
    if samples.is_empty()
        || samples.len() > SAMPLES
        || samples.iter().any(|value| !value.is_finite())
    {
        bail!("audio must contain 1..480000 finite 16 kHz samples");
    }
    let mut padded = vec![0.0; SAMPLES];
    padded[..samples.len()].copy_from_slice(samples);
    let constants = frontend_constants();
    let filters = &constants.filters;
    let hann = &constants.hann;
    let mut output = vec![0.0_f32; MELS * FRAMES];
    for frame in 0..FRAMES {
        if cancel.load(Ordering::Relaxed) {
            bail!("transcription cancelled");
        }
        let window = (0..FFT_SIZE)
            .map(|offset| {
                let position =
                    frame as isize * HOP as isize + offset as isize - (FFT_SIZE / 2) as isize;
                let reflected = if position < 0 {
                    (-position) as usize
                } else if position >= SAMPLES as isize {
                    2 * SAMPLES - position as usize - 2
                } else {
                    position as usize
                };
                Complex {
                    re: padded[reflected] * hann[offset],
                    im: 0.0,
                }
            })
            .collect::<Vec<_>>();
        let spectrum = fft(&window, &constants.fft);
        let power = spectrum[..=FFT_SIZE / 2]
            .iter()
            .map(|value| value.re * value.re + value.im * value.im)
            .collect::<Vec<_>>();
        let force_dense = power.iter().any(|value| !value.is_finite());
        for (mel, filter) in filters.iter().enumerate() {
            let value = filter.energy(&power, force_dense);
            output[mel * FRAMES + frame] = value.max(1e-10).log10();
        }
    }
    let floor = output.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.0;
    for value in &mut output {
        *value = (value.max(floor) + 4.0) / 4.0;
    }
    Ok(output)
}

#[cfg(test)]
fn reference_cached_dense_log_mel(samples: &[f32], cancel: &AtomicBool) -> Result<Vec<f32>> {
    if samples.is_empty()
        || samples.len() > SAMPLES
        || samples.iter().any(|value| !value.is_finite())
    {
        bail!("audio must contain 1..480000 finite 16 kHz samples");
    }
    let mut padded = vec![0.0; SAMPLES];
    padded[..samples.len()].copy_from_slice(samples);
    let constants = frontend_constants();
    let filters = &constants.filters;
    let hann = &constants.hann;
    let mut output = vec![0.0_f32; MELS * FRAMES];
    for frame in 0..FRAMES {
        if cancel.load(Ordering::Relaxed) {
            bail!("transcription cancelled");
        }
        let window = (0..FFT_SIZE)
            .map(|offset| {
                let position =
                    frame as isize * HOP as isize + offset as isize - (FFT_SIZE / 2) as isize;
                let reflected = if position < 0 {
                    (-position) as usize
                } else if position >= SAMPLES as isize {
                    2 * SAMPLES - position as usize - 2
                } else {
                    position as usize
                };
                Complex {
                    re: padded[reflected] * hann[offset],
                    im: 0.0,
                }
            })
            .collect::<Vec<_>>();
        let spectrum = fft(&window, &constants.fft);
        let power = spectrum[..=FFT_SIZE / 2]
            .iter()
            .map(|value| value.re * value.re + value.im * value.im)
            .collect::<Vec<_>>();
        for (mel, filter) in filters.iter().enumerate() {
            let value = filter
                .weights
                .iter()
                .zip(&power)
                .map(|(weight, power)| weight * power)
                .sum::<f32>();
            output[mel * FRAMES + frame] = value.max(1e-10).log10();
        }
    }
    let floor = output.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.0;
    for value in &mut output {
        *value = (value.max(floor) + 4.0) / 4.0;
    }
    Ok(output)
}

// Keep the original arithmetic and allocation path as an independent test oracle.
#[cfg(test)]
fn reference_fft(input: &[Complex]) -> Vec<Complex> {
    if input.len() == 1 {
        return vec![input[0]];
    }
    let radix = if input.len().is_multiple_of(2) { 2 } else { 5 };
    let inner = input.len() / radix;
    let branches = (0..radix)
        .map(|offset| {
            reference_fft(
                &input
                    .iter()
                    .skip(offset)
                    .step_by(radix)
                    .copied()
                    .collect::<Vec<_>>(),
            )
        })
        .collect::<Vec<_>>();
    (0..input.len())
        .map(|k| {
            let mut sum = Complex::default();
            for (branch, values) in branches.iter().enumerate() {
                let angle = -std::f32::consts::TAU * (branch * k) as f32 / input.len() as f32;
                let value = values[k % inner];
                sum.re += value.re * angle.cos() - value.im * angle.sin();
                sum.im += value.re * angle.sin() + value.im * angle.cos();
            }
            sum
        })
        .collect()
}

#[cfg(test)]
fn reference_log_mel(samples: &[f32], cancel: &AtomicBool) -> Result<Vec<f32>> {
    if samples.is_empty()
        || samples.len() > SAMPLES
        || samples.iter().any(|value| !value.is_finite())
    {
        bail!("audio must contain 1..480000 finite 16 kHz samples");
    }
    let mut padded = vec![0.0; SAMPLES];
    padded[..samples.len()].copy_from_slice(samples);
    let filters = mel_filters();
    let hann = (0..FFT_SIZE)
        .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / FFT_SIZE as f32).cos())
        .collect::<Vec<_>>();
    let mut output = vec![0.0_f32; MELS * FRAMES];
    for frame in 0..FRAMES {
        if cancel.load(Ordering::Relaxed) {
            bail!("transcription cancelled");
        }
        let window = (0..FFT_SIZE)
            .map(|offset| {
                let position =
                    frame as isize * HOP as isize + offset as isize - (FFT_SIZE / 2) as isize;
                let reflected = if position < 0 {
                    (-position) as usize
                } else if position >= SAMPLES as isize {
                    2 * SAMPLES - position as usize - 2
                } else {
                    position as usize
                };
                Complex {
                    re: padded[reflected] * hann[offset],
                    im: 0.0,
                }
            })
            .collect::<Vec<_>>();
        let spectrum = reference_fft(&window);
        let power = spectrum[..=FFT_SIZE / 2]
            .iter()
            .map(|value| value.re * value.re + value.im * value.im)
            .collect::<Vec<_>>();
        for (mel, filter) in filters.iter().enumerate() {
            let value = filter
                .iter()
                .zip(&power)
                .map(|(weight, power)| weight * power)
                .sum::<f32>();
            output[mel * FRAMES + frame] = value.max(1e-10).log10();
        }
    }
    let floor = output.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.0;
    for value in &mut output {
        *value = (value.max(floor) + 4.0) / 4.0;
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(data: &[i16], channels: u16) -> Vec<u8> {
        let mut bytes = b"RIFF".to_vec();
        bytes.extend((36 + data.len() as u32 * 2).to_le_bytes());
        bytes.extend(b"WAVEfmt ");
        bytes.extend(16_u32.to_le_bytes());
        bytes.extend(1_u16.to_le_bytes());
        bytes.extend(channels.to_le_bytes());
        bytes.extend(16000_u32.to_le_bytes());
        bytes.extend((32000_u32 * u32::from(channels)).to_le_bytes());
        bytes.extend((2 * channels).to_le_bytes());
        bytes.extend(16_u16.to_le_bytes());
        bytes.extend(b"data");
        bytes.extend((data.len() as u32 * 2).to_le_bytes());
        for sample in data {
            bytes.extend(sample.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn stereo_pcm_is_mixed_and_bad_headers_are_rejected() {
        let audio = decode_wav(&wav(&[32767, -32767, 16384, 16384], 2)).unwrap();
        assert_eq!(audio, [0.0, 0.5]);
        let mut truncated = wav(&[1, 2], 1);
        truncated.pop();
        assert!(decode_wav(&truncated).is_err());
        let mut rate = wav(&[1, 2], 1);
        rate[24..28].copy_from_slice(&44100_u32.to_le_bytes());
        assert!(decode_wav(&rate).is_err());
    }

    fn formatted_wav(format: &[u8], data: &[u8]) -> Vec<u8> {
        let mut bytes = b"RIFF".to_vec();
        bytes.extend((20 + format.len() as u32 + data.len() as u32).to_le_bytes());
        bytes.extend(b"WAVEfmt ");
        bytes.extend((format.len() as u32).to_le_bytes());
        bytes.extend(format);
        bytes.extend(b"data");
        bytes.extend((data.len() as u32).to_le_bytes());
        bytes.extend(data);
        bytes
    }

    #[test]
    fn extensible_wav_accepts_pcm_and_float_guids_but_rejects_unknown_formats() {
        for (encoding, bits, data) in [
            (1u16, 16u16, 16384i16.to_le_bytes().to_vec()),
            (3u16, 32u16, 0.5f32.to_le_bytes().to_vec()),
        ] {
            let mut format = Vec::new();
            format.extend(0xfffeu16.to_le_bytes());
            format.extend(1u16.to_le_bytes());
            format.extend(16000u32.to_le_bytes());
            format.extend((16000u32 * u32::from(bits / 8)).to_le_bytes());
            format.extend((bits / 8).to_le_bytes());
            format.extend(bits.to_le_bytes());
            format.extend(22u16.to_le_bytes());
            format.extend(bits.to_le_bytes());
            format.extend(4u32.to_le_bytes()); // mono speaker mask
            format.extend(u32::from(encoding).to_le_bytes());
            format.extend([0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]);
            assert_eq!(decode_wav(&formatted_wav(&format, &data)).unwrap(), [0.5]);
            format[39] ^= 1;
            assert!(decode_wav(&formatted_wav(&format, &data)).is_err());
        }
    }

    #[test]
    fn floating_wav_clips_finite_samples_before_mixing_and_rejects_nonfinite_values() {
        let mut format = Vec::new();
        format.extend(3u16.to_le_bytes());
        format.extend(2u16.to_le_bytes());
        format.extend(16000u32.to_le_bytes());
        format.extend(128000u32.to_le_bytes());
        format.extend(8u16.to_le_bytes());
        format.extend(32u16.to_le_bytes());
        let samples = [f32::MAX, f32::MAX, -2.0, 0.5];
        let data = samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(
            decode_wav(&formatted_wav(&format, &data)).unwrap(),
            [1.0, -0.25]
        );
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let data = [value, 0.0]
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect::<Vec<_>>();
            assert!(decode_wav(&formatted_wav(&format, &data)).is_err());
        }
    }

    #[test]
    fn mixed_radix_fft_matches_direct_dft() {
        let input = (0..20)
            .map(|i| Complex {
                re: (i as f32).sin(),
                im: 0.0,
            })
            .collect::<Vec<_>>();
        let actual = fft(&input, &FftPlan::new(input.len()));
        for (k, value) in actual.iter().enumerate() {
            let reference = input
                .iter()
                .enumerate()
                .fold(Complex::default(), |mut sum, (n, x)| {
                    let angle = -std::f32::consts::TAU * (k * n) as f32 / input.len() as f32;
                    sum.re += x.re * angle.cos();
                    sum.im += x.re * angle.sin();
                    sum
                });
            assert!((value.re - reference.re).abs() < 1e-4);
            assert!((value.im - reference.im).abs() < 1e-4);
        }
    }

    #[test]
    fn slaney_filter_bank_is_nonnegative_and_covers_speech() {
        let filters = mel_filters();
        assert_eq!(filters.len(), 80);
        assert!(
            filters.iter().all(|row| row.len() == 201
                && row.iter().all(|value| value.is_finite() && *value >= 0.0))
        );
        assert!(
            filters
                .iter()
                .all(|row| row.iter().any(|value| *value > 0.0))
        );
    }

    #[test]
    fn feature_extraction_rejects_oversize_and_observes_cancellation() {
        assert!(log_mel(&vec![0.0; SAMPLES + 1], &AtomicBool::new(false)).is_err());
        assert!(log_mel(&[0.0], &AtomicBool::new(true)).is_err());
    }

    fn assert_bits_equal(expected: &[f32], actual: &[f32]) {
        assert_eq!(expected.len(), actual.len(), "feature shape changed");
        if let Some((index, (expected, actual))) = expected
            .iter()
            .zip(actual)
            .enumerate()
            .find(|(_, (expected, actual))| expected.to_bits() != actual.to_bits())
        {
            panic!(
                "float bits changed at {index}: {:08x} != {:08x}",
                expected.to_bits(),
                actual.to_bits()
            );
        }
    }

    #[test]
    fn cached_and_workspace_ffts_preserve_bits_strides_and_reused_scratch_for_every_plan_size() {
        for size in [1, 5, 25, 50, 100, 200, FFT_SIZE, 20] {
            let plan = FftPlan::new(size);
            let poison = Complex {
                re: f32::NAN,
                im: f32::NAN,
            };
            let mut destination = vec![poison; size];
            let mut scratch = vec![poison; plan.scratch_len()];
            for seed in 0..4 {
                let input = (0..size)
                    .map(|i| Complex {
                        re: if seed == 0 {
                            -0.0
                        } else {
                            ((i * 17 + seed * 11) as f32 * 0.017).sin() * 0.5
                        },
                        im: if seed == 0 {
                            0.0
                        } else {
                            ((i * 7 + seed * 13) as f32 * 0.013).cos() * 0.25
                        },
                    })
                    .collect::<Vec<_>>();
                let expected = reference_fft(&input);
                let actual = fft(&input, &plan);
                assert_bits_equal(
                    &expected
                        .iter()
                        .flat_map(|v| [v.re, v.im])
                        .collect::<Vec<_>>(),
                    &actual.iter().flat_map(|v| [v.re, v.im]).collect::<Vec<_>>(),
                );
                // Reuse the same buffers across changing signals. Padding the
                // physical input with NaNs makes accidental contiguous reads fail.
                for stride in [1, 3] {
                    let strided = input
                        .iter()
                        .flat_map(|value| {
                            std::iter::once(*value).chain(std::iter::repeat_n(poison, stride - 1))
                        })
                        .collect::<Vec<_>>();
                    fft_into(&strided, stride, &plan, &mut destination, &mut scratch);
                    assert_bits_equal(
                        &expected
                            .iter()
                            .flat_map(|v| [v.re, v.im])
                            .collect::<Vec<_>>(),
                        &destination
                            .iter()
                            .flat_map(|v| [v.re, v.im])
                            .collect::<Vec<_>>(),
                    );
                }
            }
        }
    }

    #[test]
    fn cached_frontend_preserves_padding_reflection_frame_boundaries_and_full_fixture_bits() {
        let mut impulses = vec![0.0; SAMPLES];
        for (index, value) in [(0, 1.0), (HOP - 1, -0.5), (HOP, 0.75), (SAMPLES - 1, -1.0)] {
            impulses[index] = value;
        }
        let fixture = decode_wav(include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/speech.wav"
        )))
        .unwrap();
        for samples in [
            vec![0.0],
            impulses,
            (0..SAMPLE_RATE + 17)
                .map(|i| ((i * 23 % 97) as f32 - 48.0) / 64.0)
                .collect(),
            fixture,
        ] {
            let cancel = AtomicBool::new(false);
            let expected = reference_log_mel(&samples, &cancel).unwrap();
            let dense = reference_cached_dense_log_mel(&samples, &cancel).unwrap();
            let sparse = reference_cached_sparse_log_mel(&samples, &cancel).unwrap();
            let actual = log_mel(&samples, &cancel).unwrap();
            assert_eq!(actual.len(), MELS * FRAMES);
            assert_bits_equal(&expected, &dense);
            assert_bits_equal(&expected, &sparse);
            assert_bits_equal(&expected, &actual);
        }
    }

    #[test]
    fn parallel_frontend_preserves_feature_bits_and_cancellation() {
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let samples = decode_wav(include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/speech.wav"
        )))
        .unwrap();
        assert!(samples.len() > FRAME_TILE * HOP);
        let cancel = AtomicBool::new(true);
        assert_eq!(
            log_mel_with_pool(&samples, &cancel, Some(&pool))
                .unwrap_err()
                .to_string(),
            "transcription cancelled"
        );
        cancel.store(false, Ordering::Relaxed);
        assert_bits_equal(
            &log_mel(&samples, &cancel).unwrap(),
            &log_mel_with_pool(&samples, &cancel, Some(&pool)).unwrap(),
        );
    }

    #[test]
    fn cached_frontend_keeps_validation_and_cancellation_errors_and_request_state_independent() {
        for samples in [
            vec![],
            vec![0.0; SAMPLES + 1],
            vec![f32::NAN],
            vec![f32::INFINITY],
            vec![0.0],
        ] {
            for cancelled in [false, true] {
                if !cancelled && samples == [0.0] {
                    continue;
                }
                let cancel = AtomicBool::new(cancelled);
                assert_eq!(
                    reference_log_mel(&samples, &cancel)
                        .unwrap_err()
                        .to_string(),
                    log_mel(&samples, &cancel).unwrap_err().to_string()
                );
            }
        }
        let first = vec![0.25; HOP + 1];
        let second = vec![-0.75; FFT_SIZE + 1];
        let expected_first = reference_log_mel(&first, &AtomicBool::new(false)).unwrap();
        let expected_second = reference_log_mel(&second, &AtomicBool::new(false)).unwrap();
        std::thread::scope(|scope| {
            let first_worker = scope.spawn(|| {
                let cancel = AtomicBool::new(true);
                assert_eq!(
                    log_mel(&first, &cancel).unwrap_err().to_string(),
                    "transcription cancelled"
                );
                cancel.store(false, Ordering::Relaxed);
                log_mel(&first, &cancel).unwrap()
            });
            let second_worker = scope.spawn(|| log_mel(&second, &AtomicBool::new(false)).unwrap());
            let mut actual_first = first_worker.join().unwrap();
            assert_bits_equal(&expected_first, &actual_first);
            assert_bits_equal(&expected_second, &second_worker.join().unwrap());
            actual_first.fill(123.0);
        });
        assert_bits_equal(
            &expected_first,
            &log_mel(&first, &AtomicBool::new(false)).unwrap(),
        );
    }

    #[test]
    fn padded_suffix_preserves_last_input_at_hop_and_reflection_boundaries() {
        let half_window = FFT_SIZE / 2;
        let cancel = AtomicBool::new(false);
        for length in [
            3 * HOP - half_window,
            3 * HOP - half_window + 1,
            SAMPLES - half_window - HOP,
            SAMPLES - half_window,
            SAMPLES - half_window + 1,
        ] {
            let mut samples = vec![0.0; length];
            samples[length - 1] = 1.0;
            let expected = reference_cached_sparse_log_mel(&samples, &cancel).unwrap();
            let actual = log_mel(&samples, &cancel).unwrap();
            assert_bits_equal(&expected, &actual);
        }
    }

    #[test]
    fn sparse_support_preserves_dense_bin_order_empty_filters_and_nonfinite_power_behavior() {
        let filters = [
            MelFilter::new(vec![0.0; FFT_SIZE / 2 + 1]),
            MelFilter::new(
                (0..=FFT_SIZE / 2)
                    .map(|i| match i {
                        3 => 0.125,
                        4 => 0.75,
                        7 => 0.25,
                        _ => 0.0,
                    })
                    .collect(),
            ),
        ];
        assert_eq!(filters[0].support, FFT_SIZE / 2 + 1..FFT_SIZE / 2 + 1);
        assert_eq!(filters[1].support, 3..8);
        let mut cases = vec![
            vec![0.0; FFT_SIZE / 2 + 1],
            vec![f32::from_bits(1); FFT_SIZE / 2 + 1],
            (0..=FFT_SIZE / 2)
                .map(|i| (i * 31 % 97) as f32 * 0.017)
                .collect(),
            vec![f32::MAX; FFT_SIZE / 2 + 1],
        ];
        for value in [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc1_2345),
        ] {
            let mut power = vec![1.0; FFT_SIZE / 2 + 1];
            power[0] = value; // Outside either support: 0 * nonfinite must remain observable.
            cases.push(power);
        }
        for power in cases {
            let force_dense = power.iter().any(|value| !value.is_finite());
            for filter in &filters {
                let expected = filter
                    .weights
                    .iter()
                    .zip(&power)
                    .map(|(weight, power)| weight * power)
                    .sum::<f32>();
                let actual = filter.energy(&power, force_dense);
                assert_eq!(
                    expected.to_bits(),
                    actual.to_bits(),
                    "dense IEEE behavior or bin order changed"
                );
                if force_dense {
                    assert!(actual.is_nan());
                }
            }
        }
    }

    #[test]
    fn sparse_features_match_original_and_cached_dense_for_near_zero_and_overflowing_finite_samples()
     {
        let constants = frontend_constants();
        let overflowing_window = constants
            .hann
            .iter()
            .map(|hann| Complex {
                re: f32::MAX * hann,
                im: 0.0,
            })
            .collect::<Vec<_>>();
        let spectrum = fft(&overflowing_window, &constants.fft);
        assert!(
            spectrum
                .iter()
                .any(|v| !(v.re * v.re + v.im * v.im).is_finite()),
            "overflow case must exercise dense fallback"
        );
        for samples in [
            vec![-0.0; HOP + 1],
            vec![f32::from_bits(1); FFT_SIZE + 1],
            (0..FFT_SIZE + 1)
                .map(|i| {
                    if i % 2 == 0 {
                        f32::MIN_POSITIVE
                    } else {
                        -f32::MIN_POSITIVE
                    }
                })
                .collect(),
            vec![f32::MAX; FFT_SIZE],
            (0..FFT_SIZE + 1)
                .map(|i| if i % 2 == 0 { 1e30 } else { -1e30 })
                .collect(),
        ] {
            let cancel = AtomicBool::new(false);
            let expected = reference_log_mel(&samples, &cancel).unwrap();
            let dense = reference_cached_dense_log_mel(&samples, &cancel).unwrap();
            let sparse = reference_cached_sparse_log_mel(&samples, &cancel).unwrap();
            let workspace = log_mel(&samples, &cancel).unwrap();
            assert_bits_equal(&expected, &dense);
            assert_bits_equal(&expected, &sparse);
            assert_bits_equal(&expected, &workspace);
        }
    }

    /// Serial frontend-only comparison; no model/runtime/device execution occurs.
    /// Both implementations complete timing before any quality assertion.
    #[test]
    #[ignore = "set ONNX_AUDIO_FRONTEND_EVIDENCE_DIR; run release and serially for retained old/new timings"]
    fn benchmark_all_four_audio_frontends_before_quality_assertions() -> Result<()> {
        use serde_json::json;
        use std::{fs, hint::black_box, path::PathBuf, time::Instant};
        let output = PathBuf::from(
            std::env::var_os("ONNX_AUDIO_FRONTEND_EVIDENCE_DIR")
                .ok_or_else(|| anyhow::anyhow!("ONNX_AUDIO_FRONTEND_EVIDENCE_DIR is required"))?,
        );
        fs::create_dir_all(&output)?;
        let samples = decode_wav(include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/speech.wav"
        )))?;
        type Frontend = fn(&[f32], &AtomicBool) -> Result<Vec<f32>>;
        let variants: [(&str, Frontend); 4] = [
            ("original", reference_log_mel),
            ("cached-dense", reference_cached_dense_log_mel),
            ("cached-sparse", reference_cached_sparse_log_mel),
            ("reusable-workspace", log_mel),
        ];
        let mut timings = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut observed: [Option<Vec<f32>>; 4] = [None, None, None, None];
        let mut changed = Vec::new();
        let mut errors = Vec::new();
        // Rotate all four implementations. Both warmups and all measured calls
        // complete for every variant before any feature quality assertion.
        for round in 0..5 {
            let order = [round % 4, (round + 1) % 4, (round + 2) % 4, (round + 3) % 4];
            for index in order {
                let (label, frontend) = variants[index];
                let started = Instant::now();
                let result = frontend(black_box(&samples), &AtomicBool::new(false));
                let ms = started.elapsed().as_secs_f64() * 1000.0;
                match result {
                    Ok(values) => {
                        timings[index].push(ms);
                        if let Some(expected) = &observed[index] {
                            if expected.iter().map(|v| v.to_bits()).ne(values.iter().map(|v| v.to_bits())) {
                                changed.push(json!({"variant":label,"round":round,"data":values}));
                            }
                        } else { observed[index] = Some(values); }
                    }
                    Err(error) => errors.push(json!({"variant":label,"round":round,"elapsed_ms":ms,"error":format!("{error:#}")})),
                }
            }
        }
        let equal = observed[0].as_ref().is_some_and(|expected| {
            observed[1..].iter().all(|candidate| {
                candidate.as_ref().is_some_and(|actual| {
                    expected
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(actual.iter().map(|v| v.to_bits()))
                })
            })
        });
        for (index, (label, _)) in variants.iter().enumerate() {
            if let Some(values) = &observed[index] {
                fs::write(
                    output.join(format!("{label}-graph-inputs.v1.json")),
                    serde_json::to_vec(&json!({
                        "schema":"mesh-onnx.graph-inputs.v1",
                        "inputs":[{"name":"input_features","dtype":"float32","shape":[1,MELS,FRAMES],"data":values}],
                        "metadata":{"fixture":"tests/fixtures/speech.wav","frontend_variant":label}
                    }))?,
                )?;
                fs::write(
                    output.join(format!("{label}-feature-bits.json")),
                    serde_json::to_vec(&values.iter().map(|v| v.to_bits()).collect::<Vec<_>>())?,
                )?;
            }
        }
        let report = json!({
            "scope":"shared task preprocessing for both CPU and ANE; original, dense-cached, sparse-cached and reusable workspace timed before any quality assertions",
            "timer":"log_mel only; excludes fixture decoding, output checks and serialization",
            "feature_shape":[1,MELS,FRAMES],"fixture_sample_count":samples.len(),
            "variants":variants.iter().enumerate().map(|(i,(label,_))|json!({
                "variant":label,"all_call_ms":timings[i],
                "warmup_ms":timings[i].iter().take(2).collect::<Vec<_>>(),
                "samples_ms":timings[i].iter().skip(2).collect::<Vec<_>>()
            })).collect::<Vec<_>>(),
            "bitwise_equal":equal,"changed_outputs":changed,"errors":errors,
            "cold_initialization":"first cached-dense call includes shared OnceLock initialization only when run in a fresh test process with this exact filter; cached-sparse and reusable-workspace reuse the same immutable constants",
        });
        fs::write(
            output.join("frontend-benchmark.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
        eprintln!("audio frontend diagnostic: {report}");
        anyhow::ensure!(
            errors.is_empty() && equal && changed.is_empty(),
            "audio frontend diagnostic quality failed after all four variants were timed"
        );
        Ok(())
    }
}
