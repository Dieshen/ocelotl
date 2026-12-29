//! Parakeet (NeMo `AudioToMelSpectrogramPreprocessor`) audio frontend.
//!
//! Deliberately a FORK of [`crate::whisper::audio`], not a generalization of it:
//! the Whisper frontend is parity-clean and pinned by fixture tests, and it is
//! the one ASR path that already works. The two frontends share only the Slaney
//! mel helpers (re-derived here to keep the modules independent).
//!
//! Every constant and every ordering decision below was read out of the exported
//! reference graph (`nemo128.onnx` from `istupakov/parakeet-tdt-0.6b-v3-onnx`),
//! not from prose documentation — two published descriptions of this frontend
//! disagree with the graph (see NOTES). The graph is the oracle because it is
//! what `parakeet.cpp` and `onnx-asr` agree with.
//!
//! Steps 1 and 3 to 6 are [`crate::audio::nemo`], shared with Sortformer. The
//! padding, the frame count, the filterbank and step 7 are Parakeet's own.
//!
//! Pipeline, in exact order:
//! 1. **Pre-emphasis** `y[0] = x[0]`, `y[i] = x[i] - 0.97·x[i-1]` — before padding.
//! 2. **Reflect** pad `n_fft/2 = 256` samples each side.
//! 3. **STFT** hop 160, `n_fft` 512 → 257 bins, with a **400-tap symmetric Hann**
//!    window centre-placed inside the 512-point frame (zero outside `56..456`).
//! 4. **Power** spectrum (sum of squares, not magnitude).
//! 5. **Mel** projection: 128 Slaney-scale, Slaney **area-normalized** triangles.
//! 6. **Natural log** of `mel + 2^-24`.
//! 7. **Per-feature normalization** across time: subtract the per-mel mean, divide
//!    by `std + 1e-5` where the variance uses the **unbiased `T-1`** denominator.
//!
//! NOTES — where the graph contradicts the written descriptions:
//! - Padding is **reflect**, not `constant`/zero as the HF feature-extractor doc
//!   states. (Verified: the graph's `Pad` node carries `mode = "reflect"`.)
//! - **Every** frame is valid: `T = floor(L/hop) + 1` equals the exported
//!   `features_lens` exactly, so the graph's validity mask is a no-op and no
//!   trailing frame is zeroed or excluded from the statistics. Descriptions
//!   claiming `valid == T - 1` do not apply to this export.
//! - The normalization epsilon is added to the **standard deviation**
//!   (`x / (sqrt(var) + 1e-5)`), not to the variance under the square root.

use std::sync::OnceLock;

use ocelotl_core::{InvalidRequestError, OcelotlError, Result};
use ocelotl_kernels::KernelBackend;

use crate::audio::{SparseFilterbank, nemo, reflect_pad_centered, slaney_mel_filterbank};

pub const PARAKEET_SAMPLE_RATE_HZ: u32 = nemo::SAMPLE_RATE_HZ;
/// DFT length. Note this is **not** the window length — see [`PARAKEET_WIN_LENGTH`].
pub const PARAKEET_N_FFT: usize = nemo::N_FFT;
/// Hann window length, centre-placed inside the `PARAKEET_N_FFT` frame.
pub const PARAKEET_WIN_LENGTH: usize = nemo::WIN_LENGTH;
pub const PARAKEET_HOP_LENGTH: usize = nemo::HOP_LENGTH;
pub const PARAKEET_MEL_BINS: usize = 128;
/// Number of real-FFT bins: `n_fft/2 + 1`.
pub const PARAKEET_FFT_BINS: usize = nemo::FFT_BINS;

/// Added to the standard deviation (not the variance) during normalization.
const NORM_EPS: f32 = 1e-5;

static MEL_FILTERS: OnceLock<SparseFilterbank> = OnceLock::new();

/// 128 Slaney triangles over the 257 bins of the 512-point transform, each
/// cut to its non-zero bins.
fn mel_filters() -> &'static SparseFilterbank {
    MEL_FILTERS.get_or_init(|| {
        SparseFilterbank::from_dense(&slaney_mel_filterbank(
            PARAKEET_SAMPLE_RATE_HZ,
            PARAKEET_N_FFT,
            PARAKEET_MEL_BINS,
        ))
    })
}

/// Normalized log-mel features, **mel-major**: `values[mel * frames + frame]`.
///
/// Mel-major (rather than Whisper's frame-major) because the downstream
/// `dw_striding` subsampler consumes this as a `[1, n_mels, T]` image, and
/// because per-feature normalization reduces along time.
#[derive(Debug, Clone, PartialEq)]
pub struct ParakeetFeatures {
    pub frames: usize,
    pub mel_bins: usize,
    pub values: Vec<f32>,
}

impl ParakeetFeatures {
    /// Borrow one mel band across all frames.
    pub fn band(&self, mel: usize) -> &[f32] {
        &self.values[mel * self.frames..(mel + 1) * self.frames]
    }

    /// Copy out the frames in `range`, preserving the mel-major layout.
    ///
    /// This is how long-form chunking slices audio, and the level at which it
    /// slices is load-bearing. [`normalize_per_feature`] reduces over **every**
    /// frame of its input, so chunking the *waveform* would give each chunk its
    /// own mean and standard deviation and shift every frame inside it — not
    /// just the ones near a boundary. Slicing here, after normalization, leaves
    /// all chunks on the statistics the unchunked path would have used, so the
    /// only thing chunking perturbs is attention context.
    ///
    /// Measured on `parity_jfk`: waveform-level chunking left interior frames
    /// almost as wrong as seam frames (7.6e-2 vs 8.1e-2), which is the signature
    /// of a global coupling rather than a boundary effect.
    pub fn slice_frames(&self, range: std::ops::Range<usize>) -> Self {
        let start = range.start.min(self.frames);
        let end = range.end.min(self.frames).max(start);
        let frames = end - start;
        let mut values = vec![0.0_f32; self.mel_bins * frames];
        for mel in 0..self.mel_bins {
            let src = &self.values[mel * self.frames + start..mel * self.frames + end];
            values[mel * frames..(mel + 1) * frames].copy_from_slice(src);
        }
        Self {
            frames,
            mel_bins: self.mel_bins,
            values,
        }
    }
}

fn invalid(field: impl Into<String>, message: impl Into<String>) -> OcelotlError {
    OcelotlError::InvalidRequest(InvalidRequestError {
        field: field.into(),
        message: message.into(),
    })
}

/// Frame count for `samples` input samples: `floor(L / hop) + 1`.
///
/// Every frame this returns is valid — see the module NOTES.
pub fn frame_count(samples: usize) -> usize {
    samples / PARAKEET_HOP_LENGTH + 1
}

/// Compute Parakeet log-mel features from 16 kHz mono f32 PCM, on one thread.
pub fn parakeet_log_mel(audio: &[f32]) -> Result<ParakeetFeatures> {
    log_mel(audio, None)
}

/// [`parakeet_log_mel`] with the per-frame spectra computed on the backend's
/// thread pool when it has one. Frames are independent and each value is
/// computed exactly as in the serial path, so the output is bit-identical.
pub fn parakeet_log_mel_on(audio: &[f32], kernels: &dyn KernelBackend) -> Result<ParakeetFeatures> {
    log_mel(audio, kernels.cpu_thread_pool())
}

fn log_mel(audio: &[f32], pool: Option<&rayon::ThreadPool>) -> Result<ParakeetFeatures> {
    let pad = PARAKEET_N_FFT / 2;
    if audio.len() <= pad {
        return Err(invalid(
            "audio.samples",
            format!("Parakeet preprocessing requires more than {pad} samples for reflect padding"),
        ));
    }

    // 1-2. Pre-emphasis on the raw waveform, then reflect padding, n_fft/2 each side.
    let emphasized = nemo::pre_emphasized(audio, "Parakeet")?;
    let centered = reflect_pad_centered(&emphasized, pad, "audio.samples", "Parakeet")?;

    // 3-6. STFT -> power -> mel -> natural log, then laid out mel-major.
    let frames = frame_count(audio.len());
    let frame_major = nemo::log_mel(&centered, frames, mel_filters(), pool)?;
    let mut values = vec![0.0_f32; frame_major.len()];
    for (frame_idx, frame) in frame_major.chunks_exact(PARAKEET_MEL_BINS).enumerate() {
        for (mel_idx, value) in frame.iter().enumerate() {
            values[mel_idx * frames + frame_idx] = *value;
        }
    }

    // 7. Per-feature normalization across time, unbiased (T-1) variance.
    normalize_per_feature(&mut values, frames, PARAKEET_MEL_BINS);

    Ok(ParakeetFeatures {
        frames,
        mel_bins: PARAKEET_MEL_BINS,
        values,
    })
}

/// `x = (x - mean_t) / (std_t + eps)` per mel band, variance over `T - 1`.
///
/// A single frame leaves the band centred but unscaled: the unbiased variance is
/// undefined at `T = 1`, and the exported graph divides by `sqrt(0) + eps` there,
/// which this reproduces exactly rather than special-casing.
fn normalize_per_feature(values: &mut [f32], frames: usize, mel_bins: usize) {
    if frames == 0 {
        return;
    }
    // f64 accumulators. This is the step that actually needs them: a band whose
    // energy barely moves (mel 0, where pre-emphasis' 0.03 DC gain pins every
    // frame at the 2^-24 log guard) has all its values clustered near -16.6 with
    // near-zero variance. Centering subtracts two nearly-equal large numbers —
    // catastrophic cancellation — and dividing by the resulting tiny std then
    // amplifies whatever error survived. In f32 that alone costs ~1.6e-4.
    let denom = if frames > 1 { (frames - 1) as f64 } else { 1.0 };
    for mel in 0..mel_bins {
        let band = &mut values[mel * frames..(mel + 1) * frames];
        let mean = band.iter().map(|v| *v as f64).sum::<f64>() / frames as f64;
        let mut sum_sq = 0.0_f64;
        for value in band.iter_mut() {
            let centered = (*value as f64) - mean;
            sum_sq += centered * centered;
            *value = centered as f32;
        }
        let scale = 1.0 / ((sum_sq / denom).sqrt() + NORM_EPS as f64);
        for value in band.iter_mut() {
            *value = ((*value as f64) * scale) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn frame_count_matches_floor_plus_one() {
        // Hand-checked against the exported graph's features_lens on the pinned
        // fixtures: 176000 -> 1101, 12000 -> 76, 1936000 -> 12101.
        assert_eq!(frame_count(176_000), 1101);
        assert_eq!(frame_count(12_000), 76);
        assert_eq!(frame_count(1_936_000), 12101);
    }

    #[test]
    fn normalize_per_feature_matches_hand_computed_unbiased_std() {
        // One band, T=4: [1,2,3,4]. mean=2.5, centered=[-1.5,-0.5,0.5,1.5],
        // sum_sq=5, var=5/3 (UNBIASED, T-1=3), std=1.290994,
        // scale=1/(1.290994+1e-5).
        let mut values = vec![1.0_f32, 2.0, 3.0, 4.0];
        normalize_per_feature(&mut values, 4, 1);
        let std = (5.0_f32 / 3.0).sqrt();
        let expected: Vec<f32> = [-1.5, -0.5, 0.5, 1.5]
            .iter()
            .map(|c| c / (std + NORM_EPS))
            .collect();
        for (got, want) in values.iter().zip(expected.iter()) {
            assert!((got - want).abs() < 1e-6, "got {got} want {want}");
        }
        // A biased (T) denominator would give std=1.118034 and fail this.
        assert!((std - 1.290_994).abs() < 1e-5);
    }

    #[test]
    fn rejects_audio_shorter_than_the_pad() {
        assert!(parakeet_log_mel(&vec![0.0_f32; 256]).is_err());
    }

    #[test]
    fn pooled_log_mel_is_bit_identical_to_serial() {
        // 3 s of a chirp-plus-noise signal: enough frames for every pool thread
        // to get several, and content in every mel band.
        let audio: Vec<f32> = (0..48_000)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                (2.0 * PI * (200.0 + 900.0 * t) * t).sin() * 0.5
                    + ((i * 7919 % 1013) as f32 / 1013.0 - 0.5) * 0.05
            })
            .collect();
        let serial = parakeet_log_mel(&audio).expect("serial mel");
        let pool = ocelotl_kernels::CpuKernelBackend::with_mode_and_threads(
            ocelotl_kernels::CpuKernelMode::Scalar,
            4,
        )
        .expect("4-thread backend");
        let pooled = parakeet_log_mel_on(&audio, &pool).expect("pooled mel");
        assert_eq!(serial.frames, pooled.frames);
        assert_eq!(
            serial.values, pooled.values,
            "frame-parallel mel drifted from serial"
        );
    }
}
