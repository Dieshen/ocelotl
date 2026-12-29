//! Log-mel as NVIDIA's NeMo computes it, from the waveform to the log.
//!
//! Parakeet and Sortformer both come from NeMo's `FilterbankFeatures` and agree on
//! all of this. They differ at the ends, which stay with each model: how the audio
//! is padded, how many frames count, which filterbank, and whether the result is
//! normalized.

use std::sync::OnceLock;

use ocelotl_core::{InvalidRequestError, OcelotlError, Result, RuntimeError};
use rayon::prelude::*;

use super::{HannKind, RealFftPlan, SparseFilterbank, hann_window};

pub const SAMPLE_RATE_HZ: u32 = 16_000;
/// DFT length. Not the window length, see [`WIN_LENGTH`].
pub const N_FFT: usize = 512;
/// Hann window length, centre-placed inside the [`N_FFT`] frame.
pub const WIN_LENGTH: usize = 400;
pub const HOP_LENGTH: usize = 160;
/// Number of real-FFT bins: `n_fft/2 + 1`.
pub const FFT_BINS: usize = N_FFT / 2 + 1;

const PREEMPHASIS: f32 = 0.97;
/// `2^-24`, NeMo's `log_zero_guard_value`.
const LOG_ZERO_GUARD: f32 = 5.960_464_5e-8;
/// Offset of the 400-tap window inside the 512-point frame: `(512 - 400) / 2`.
const WINDOW_OFFSET: usize = (N_FFT - WIN_LENGTH) / 2;

static FFT: OnceLock<RealFftPlan> = OnceLock::new();

fn fft() -> &'static RealFftPlan {
    FFT.get_or_init(|| RealFftPlan::new(N_FFT))
}

/// `y[0] = x[0]`, `y[i] = x[i] - 0.97 x[i-1]`. For the raw waveform, before any
/// padding. `model` only shapes the error message.
pub fn pre_emphasized(audio: &[f32], model: &str) -> Result<Vec<f32>> {
    let mut emphasized = Vec::new();
    emphasized
        .try_reserve_exact(audio.len())
        .map_err(|source| {
            OcelotlError::Runtime(RuntimeError {
                message: format!("failed to reserve {model} pre-emphasis: {source}"),
            })
        })?;
    emphasized.extend(audio.first());
    for idx in 1..audio.len() {
        emphasized.push(audio[idx] - PREEMPHASIS * audio[idx - 1]);
    }
    Ok(emphasized)
}

/// The natural log of `frames` frames' mel energies, `[frame][band]`.
///
/// Frame `i` is the [`N_FFT`] samples of `padded` from `i * HOP_LENGTH`; samples
/// past its end count as 0. Frames are independent, so with a `pool` the values are
/// bit for bit those without.
pub fn log_mel(
    padded: &[f32],
    frames: usize,
    filters: &SparseFilterbank,
    pool: Option<&rayon::ThreadPool>,
) -> Result<Vec<f32>> {
    // 400-tap **symmetric** Hann (denominator N-1). In NeMo it is a 512-length
    // vector that is zero outside `56..456`; only the 400 taps are used here,
    // placed at `WINDOW_OFFSET`, which is exact and 22% less work than the zeros.
    let window = hann_window(WIN_LENGTH, HannKind::Symmetric);
    let bands = filters.bands();
    let value_count = frames
        .checked_mul(bands)
        .filter(|_| bands > 0)
        .ok_or_else(|| {
            OcelotlError::InvalidRequest(InvalidRequestError {
                field: "audio.samples".into(),
                message: format!("no log-mel of {frames} frames by {bands} bands"),
            })
        })?;
    let mut values = vec![0.0_f32; value_count];
    let fill = |(frame_idx, out): (usize, &mut [f32])| {
        let power = power_spectrum(padded, frame_idx * HOP_LENGTH, &window);
        for (mel_idx, value) in out.iter_mut().enumerate() {
            // f64 for the same reason as the FFT: the low bands land near the
            // log guard, where error is amplified.
            *value = (filters.energy_f64(mel_idx, &power) + LOG_ZERO_GUARD).ln();
        }
    };
    match pool {
        Some(pool) => {
            pool.install(|| values.par_chunks_mut(bands).enumerate().for_each(fill));
        }
        None => values.chunks_mut(bands).enumerate().for_each(fill),
    }
    Ok(values)
}

/// Power spectrum of one frame: the 512-point transform of the windowed,
/// zero-padded frame, by a radix-2 FFT in f64.
///
/// f64 throughout. The terms are f32, but a narrower accumulation leaves ~2e-4
/// of error in the *lowest* mel bands: pre-emphasis is a high-pass (0.03 gain
/// at DC), so their energy sits near the 2^-24 log guard, where `ln` amplifies a
/// small absolute error into a large one. The windowed samples are formed in
/// f32 exactly as before (`sample * window`), then widened.
///
/// This replaced a direct 400-tap DFT with an f32-rounded basis, which cost
/// about 10 ms per 15 s window; the transform is the same, so
/// `tests::fft_matches_an_f64_direct_dft` holds the two together.
fn power_spectrum(audio: &[f32], frame_start: usize, window: &[f32]) -> [f32; FFT_BINS] {
    let (re, im) = frame_spectrum(audio, frame_start, window);
    let mut power = [0.0_f32; FFT_BINS];
    for (k, p) in power.iter_mut().enumerate() {
        *p = (re[k] * re[k] + im[k] * im[k]) as f32;
    }
    power
}

/// The f64 spectrum of one windowed, zero-padded frame.
fn frame_spectrum(
    audio: &[f32],
    frame_start: usize,
    window: &[f32],
) -> ([f64; N_FFT], [f64; N_FFT]) {
    let plan = fft();
    let mut re = [0.0_f64; N_FFT];
    let mut im = [0.0_f64; N_FFT];
    for (tap, &window_value) in window.iter().enumerate() {
        let n = WINDOW_OFFSET + tap;
        let sample = audio.get(frame_start + n).copied().unwrap_or(0.0) * window_value;
        re[plan.bit_reverse(n)] = sample as f64;
    }
    plan.forward_in_place(&mut re, &mut im);
    (re, im)
}

/// [`power_spectrum`] before the final rounding to f32, for the FFT's test.
#[cfg(test)]
fn power_spectrum_f64(audio: &[f32], frame_start: usize) -> Vec<f64> {
    let window = hann_window(WIN_LENGTH, HannKind::Symmetric);
    let (re, im) = frame_spectrum(audio, frame_start, &window);
    (0..FFT_BINS)
        .map(|k| re[k] * re[k] + im[k] * im[k])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn hann_window_is_symmetric_and_zero_at_both_ends() {
        let w = hann_window(WIN_LENGTH, HannKind::Symmetric);
        assert_eq!(w[0], 0.0);
        assert!(w[WIN_LENGTH - 1].abs() < 1e-7);
        // Symmetric (N-1 denominator) => w[n] == w[N-1-n].
        for n in 0..WIN_LENGTH {
            assert!((w[n] - w[WIN_LENGTH - 1 - n]).abs() < 1e-6);
        }
        // Peak of a symmetric 400-tap Hann sits just under 1.0, never at 1.0.
        let max = w.iter().copied().fold(f32::MIN, f32::max);
        assert!((0.999_9..1.0).contains(&max), "peak was {max}");
    }

    #[test]
    fn a_filterbank_without_bands_is_an_error() {
        let none = SparseFilterbank::from_dense(&[]);
        assert!(log_mel(&[0.0; 512], 1, &none, None).is_err());
    }

    #[test]
    fn preemphasis_passes_first_sample_through() {
        // y[0] = x[0]; y[i] = x[i] - 0.97 x[i-1]. Hand-computed.
        let got = pre_emphasized(&[0.5, 1.0, -2.0], "Test").unwrap();
        for (got, want) in got.iter().zip([0.5, 1.0 - 0.485, -2.0 - 0.97]) {
            assert!((got - want).abs() < 1e-7, "{got} for {want}");
        }
        assert_eq!(pre_emphasized(&[], "Test").unwrap(), [0.0; 0]);
    }

    /// The 512-point transform by definition, f64 basis from exact integer
    /// phases: the oracle the FFT is held to.
    fn direct_dft_power(audio: &[f32], start: usize) -> Vec<f64> {
        let window = hann_window(WIN_LENGTH, HannKind::Symmetric);
        (0..FFT_BINS)
            .map(|k| {
                let (mut re, mut im) = (0.0_f64, 0.0_f64);
                for (tap, w) in window.iter().enumerate() {
                    let n = WINDOW_OFFSET + tap;
                    let x = (audio.get(start + n).copied().unwrap_or(0.0) * w) as f64;
                    let angle =
                        -2.0 * std::f64::consts::PI * (((k * n) % N_FFT) as f64) / N_FFT as f64;
                    re += x * angle.cos();
                    im += x * angle.sin();
                }
                re * re + im * im
            })
            .collect()
    }

    fn test_signal(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                (2.0 * PI * (200.0 + 900.0 * t) * t).sin() * 0.5
                    + ((i * 7919 % 1013) as f32 / 1013.0 - 0.5) * 0.05
            })
            .collect()
    }

    #[test]
    fn fft_matches_an_f64_direct_dft() {
        // Bound, derived: a radix-2 FFT's output error is at most about
        // log2(N) * eps64 * sum|x| per bin, and the f64 direct DFT's about
        // 400 * eps64 * sum|x|. Power error is then <= 2 |X| * that. With
        // sum|x| <= sqrt(400) * ||x|| and max|X|^2 >= ||x||^2 (Parseval:
        // sum_k |X_k|^2 = N ||x||^2 over N bins), the difference is below
        // 2 * 20 * sqrt(512) * (9 + 400) * eps64 * max|X|^2 ~ 4.1e-11 of the
        // frame's largest power. The result is then rounded to f32 (2^-24 ~
        // 6e-8 relative per bin), which dominates: so compare the f64 values
        // the FFT computed, before that rounding, through `power_f64`.
        let audio = test_signal(4_000);
        for start in [0, 160 * 7, 4_000 - 300] {
            let want = direct_dft_power(&audio, start);
            let got = power_spectrum_f64(&audio, start);
            let max = want.iter().copied().fold(0.0_f64, f64::max);
            assert!(max > 1e-6, "frame at {start} has no energy");
            let worst = got
                .iter()
                .zip(&want)
                .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
            eprintln!("FFT_VS_DFT start={start} rel={:.2e}", worst / max);
            assert!(
                worst <= 4.1e-11 * max,
                "frame at {start}: FFT power differs from the DFT by {worst:e} (max {max:e})"
            );
        }
    }
}
