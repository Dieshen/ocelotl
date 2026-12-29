//! Audio frontend building blocks shared by the speech models.
//!
//! The model modules (`whisper::audio`, `parakeet::audio`) keep what is theirs:
//! constants, framing, the log and normalization steps, and the pipeline order
//! read off each model's reference. What lives here is the arithmetic they
//! share, parameterized: reflect padding, the Hann window, the Slaney mel
//! filterbank, a radix-2 FFT, a sparse form of a filterbank, and the log-mel that
//! NVIDIA's models have in common ([`nemo`]).
//!
//! Every function here reproduces, bit for bit, the per-model code it replaced;
//! the models' frontend parity numbers did not move when it was extracted.

pub mod fft;
pub mod mel;
pub mod nemo;

pub use fft::RealFftPlan;
pub use mel::{SparseFilterbank, slaney_mel_filterbank};

use std::f32::consts::PI;

use ocelotl_core::{InvalidRequestError, OcelotlError, Result, RuntimeError};

/// Reflect-pad `audio` by `pad` samples on each side, mirroring without
/// repeating the edge sample (numpy/torch `reflect`): the front is
/// `x[pad]..x[1]`, the back `x[L-2]..x[L-pad-1]`.
///
/// `field` and `model` only shape the error messages, so each model keeps its
/// own wording.
pub fn reflect_pad_centered(
    audio: &[f32],
    pad: usize,
    field: &str,
    model: &str,
) -> Result<Vec<f32>> {
    if audio.len() <= pad {
        return Err(OcelotlError::InvalidRequest(InvalidRequestError {
            field: field.to_string(),
            message: format!("reflect padding of {pad} needs more than {pad} samples"),
        }));
    }
    let centered_len = audio.len().checked_add(2 * pad).ok_or_else(|| {
        OcelotlError::InvalidRequest(InvalidRequestError {
            field: field.to_string(),
            message: "reflect padding overflows usize".to_string(),
        })
    })?;
    let mut centered = Vec::new();
    centered.try_reserve_exact(centered_len).map_err(|source| {
        OcelotlError::Runtime(RuntimeError {
            message: format!("failed to reserve {model} reflect padding: {source}"),
        })
    })?;
    centered.extend(audio[1..=pad].iter().rev().copied());
    centered.extend_from_slice(audio);
    centered.extend(
        audio[(audio.len() - pad - 1)..(audio.len() - 1)]
            .iter()
            .rev()
            .copied(),
    );
    Ok(centered)
}

/// Which Hann window: the denominator of its phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HannKind {
    /// `N`: one period of a cosine, as `torch.hann_window(periodic=True)`.
    Periodic,
    /// `N - 1`: zero at both ends, as `periodic=False`.
    Symmetric,
}

/// A Hann window of `len` taps: `0.5 - 0.5 cos(2 pi n / denom)`.
pub fn hann_window(len: usize, kind: HannKind) -> Vec<f32> {
    let denom = match kind {
        HannKind::Periodic => len,
        HannKind::Symmetric => len - 1,
    } as f32;
    (0..len)
        .map(|idx| {
            let phase = 2.0 * PI * (idx as f32) / denom;
            0.5 - 0.5 * phase.cos()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect_pad_mirrors_without_repeating_the_edge() {
        let audio = [10.0_f32, 20.0, 30.0, 40.0, 50.0];
        let padded = reflect_pad_centered(&audio, 2, "audio", "Test").expect("pad");
        assert_eq!(
            padded,
            vec![30.0, 20.0, 10.0, 20.0, 30.0, 40.0, 50.0, 40.0, 30.0]
        );
        assert!(reflect_pad_centered(&audio, 5, "audio", "Test").is_err());
    }

    #[test]
    fn hann_windows_by_hand() {
        // Periodic, N = 4: 0.5 - 0.5 cos(pi n / 2) = [0, 0.5, 1, 0.5].
        let p = hann_window(4, HannKind::Periodic);
        let want = [0.0, 0.5, 1.0, 0.5];
        for (g, w) in p.iter().zip(want) {
            assert!((g - w).abs() < 1e-7, "{p:?}");
        }
        // Symmetric, N = 5: denominator 4, the same values plus a closing 0.
        let s = hann_window(5, HannKind::Symmetric);
        let want = [0.0, 0.5, 1.0, 0.5, 0.0];
        for (g, w) in s.iter().zip(want) {
            assert!((g - w).abs() < 1e-7, "{s:?}");
        }
    }
}
