//! What Sortformer hears: log-mel, with NeMo's framing and the model's own
//! filterbank.
//!
//! The transform is [`crate::audio::nemo`], shared with Parakeet. Four things differ
//! from Parakeet, read off NeMo's `FilterbankFeatures` and the released
//! configuration:
//!
//! - the audio is padded with **silence**, not with its reflection;
//! - `samples / 160` frames count. The transform has room for one more, centred on
//!   the end of the audio, which NeMo blanks;
//! - nothing is normalized (`normalize: NA`);
//! - the filterbank is the one in the model file. It is the Slaney table rounded to
//!   bfloat16, up to 0.4% from [`crate::audio::slaney_mel_filterbank`].

use ocelotl_core::{InvalidRequestError, OcelotlError, Result};
use ocelotl_kernels::KernelBackend;

use crate::audio::SparseFilterbank;
use crate::audio::nemo::{self, FFT_BINS, HOP_LENGTH, N_FFT};

pub const MEL_BANDS: usize = 128;

/// Log-mel, `values[frame * MEL_BANDS + band]`, a frame every 10 ms.
#[derive(Debug, Clone, PartialEq)]
pub struct LogMel {
    pub frames: usize,
    pub values: Vec<f32>,
}

/// Turns 16 kHz mono audio into [`LogMel`].
#[derive(Debug, Clone)]
pub struct FrontEnd {
    filters: SparseFilterbank,
}

impl FrontEnd {
    /// `filterbank` is `preprocessor.fb` of the model file, `[band][bin]`.
    pub fn new(filterbank: &[f32]) -> Result<Self> {
        if filterbank.len() != MEL_BANDS * FFT_BINS {
            return Err(invalid(format!(
                "a filterbank of {} weights, not {MEL_BANDS} bands of {FFT_BINS}",
                filterbank.len()
            )));
        }
        let usable = |w: &f32| w.is_finite() && *w >= 0.0;
        let bands: Vec<Vec<f32>> = filterbank
            .chunks_exact(FFT_BINS)
            .map(<[f32]>::to_vec)
            .collect();
        for (band, weights) in bands.iter().enumerate() {
            if !weights.iter().all(usable) || weights.iter().all(|w| *w == 0.0) {
                return Err(invalid(format!(
                    "band {band} of the filterbank is not usable"
                )));
            }
        }
        Ok(Self {
            filters: SparseFilterbank::from_dense(&bands),
        })
    }

    /// The log-mel of a whole recording. Under 160 samples there are no frames.
    ///
    /// Frames are computed on the thread pool of `kernels` if it has one, with bit
    /// for bit the same result.
    pub fn log_mel(&self, audio: &[f32], kernels: &dyn KernelBackend) -> Result<LogMel> {
        let frames = audio.len() / HOP_LENGTH;
        // Half a transform of silence before the audio, so that a frame is centred on
        // its place. `nemo::log_mel` reads silence past the end by itself.
        let mut padded = vec![0.0; N_FFT / 2];
        padded.extend(nemo::pre_emphasized(audio, "Sortformer")?);
        let values = nemo::log_mel(&padded, frames, &self.filters, kernels.cpu_thread_pool())?;
        Ok(LogMel { frames, values })
    }
}

fn invalid(message: String) -> OcelotlError {
    OcelotlError::InvalidRequest(InvalidRequestError {
        field: "preprocessor.fb".into(),
        message,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_filterbank_that_cannot_be_right_is_refused() {
        let good = vec![0.5; MEL_BANDS * FFT_BINS];
        assert!(FrontEnd::new(&good).is_ok());
        assert!(FrontEnd::new(&good[1..]).is_err());
        let mut not_a_number = good.clone();
        not_a_number[3 * FFT_BINS] = f32::NAN;
        let mut deaf = good;
        deaf[7 * FFT_BINS..8 * FFT_BINS].fill(0.0);
        for (bank, band) in [(not_a_number, "band 3"), (deaf, "band 7")] {
            let error = FrontEnd::new(&bank).unwrap_err().to_string();
            assert!(error.contains(band), "{error}");
        }
    }
}
