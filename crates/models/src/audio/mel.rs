//! The Slaney-scale mel filterbank (librosa's default, `htk=False`,
//! `norm="slaney"`), and a sparse form of any filterbank.
//!
//! Only the Slaney scale and Slaney area normalization exist here because both
//! speech models use them; an HTK variant belongs here once a model needs it.

const SLANEY_LOG_STEP: f32 = 1.856_298 / 27.0;
const F_SP: f32 = 200.0 / 3.0;
const MIN_LOG_HZ: f32 = 1000.0;
const MIN_LOG_MEL: f32 = MIN_LOG_HZ / F_SP;

fn hz_to_slaney_mel(hz: f32) -> f32 {
    if hz >= MIN_LOG_HZ {
        MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / SLANEY_LOG_STEP
    } else {
        hz / F_SP
    }
}

fn slaney_mel_to_hz(mel: f32) -> f32 {
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (SLANEY_LOG_STEP * (mel - MIN_LOG_MEL)).exp()
    } else {
        mel * F_SP
    }
}

/// `n_mels` triangles over `n_fft / 2 + 1` FFT bins from 0 Hz to Nyquist,
/// evenly spaced on the Slaney mel scale, each area-normalized by
/// `2 / (right - left)`. Row `m` is the weights of mel band `m`.
pub fn slaney_mel_filterbank(sample_rate_hz: u32, n_fft: usize, n_mels: usize) -> Vec<Vec<f32>> {
    let bins = n_fft / 2 + 1;
    let min_mel = hz_to_slaney_mel(0.0);
    let max_mel = hz_to_slaney_mel((sample_rate_hz / 2) as f32);
    let mel_step = (max_mel - min_mel) / ((n_mels + 1) as f32);
    let points = (0..n_mels + 2)
        .map(|idx| slaney_mel_to_hz(min_mel + mel_step * (idx as f32)))
        .collect::<Vec<_>>();
    (0..n_mels)
        .map(|mel_idx| {
            let (left, center, right) = (points[mel_idx], points[mel_idx + 1], points[mel_idx + 2]);
            (0..bins)
                .map(|bin_idx| {
                    let hz = (bin_idx as f32) * (sample_rate_hz as f32) / (n_fft as f32);
                    let weight = if hz <= left || hz >= right {
                        0.0
                    } else if hz <= center {
                        (hz - left) / (center - left)
                    } else {
                        (right - hz) / (right - center)
                    };
                    weight * (2.0 / (right - left))
                })
                .collect()
        })
        .collect()
}

/// A filterbank cut to each band's non-zero span.
#[derive(Debug, Clone)]
pub struct SparseFilterbank {
    /// Per band: the first non-zero bin and the weights from there to the last.
    bands: Vec<(usize, Vec<f32>)>,
}

impl SparseFilterbank {
    /// Keep, per band, the bins from its first to its last non-zero weight.
    pub fn from_dense(dense: &[Vec<f32>]) -> Self {
        let bands = dense
            .iter()
            .map(|band| {
                let first = band.iter().position(|w| *w != 0.0);
                let last = band.iter().rposition(|w| *w != 0.0);
                match (first, last) {
                    (Some(a), Some(b)) => (a, band[a..=b].to_vec()),
                    _ => (0, Vec::new()),
                }
            })
            .collect();
        Self { bands }
    }

    pub fn bands(&self) -> usize {
        self.bands.len()
    }

    /// The first non-zero bin of `band` and its weights from there.
    pub fn span(&self, band: usize) -> (usize, &[f32]) {
        let (start, w) = &self.bands[band];
        (*start, w)
    }

    /// `sum_k power[k] * weight[k]` for `band`, accumulated in f64 in
    /// ascending `k`. The dense sum adds the same terms in the same order plus
    /// exact zeros, so this is bit-identical to it.
    pub fn energy_f64(&self, band: usize, power: &[f32]) -> f32 {
        let (start, weights) = self.span(band);
        let mut acc = 0.0_f64;
        for (p, w) in power[start..].iter().zip(weights) {
            acc += (*p as f64) * (*w as f64);
        }
        acc as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slaney_scale_is_linear_below_1khz_and_logarithmic_above() {
        assert_eq!(hz_to_slaney_mel(0.0), 0.0);
        assert!((hz_to_slaney_mel(1000.0) - 15.0).abs() < 1e-5);
        // One octave above 1 kHz is ln(2) / step mel.
        let octave = hz_to_slaney_mel(2000.0) - hz_to_slaney_mel(1000.0);
        assert!((octave - std::f32::consts::LN_2 / SLANEY_LOG_STEP).abs() < 1e-4);
        for hz in [0.0_f32, 400.0, 1000.0, 3000.0, 8000.0] {
            assert!((slaney_mel_to_hz(hz_to_slaney_mel(hz)) - hz).abs() < 1e-2 * hz.max(1.0));
        }
    }

    #[test]
    fn every_triangle_has_unit_area_in_hz() {
        // Slaney normalization (`2 / (right - left)` on a unit-height
        // triangle) makes each band's area exactly 1 in Hz. Sampled on a grid
        // of spacing h, a triangle of width W sums to within about h / W of
        // that. On a 65536-point grid at 16 kHz, h = 0.244 Hz and the
        // narrowest of 128 bands is about 60 Hz wide, so h / W < 0.5%: every
        // band must be within 1%.
        let n_fft = 65_536;
        let h = 16_000.0 / n_fft as f32;
        for (m, band) in slaney_mel_filterbank(16_000, n_fft, 128).iter().enumerate() {
            let area: f32 = band.iter().sum::<f32>() * h;
            assert!((area - 1.0).abs() < 0.01, "band {m} area {area}");
        }
    }

    #[test]
    fn sparse_energy_is_bit_identical_to_the_dense_sum() {
        let dense = slaney_mel_filterbank(16_000, 512, 128);
        let sparse = SparseFilterbank::from_dense(&dense);
        let power: Vec<f32> = (0..257)
            .map(|k| ((k * 37 % 101) as f32 + 0.5) * 1e-3)
            .collect();
        for (m, band) in dense.iter().enumerate() {
            let want = power
                .iter()
                .zip(band)
                .map(|(p, w)| (*p as f64) * (*w as f64))
                .sum::<f64>() as f32;
            assert_eq!(
                sparse.energy_f64(m, &power).to_bits(),
                want.to_bits(),
                "band {m}"
            );
            let nonzero: Vec<usize> = (0..band.len()).filter(|&k| band[k] != 0.0).collect();
            let (start, w) = sparse.span(m);
            assert_eq!(start, nonzero[0]);
            assert_eq!(start + w.len() - 1, *nonzero.last().unwrap());
        }
    }
}
