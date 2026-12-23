//! A linear layer whose weights are laid out in the order the CPU reads them.

use ocelotl_core::Result;

use super::packed_q8::PanelsQ8;
use crate::cpu_backend::CpuKernelBackend;
use crate::{CpuKernelMode, LinearSplit, kernel_err, linear_split, split_columns_by, split_rows};

/// Outputs per panel: two AVX2 registers.
pub(super) const PANEL: usize = 16;
/// Rows computed together. Six rows by two registers of sums, two of weights and
/// one input use 15 of AVX2's 16 registers.
pub(super) const ROWS: usize = 6;
/// Inputs per pass over a panel: 16 KiB of weights, half of a usual L1.
pub(super) const DEPTH: usize = 256;

/// `[out][in]` weights repacked as panels of [`PANEL`] outputs, each `[in][PANEL]`.
///
/// The general kernel takes dot products along rows of weights, so it follows
/// four streams through memory and adds up eight lanes at the end of each. This
/// one reads a panel straight through and never leaves the vector registers.
#[derive(Debug, Clone)]
pub struct PackedLinear {
    in_features: usize,
    out_features: usize,
    panels: Panels,
}

#[derive(Debug, Clone)]
enum Panels {
    /// `out_features` rounded up to a panel, times `in_features`.
    F32(Vec<f32>),
    Q8(PanelsQ8),
}

impl PackedLinear {
    pub fn new(weight_out_by_in: &[f32], in_features: usize, out_features: usize) -> Result<Self> {
        if in_features == 0
            || out_features == 0
            || out_features.checked_mul(in_features) != Some(weight_out_by_in.len())
        {
            return Err(kernel_err(format!(
                "PackedLinear: {} weights are not {out_features}x{in_features}",
                weight_out_by_in.len()
            )));
        }
        let mut panels = vec![0.0; out_features.next_multiple_of(PANEL) * in_features];
        for (out, row) in weight_out_by_in.chunks_exact(in_features).enumerate() {
            let panel = &mut panels[out / PANEL * PANEL * in_features..][..PANEL * in_features];
            for (dst, w) in panel.iter_mut().skip(out % PANEL).step_by(PANEL).zip(row) {
                *dst = *w;
            }
        }
        Ok(Self {
            in_features,
            out_features,
            panels: Panels::F32(panels),
        })
    }

    /// From raw GGUF `block_q8_0` rows, kept in 8 bits.
    pub fn from_q8_0(data: &[u8], in_features: usize, out_features: usize) -> Result<Self> {
        Ok(Self {
            in_features,
            out_features,
            panels: Panels::Q8(PanelsQ8::new(data, in_features, out_features)?),
        })
    }

    /// The raw `block_q8_0` rows, if that is what it was made from.
    pub fn to_q8_0(&self) -> Option<Vec<u8>> {
        match &self.panels {
            Panels::F32(_) => None,
            Panels::Q8(q) => Some(q.to_q8_0()),
        }
    }

    pub fn in_features(&self) -> usize {
        self.in_features
    }

    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// The weights as `[out][in]` f32, for a device upload.
    pub fn to_out_by_in(&self) -> Vec<f32> {
        let size = PANEL * self.in_features;
        match &self.panels {
            Panels::F32(panels) => (0..self.out_features)
                .flat_map(|out| {
                    let panel = &panels[out / PANEL * size..][..size];
                    panel.iter().skip(out % PANEL).step_by(PANEL).copied()
                })
                .collect(),
            Panels::Q8(q) => crate::q8_0::dequantize_rows(&q.to_q8_0()),
        }
    }

    /// `out[rows][cols]` for outputs `first..first + cols`, `first` on a panel.
    fn block_f32(
        &self,
        panels: &[f32],
        mode: CpuKernelMode,
        x: &[f32],
        first: usize,
        cols: usize,
        out: &mut [f32],
    ) {
        let n = self.in_features;
        let rows = x.len() / n;
        out.fill(0.0);
        for from in (0..n).step_by(DEPTH) {
            let depth = DEPTH.min(n - from);
            for col in (0..cols).step_by(PANEL) {
                let panel = &panels[((first + col) * n + from * PANEL)..][..depth * PANEL];
                let width = PANEL.min(cols - col);
                let mut row = 0;
                while row < rows {
                    let count = ROWS.min(rows - row);
                    let x = &x[row * n + from..];
                    let out = &mut out[row * cols + col..];
                    tile(mode, count, x, n, panel, out, cols, width);
                    row += count;
                }
            }
        }
    }
}

/// Add `count` rows times one panel to `out`, whose rows are `stride` apart.
#[allow(clippy::too_many_arguments)]
pub(super) fn tile(
    mode: CpuKernelMode,
    count: usize,
    x: &[f32],
    x_stride: usize,
    panel: &[f32],
    out: &mut [f32],
    stride: usize,
    width: usize,
) {
    let depth = panel.len() / PANEL;
    assert!((1..=ROWS).contains(&count) && (1..=PANEL).contains(&width));
    assert!(x.len() >= (count - 1) * x_stride + depth);
    assert!(out.len() >= (count - 1) * stride + width);
    let mut sums = [[0.0_f32; PANEL]; ROWS];
    match mode {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: an Avx2 backend exists only where AVX2 and FMA do, and the
        // asserts above cover every read.
        CpuKernelMode::Avx2 => unsafe {
            match count {
                1 => avx2::sums::<1>(x, x_stride, panel, &mut sums),
                2 => avx2::sums::<2>(x, x_stride, panel, &mut sums),
                3 => avx2::sums::<3>(x, x_stride, panel, &mut sums),
                4 => avx2::sums::<4>(x, x_stride, panel, &mut sums),
                5 => avx2::sums::<5>(x, x_stride, panel, &mut sums),
                _ => avx2::sums::<6>(x, x_stride, panel, &mut sums),
            }
        },
        _ => {
            for (row, sums) in sums.iter_mut().enumerate().take(count) {
                for (x, w) in x[row * x_stride..].iter().zip(panel.chunks_exact(PANEL)) {
                    sums.iter_mut().zip(w).for_each(|(s, w)| *s += x * w);
                }
            }
        }
    }
    for (row, sums) in sums.iter().enumerate().take(count) {
        let out = &mut out[row * stride..][..width];
        out.iter_mut().zip(sums).for_each(|(o, s)| *o += s);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{PANEL, ROWS};
    use std::arch::x86_64::*;

    /// # Safety
    ///
    /// The host supports AVX2 and FMA, `R <= ROWS`, and `x` holds `R` rows
    /// `stride` apart of `panel.len() / PANEL` values.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn sums<const R: usize>(
        x: &[f32],
        stride: usize,
        panel: &[f32],
        out: &mut [[f32; PANEL]; ROWS],
    ) {
        // SAFETY: the caller guarantees the features and the lengths.
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); 2]; R];
            let (x, w) = (x.as_ptr(), panel.as_ptr());
            for k in 0..panel.len() / PANEL {
                let w0 = _mm256_loadu_ps(w.add(k * PANEL));
                let w1 = _mm256_loadu_ps(w.add(k * PANEL + 8));
                for (row, acc) in acc.iter_mut().enumerate() {
                    let v = _mm256_broadcast_ss(&*x.add(row * stride + k));
                    acc[0] = _mm256_fmadd_ps(v, w0, acc[0]);
                    acc[1] = _mm256_fmadd_ps(v, w1, acc[1]);
                }
            }
            for (acc, out) in acc.iter().zip(out) {
                _mm256_storeu_ps(out.as_mut_ptr(), acc[0]);
                _mm256_storeu_ps(out.as_mut_ptr().add(8), acc[1]);
            }
        }
    }
}

impl CpuKernelBackend {
    /// `out[rows][out_features] = x[rows][in_features] · Wᵀ`.
    pub fn linear_packed(&self, x: &[f32], weight: &PackedLinear, out: &mut [f32]) -> Result<()> {
        let (n, m) = (weight.in_features, weight.out_features);
        let rows = x.len() / n;
        if x.len() % n != 0 || out.len() != rows * m {
            return Err(kernel_err(format!(
                "linear_packed: x.len()={} and out.len()={} do not fit {n} -> {m}",
                x.len(),
                out.len()
            )));
        }
        let mode = self.mode();
        let rounded = match &weight.panels {
            Panels::Q8(q) => q.round(self, x),
            Panels::F32(_) => None,
        };
        let block = |row: usize, count: usize, first: usize, cols: usize, out: &mut [f32]| {
            let x = &x[row * n..(row + count) * n];
            match &weight.panels {
                Panels::F32(p) => weight.block_f32(p, mode, x, first, cols, out),
                Panels::Q8(q) => q.block(mode, x, rounded.as_ref(), row, first, cols, out),
            }
        };
        match (self.pool(), linear_split(rows, n, m)) {
            (Some(pool), LinearSplit::Columns) => {
                // About four tasks a thread, each a whole number of panels.
                let size = m.div_ceil(pool.current_num_threads() * 4);
                let size = size.next_multiple_of(PANEL);
                split_columns_by(size, pool, rows, m, out, |first, cols, out| {
                    block(0, rows, first, cols, out);
                });
            }
            (Some(pool), LinearSplit::Rows) => {
                split_rows(pool, rows, m, out, |row, count, out| {
                    block(row, count, 0, m, out)
                });
            }
            _ => block(0, rows, 0, m, out),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_linear_matches_the_general_kernel() {
        // Rows, outputs and inputs on and off the tile, the panel and the depth.
        for (rows, n, m) in [
            (1, 1, 1),
            (5, 40, 16),
            (6, 256, 17),
            (13, 257, 640),
            (130, 640, 70),
        ] {
            let data = |len: usize, k: f32| -> Vec<f32> {
                (0..len).map(|i| (i as f32 * k).sin()).collect()
            };
            let (x, w) = (data(rows * n, 0.7), data(m * n, 1.3));
            let packed = PackedLinear::new(&w, n, m).unwrap();
            assert_eq!(packed.to_out_by_in(), w);
            let mut want = vec![0.0; rows * m];
            let scalar = CpuKernelBackend::scalar();
            scalar
                .linear_out_by_in(&x, rows, n, &w, m, None, &mut want)
                .unwrap();
            let mut backends = vec![scalar];
            for threads in [1, 6] {
                let avx2 = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Avx2, threads);
                backends.extend(avx2.ok());
            }
            for b in backends {
                let mut got = vec![f32::NAN; rows * m];
                b.linear_packed(&x, &packed, &mut got).unwrap();
                for (g, w) in got.iter().zip(&want) {
                    assert!(
                        (g - w).abs() < 1e-3,
                        "{rows}x{n}->{m} {:?}: {g} {w}",
                        b.mode()
                    );
                }
                assert!(b.linear_packed(&x, &packed, &mut got[1..]).is_err());
            }
        }
        assert!(PackedLinear::new(&[0.0; 5], 2, 3).is_err());
    }

    #[test]
    fn q8_0_weights_give_what_their_f32_values_give() {
        for (rows, n, m) in [(1, 32, 1), (5, 64, 16), (7, 544, 33), (129, 640, 70)] {
            let (raw, wide) = crate::q8_0::tests::random_q8_0(m, n, 7);
            let packed = PackedLinear::from_q8_0(&raw, n, m).unwrap();
            assert_eq!(packed.to_q8_0().unwrap(), raw);
            assert_eq!(packed.to_out_by_in(), wide);
            let x: Vec<f32> = (0..rows * n).map(|i| (i as f32 * 0.7).sin()).collect();
            let mut want = vec![0.0; rows * m];
            let scalar = CpuKernelBackend::scalar();
            scalar
                .linear_out_by_in(&x, rows, n, &wide, m, None, &mut want)
                .unwrap();
            let size = want.iter().map(|w| w * w).sum::<f32>().sqrt();
            let mut backends = vec![(scalar, 1e-6)];
            for threads in [1, 6] {
                // Inputs rounded to 8 bits, where the host has VNNI.
                let avx2 = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Avx2, threads);
                backends.extend(avx2.ok().map(|b| (b, 0.01)));
            }
            for (b, limit) in backends {
                let mut got = vec![f32::NAN; rows * m];
                b.linear_packed(&x, &packed, &mut got).unwrap();
                let error: f32 = got.iter().zip(&want).map(|(g, w)| (g - w).powi(2)).sum();
                let error = error.sqrt() / size;
                assert!(error < limit, "{rows}x{n}->{m} {:?}: {error}", b.mode());
            }
        }
        assert!(PackedLinear::from_q8_0(&[0; 34], 31, 1).is_err());
        assert!(PackedLinear::from_q8_0(&[0; 33], 32, 1).is_err());
    }

    #[test]
    fn rounded_inputs_match_ggml_and_the_integer_sums_are_exact() {
        // The same sums done one at a time in i32, from ggml's own rounding.
        let (rows, n, m) = (13, 96, 35);
        let (raw, _) = crate::q8_0::tests::random_q8_0(m, n, 11);
        let mut x: Vec<f32> = (0..rows * n)
            .map(|i| (i as f32 * 1.7).sin() * 9.0)
            .collect();
        // A silent block, and both ends of the range.
        x[..32].fill(0.0);
        x[32..64].fill(-9.0);
        x[64..96].fill(9.0);
        let Ok(b) = CpuKernelBackend::with_mode(CpuKernelMode::Avx2) else {
            return;
        };
        let packed = PackedLinear::from_q8_0(&raw, n, m).unwrap();
        let Panels::Q8(q) = &packed.panels else {
            unreachable!()
        };
        if q.round(&b, &x).is_none() {
            return;
        }
        let mut got = vec![0.0; rows * m];
        b.linear_packed(&x, &packed, &mut got).unwrap();
        let xq = crate::q8_0::quantize_activations_q8_0(&x);
        let scale = |b: &[u8]| half::f16::from_le_bytes([b[0], b[1]]).to_f32();
        for row in 0..rows {
            for out in 0..m {
                let a = xq[row * n / 32 * 34..].chunks_exact(34);
                let w = raw[out * n / 32 * 34..].chunks_exact(34);
                let want = a.zip(w).take(n / 32).fold(0.0_f32, |total, (a, w)| {
                    let pairs = a[2..].iter().zip(&w[2..]);
                    let sum: i32 = pairs
                        .map(|(a, w)| *a as i8 as i32 * (*w as i8 as i32))
                        .sum();
                    (sum as f32).mul_add(scale(w) * scale(a), total)
                });
                assert_eq!(got[row * m + out], want, "row {row} output {out}");
            }
        }
    }
}
