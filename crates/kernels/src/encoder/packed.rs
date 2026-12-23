//! A linear layer whose weights are laid out in the order the CPU reads them.

use ocelotl_core::Result;

use crate::cpu_backend::CpuKernelBackend;
use crate::{CpuKernelMode, LinearSplit, kernel_err, linear_split, split_columns_by, split_rows};

/// Outputs per panel: two AVX2 registers.
const PANEL: usize = 16;
/// Rows computed together. Six rows by two registers of sums, two of weights and
/// one input use 15 of AVX2's 16 registers.
const ROWS: usize = 6;
/// Inputs per pass over a panel: 16 KiB of weights, half of a usual L1.
const DEPTH: usize = 256;

/// `[out][in]` weights repacked as panels of [`PANEL`] outputs, each `[in][PANEL]`.
///
/// The general kernel takes dot products along rows of weights, so it follows
/// four streams through memory and adds up eight lanes at the end of each. This
/// one reads a panel straight through and never leaves the vector registers.
#[derive(Debug, Clone)]
pub struct PackedLinear {
    in_features: usize,
    out_features: usize,
    /// `out_features` rounded up to a panel, times `in_features`.
    panels: Vec<f32>,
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
            panels,
        })
    }

    pub fn in_features(&self) -> usize {
        self.in_features
    }

    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// The weights as they were given, for a device upload.
    pub fn to_out_by_in(&self) -> Vec<f32> {
        let size = PANEL * self.in_features;
        (0..self.out_features)
            .flat_map(|out| {
                let panel = &self.panels[out / PANEL * size..][..size];
                panel.iter().skip(out % PANEL).step_by(PANEL).copied()
            })
            .collect()
    }

    /// `out[rows][cols]` for outputs `first..first + cols`, `first` on a panel.
    fn block(&self, mode: CpuKernelMode, x: &[f32], first: usize, cols: usize, out: &mut [f32]) {
        let n = self.in_features;
        let rows = x.len() / n;
        out.fill(0.0);
        for from in (0..n).step_by(DEPTH) {
            let depth = DEPTH.min(n - from);
            for col in (0..cols).step_by(PANEL) {
                let panel = &self.panels[((first + col) * n + from * PANEL)..][..depth * PANEL];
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
fn tile(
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
        match (self.pool(), linear_split(rows, n, m)) {
            (Some(pool), LinearSplit::Columns) => {
                // About four tasks a thread, each a whole number of panels.
                let block = m.div_ceil(pool.current_num_threads() * 4);
                let block = block.next_multiple_of(PANEL);
                split_columns_by(block, pool, rows, m, out, |first, cols, out| {
                    weight.block(mode, x, first, cols, out);
                });
            }
            (Some(pool), LinearSplit::Rows) => split_rows(pool, rows, m, out, |row, count, out| {
                weight.block(mode, &x[row * n..(row + count) * n], 0, m, out);
            }),
            _ => weight.block(mode, x, 0, m, out),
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
}
