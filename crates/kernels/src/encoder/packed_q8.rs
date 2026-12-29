//! [`super::PackedLinear`]'s layout for ggml `block_q8_0` weights.
//!
//! With VNNI the inputs are rounded to 8 bits as well, in ggml's blocks of 32,
//! and multiplied as bytes: 32 products an instruction against 8 for f32.
//! Without it the weights are widened to f32 a panel at a time and the inputs
//! stay f32, so the two paths differ by the rounding of the inputs.

use half::f16;
use ocelotl_core::Result;
#[cfg(target_arch = "x86_64")]
use rayon::prelude::*;

use super::packed::{DEPTH, PANEL, tile};
use crate::cpu_backend::CpuKernelBackend;
use crate::q8_0::{Q8_0_BLOCK_BYTES, QK8_0};
use crate::{CpuKernelMode, kernel_err};

/// Inputs multiplied together by one VNNI lane.
const GROUP: usize = 4;
const GROUPS: usize = QK8_0 / GROUP;
/// Rows computed together: twelve registers of sums and one input, of 16.
#[cfg(target_arch = "x86_64")]
const ROWS: usize = 6;

/// 32 inputs by [`PANEL`] outputs.
#[derive(Debug, Clone)]
#[repr(C)]
struct Block {
    scales: [f32; PANEL],
    /// `-128 * sum(q)` per output. VNNI wants one side unsigned, so inputs are
    /// stored 128 too high, and this takes it off again.
    offsets: [i32; PANEL],
    /// Per group of four inputs, four bytes for each output.
    q: [[i8; PANEL * GROUP]; GROUPS],
}

#[derive(Debug, Clone)]
pub(super) struct PanelsQ8 {
    in_features: usize,
    out_features: usize,
    /// Panel by panel, `in_features / 32` blocks each.
    blocks: Vec<Block>,
}

/// A batch of inputs rounded to 8 bits: ggml's `quantize_row_q8_0`.
pub(super) struct InputsQ8 {
    /// Each value plus 128.
    q: Vec<u8>,
    /// One scale per block of 32.
    scales: Vec<f32>,
}

impl PanelsQ8 {
    /// From raw `[out][in]` GGUF rows.
    pub(super) fn new(data: &[u8], in_features: usize, out_features: usize) -> Result<Self> {
        let depth = in_features / QK8_0;
        let expected = depth
            .checked_mul(Q8_0_BLOCK_BYTES)
            .and_then(|row| row.checked_mul(out_features));
        if in_features == 0
            || out_features == 0
            || in_features % QK8_0 != 0
            || expected != Some(data.len())
        {
            return Err(kernel_err(format!(
                "PackedLinear: {} bytes are not {out_features}x{in_features} in Q8_0",
                data.len()
            )));
        }
        let empty = Block {
            scales: [0.0; PANEL],
            offsets: [0; PANEL],
            q: [[0; PANEL * GROUP]; GROUPS],
        };
        let mut blocks = vec![empty; out_features.div_ceil(PANEL) * depth];
        for (i, raw) in data.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
            let (out, k) = (i / depth, i % depth);
            let block = &mut blocks[out / PANEL * depth + k];
            let lane = out % PANEL;
            block.scales[lane] = f16::from_le_bytes([raw[0], raw[1]]).to_f32();
            for (j, b) in raw[2..].iter().enumerate() {
                let q = *b as i8;
                block.q[j / GROUP][lane * GROUP + j % GROUP] = q;
                block.offsets[lane] -= 128 * i32::from(q);
            }
        }
        Ok(Self {
            in_features,
            out_features,
            blocks,
        })
    }

    /// The raw rows it was made from.
    pub(super) fn to_q8_0(&self) -> Vec<u8> {
        let depth = self.in_features / QK8_0;
        let mut data = Vec::with_capacity(self.out_features * depth * Q8_0_BLOCK_BYTES);
        for out in 0..self.out_features {
            let lane = out % PANEL;
            for block in &self.blocks[out / PANEL * depth..][..depth] {
                data.extend(f16::from_f32(block.scales[lane]).to_le_bytes());
                for group in &block.q {
                    data.extend(group[lane * GROUP..][..GROUP].iter().map(|q| *q as u8));
                }
            }
        }
        data
    }

    /// `out[rows][cols]` for outputs `first..first + cols`, `first` on a panel.
    /// `x` starts at `first_row` of the call, and `inputs` is [`Self::round`] of all
    /// its rows, where VNNI is used.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn block(
        &self,
        mode: CpuKernelMode,
        x: &[f32],
        inputs: Option<&InputsQ8>,
        first_row: usize,
        first: usize,
        cols: usize,
        out: &mut [f32],
    ) {
        out.fill(0.0);
        let depth = self.in_features / QK8_0;
        for col in (0..cols).step_by(PANEL) {
            let panel = &self.blocks[(first + col) / PANEL * depth..][..depth];
            let width = PANEL.min(cols - col);
            match inputs {
                #[cfg(target_arch = "x86_64")]
                Some(inputs) => {
                    let rows = x.len() / self.in_features;
                    vnni::panel(panel, inputs, first_row, rows, &mut out[col..], cols, width);
                }
                _ => self.widened(mode, x, panel, &mut out[col..], cols, width),
            }
        }
    }

    /// One panel by way of f32 weights.
    fn widened(
        &self,
        mode: CpuKernelMode,
        x: &[f32],
        panel: &[Block],
        out: &mut [f32],
        stride: usize,
        width: usize,
    ) {
        const BLOCKS: usize = DEPTH / QK8_0;
        let n = self.in_features;
        let rows = x.len() / n;
        let mut wide = [0.0_f32; DEPTH * PANEL];
        for (i, blocks) in panel.chunks(BLOCKS).enumerate() {
            for (block, wide) in blocks.iter().zip(wide.chunks_exact_mut(QK8_0 * PANEL)) {
                for (j, row) in wide.chunks_exact_mut(PANEL).enumerate() {
                    let group = &block.q[j / GROUP];
                    for (lane, w) in row.iter_mut().enumerate() {
                        *w = f32::from(group[lane * GROUP + j % GROUP]) * block.scales[lane];
                    }
                }
            }
            let wide = &wide[..blocks.len() * QK8_0 * PANEL];
            for row in (0..rows).step_by(super::packed::ROWS) {
                let count = super::packed::ROWS.min(rows - row);
                let x = &x[row * n + i * DEPTH..];
                tile(
                    mode,
                    count,
                    x,
                    n,
                    wide,
                    &mut out[row * stride..],
                    stride,
                    width,
                );
            }
        }
    }

    /// The rows of `x` rounded for [`Self::block`], or nothing without VNNI.
    pub(super) fn round(&self, kernels: &CpuKernelBackend, x: &[f32]) -> Option<InputsQ8> {
        #[cfg(target_arch = "x86_64")]
        if kernels.rounds_q8_inputs() {
            return Some(InputsQ8::new(kernels, x));
        }
        let _ = (kernels, x);
        None
    }
}

impl CpuKernelBackend {
    /// Whether [`Self::linear_packed`] rounds the inputs of a Q8_0 layer to 8 bits too.
    /// It does with AVX2 and VNNI. Otherwise it widens the weights and the inputs stay f32.
    pub fn rounds_q8_inputs(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        return self.mode() == CpuKernelMode::Avx2 && vnni::encoding().is_some();
        #[cfg(not(target_arch = "x86_64"))]
        false
    }
}

#[cfg(target_arch = "x86_64")]
impl InputsQ8 {
    fn new(kernels: &CpuKernelBackend, x: &[f32]) -> Self {
        let mut q = vec![0; x.len()];
        let mut scales = vec![0.0; x.len() / QK8_0];
        let run = |q: &mut [u8], scales: &mut [f32], x: &[f32]| {
            // SAFETY: the caller found VNNI, which it looks for after AVX2.
            unsafe { vnni::round(x, q, scales) }
        };
        // 64 blocks is a few microseconds of work, not worth a dispatch.
        const PART: usize = 64;
        if kernels.pool().is_none() || scales.len() <= PART {
            run(&mut q, &mut scales, x);
        } else {
            kernels.install(|| {
                q.par_chunks_mut(PART * QK8_0)
                    .zip(scales.par_chunks_mut(PART))
                    .zip(x.par_chunks(PART * QK8_0))
                    .for_each(|((q, scales), x)| run(q, scales, x));
            });
        }
        Self { q, scales }
    }
}

#[cfg(target_arch = "x86_64")]
mod vnni {
    use super::{Block, GROUPS, InputsQ8, PANEL, QK8_0, ROWS, f16};
    use std::arch::asm;
    use std::arch::x86_64::*;
    use std::sync::OnceLock;

    /// The two encodings of the same instruction.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum Encoding {
        /// AVX-512 VNNI on 256-bit registers.
        Evex,
        /// AVX-VNNI, on processors without AVX-512.
        Vex,
    }

    /// What this processor has, or `None`.
    pub(super) fn encoding() -> Option<Encoding> {
        static FOUND: OnceLock<Option<Encoding>> = OnceLock::new();
        *FOUND.get_or_init(|| {
            if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
                return None;
            }
            if is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl") {
                return Some(Encoding::Evex);
            }
            // SAFETY: CPUID exists on every x86_64. Leaf 7 is there because
            // AVX2 is reported in it, and its first value is the last subleaf.
            #[allow(unused_unsafe)] // Unsafe on our oldest Rust, safe on newer.
            let vex =
                unsafe { __cpuid_count(7, 0).eax >= 1 && __cpuid_count(7, 1).eax & (1 << 4) != 0 };
            vex.then_some(Encoding::Vex)
        })
    }

    /// `sum + x · w`, four unsigned by signed bytes to each 32-bit lane.
    ///
    /// The intrinsics for this need Rust 1.89 and this workspace builds on 1.85.
    ///
    /// # Safety
    ///
    /// The host has AVX2 and the VNNI encoding asked for.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot<const VEX: bool>(mut sum: __m256i, x: __m256i, w: __m256i) -> __m256i {
        // SAFETY: a register-only instruction the caller says the host has.
        unsafe {
            if VEX {
                asm!("{{vex}} vpdpbusd {s}, {x}, {w}", s = inout(ymm_reg) sum, x = in(ymm_reg) x,
                    w = in(ymm_reg) w, options(pure, nomem, nostack, preserves_flags));
            } else {
                asm!("vpdpbusd {s}, {x}, {w}", s = inout(ymm_reg) sum, x = in(ymm_reg) x,
                    w = in(ymm_reg) w, options(pure, nomem, nostack, preserves_flags));
            }
        }
        sum
    }

    /// ggml's rounding of `x` to 8 bits, a scale for each 32, plus 128.
    ///
    /// # Safety
    ///
    /// The host has AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn round(x: &[f32], q: &mut [u8], scales: &mut [f32]) {
        let blocks = x.chunks_exact(QK8_0).zip(q.chunks_exact_mut(QK8_0));
        for ((x, q), scale) in blocks.zip(scales) {
            let max = x.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            // ggml stores the scale as f16 but rounds with the exact one.
            *scale = f16::from_f32(max / 127.0).to_f32();
            let inverse = if max == 0.0 { 0.0 } else { 127.0 / max };
            for (q, x) in q.iter_mut().zip(x) {
                // Adding 1.5 * 2^23 rounds to the nearest integer, ties to
                // even, and leaves it in the low bits.
                let rounded = (x * inverse + 12_582_912.0).to_bits() as u8;
                *q = rounded.wrapping_add(128);
            }
        }
    }

    /// Add `rows` rows from `first` times one panel to `out`.
    pub(super) fn panel(
        blocks: &[Block],
        inputs: &InputsQ8,
        first: usize,
        rows: usize,
        out: &mut [f32],
        stride: usize,
        width: usize,
    ) {
        // Blocks per pass: 10 KiB of weights, inside L1.
        const PASS: usize = 16;
        let encoding = encoding().expect("inputs are rounded only where VNNI is");
        let depth = blocks.len();
        assert!(inputs.scales.len() >= (first + rows) * depth);
        assert!(inputs.q.len() >= (first + rows) * depth * QK8_0);
        for (pass, blocks) in blocks.chunks(PASS).enumerate() {
            for row in (0..rows).step_by(ROWS) {
                let count = ROWS.min(rows - row);
                let mut sums = [[0.0_f32; PANEL]; ROWS];
                let at = |r: usize| (first + row + r) * depth + pass * PASS;
                let q: [&[u8]; ROWS] = std::array::from_fn(|r| {
                    &inputs.q[at(r.min(count - 1)) * QK8_0..][..blocks.len() * QK8_0]
                });
                let scales: [&[f32]; ROWS] =
                    std::array::from_fn(|r| &inputs.scales[at(r.min(count - 1))..][..blocks.len()]);
                macro_rules! run {
                    ($($n:literal)*) => {
                        match (count, encoding) {
                            $(
                                // SAFETY: `encoding` is what the host has, and
                                // every slice covers `blocks`.
                                ($n, Encoding::Evex) => unsafe {
                                    tile::<$n, false>(blocks, &q, &scales, &mut sums)
                                },
                                // SAFETY: as above.
                                ($n, Encoding::Vex) => unsafe {
                                    tile::<$n, true>(blocks, &q, &scales, &mut sums)
                                },
                            )*
                            _ => unreachable!("one to six rows"),
                        }
                    };
                }
                run!(1 2 3 4 5 6);
                for (r, sums) in sums.iter().enumerate().take(count) {
                    let out = &mut out[(row + r) * stride..][..width];
                    out.iter_mut().zip(sums).for_each(|(o, s)| *o += s);
                }
            }
        }
    }

    /// `R` rows by one panel over `blocks`.
    ///
    /// # Safety
    ///
    /// The host has AVX2, FMA and the encoding `VEX` names, and each of the
    /// first `R` slices covers every block.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn tile<const R: usize, const VEX: bool>(
        blocks: &[Block],
        q: &[&[u8]; ROWS],
        scales: &[&[f32]; ROWS],
        out: &mut [[f32; PANEL]; ROWS],
    ) {
        // SAFETY: the caller guarantees the features and lengths; every offset
        // stays inside a block or inside its 32 inputs.
        unsafe {
            let mut total = [[_mm256_setzero_ps(); 2]; R];
            for (b, block) in blocks.iter().enumerate() {
                let offsets = block.offsets.as_ptr().cast::<__m256i>();
                let start = [
                    _mm256_loadu_si256(offsets),
                    _mm256_loadu_si256(offsets.add(1)),
                ];
                let mut sum = [start; R];
                for g in 0..GROUPS {
                    let w = block.q[g].as_ptr().cast::<__m256i>();
                    let (w0, w1) = (_mm256_loadu_si256(w), _mm256_loadu_si256(w.add(1)));
                    for (r, sum) in sum.iter_mut().enumerate() {
                        let four = q[r].as_ptr().add(b * QK8_0 + g * 4).cast::<i32>();
                        let x = _mm256_set1_epi32(four.read_unaligned());
                        sum[0] = dot::<VEX>(sum[0], x, w0);
                        sum[1] = dot::<VEX>(sum[1], x, w1);
                    }
                }
                let s = block.scales.as_ptr();
                let s = [_mm256_loadu_ps(s), _mm256_loadu_ps(s.add(8))];
                for (r, (sum, total)) in sum.iter().zip(&mut total).enumerate() {
                    let scale = _mm256_set1_ps(*scales[r].get_unchecked(b));
                    for half in 0..2 {
                        let value = _mm256_cvtepi32_ps(sum[half]);
                        let by = _mm256_mul_ps(s[half], scale);
                        total[half] = _mm256_fmadd_ps(value, by, total[half]);
                    }
                }
            }
            for (total, out) in total.iter().zip(out) {
                _mm256_storeu_ps(out.as_mut_ptr(), total[0]);
                _mm256_storeu_ps(out.as_mut_ptr().add(8), total[1]);
            }
        }
    }
}
