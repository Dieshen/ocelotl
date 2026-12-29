//! Whole-sequence CPU stages for models that run one long pass and stop, such
//! as text embedders.
//!
//! These sit beside the general kernels and do not replace them. The general
//! ones are held to bit-exact agreement with other implementations; here
//! attention and SiLU use a vectorized `exp` and agree within a few ulp.
//! The norms, RoPE and both GELUs return exactly what the general kernels return.
//!
//! Every stage splits by row over the backend's pool. Wrap a whole forward in
//! [`CpuKernelBackend::install`] so the stages do not each wake the pool from
//! outside.

mod packed;
mod packed_q8;

use std::sync::OnceLock;

use ocelotl_core::Result;
use rayon::prelude::*;

use crate::cpu_backend::CpuKernelBackend;
use crate::{CpuKernelMode, kernel_err, linear_out_by_in_chunk, mlp, rmsnorm, rope};

pub use packed::PackedLinear;

/// Values below which a stage stays on the calling thread. Chosen, not
/// measured as a crossover: a few microseconds of work, one dispatch's worth.
const MIN_PARALLEL_VALUES: usize = 1 << 14;

/// Shape of [`CpuKernelBackend::attention_full`]. `q` is `[rows][q_heads *
/// head_dim]`; `k` and `v` are `[past + rows][kv_heads * head_dim]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FullAttentionShape {
    pub rows: usize,
    /// Rows of `k` and `v` from before the first row of `q`, as a cache holds.
    pub past: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Each row sees itself and earlier rows only; otherwise every row.
    pub causal: bool,
    /// With `causal`, a row sees at most this many rows, itself included.
    /// `None` sees every earlier row. Without `causal` it must be `None`.
    pub window: Option<usize>,
    pub scale: f32,
}

/// Cosines and sines for the position of every row, computed once per forward.
#[derive(Debug, Clone)]
pub struct RopeTables {
    head_dim: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl FullAttentionShape {
    /// Heads that divide, and a window only where one has a meaning.
    pub(crate) fn is_valid(&self) -> bool {
        self.head_dim != 0
            && self.q_heads != 0
            && self.kv_heads != 0
            && self.q_heads % self.kv_heads == 0
            && self.window.is_none_or(|w| self.causal && w != 0)
    }
}

impl RopeTables {
    /// For texts of these lengths laid end to end, each starting at position 0.
    pub fn new(head_dim: usize, lengths: &[usize], theta: f32) -> Result<Self> {
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(kernel_err(format!(
                "RopeTables head_dim must be even and positive, got {head_dim}"
            )));
        }
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        for position in 0..lengths.iter().copied().max().unwrap_or(0) {
            let (c, s) = rope::rope_trig_tables(head_dim, position, theta);
            cos.extend(c);
            sin.extend(s);
        }
        if let [_] = lengths {
            return Ok(Self { head_dim, cos, sin });
        }
        let lay = |t: &[f32]| -> Vec<f32> {
            let texts = lengths.iter().flat_map(|n| &t[..n * head_dim / 2]);
            texts.copied().collect()
        };
        Ok(Self {
            head_dim,
            cos: lay(&cos),
            sin: lay(&sin),
        })
    }
}

impl CpuKernelBackend {
    /// Run `work` on the backend's pool, or here when it has none.
    pub fn install<R: Send>(&self, work: impl FnOnce() -> R + Send) -> R {
        match self.pool() {
            Some(pool) => pool.install(work),
            None => work(),
        }
    }

    /// Give `work` each block of rows of `out`, with the index of its first.
    fn for_row_blocks(
        &self,
        out: &mut [f32],
        width: usize,
        work: impl Fn(usize, &mut [f32]) + Sync,
    ) {
        if out.is_empty() {
            return;
        }
        let rows = out.len() / width;
        if self.pool().is_none() || out.len() < MIN_PARALLEL_VALUES {
            return work(0, out);
        }
        let block = rows.div_ceil(self.num_threads() * 2);
        self.install(|| {
            out.par_chunks_mut(block * width)
                .enumerate()
                .for_each(|(i, chunk)| work(i * block, chunk));
        });
    }

    /// [`rmsnorm::rmsnorm`] over the pool, bit for bit.
    pub fn rmsnorm_rows(
        &self,
        x: &[f32],
        hidden: usize,
        weight: &[f32],
        epsilon: f32,
        out: &mut [f32],
    ) -> Result<()> {
        // Validates everything a block could fail on, on no rows.
        rmsnorm::rmsnorm(&[], 0, hidden, weight, epsilon, &mut [])?;
        if x.len() != out.len() || x.len() % hidden != 0 {
            return Err(kernel_err(format!(
                "rmsnorm_rows: x.len()={} and out.len()={} must be equal multiples of {hidden}",
                x.len(),
                out.len()
            )));
        }
        self.for_row_blocks(out, hidden, |row, chunk| {
            let from = row * hidden;
            let x = &x[from..from + chunk.len()];
            rmsnorm::rmsnorm(x, chunk.len() / hidden, hidden, weight, epsilon, chunk)
                .expect("shapes were validated above");
        });
        Ok(())
    }

    /// [`crate::layer_norm_scalar`] over the pool, bit for bit.
    pub fn layer_norm_rows(
        &self,
        x: &[f32],
        weight: &[f32],
        bias: &[f32],
        epsilon: f32,
        out: &mut [f32],
    ) -> Result<()> {
        let hidden = weight.len();
        if hidden == 0 || bias.len() != hidden || x.len() != out.len() || x.len() % hidden != 0 {
            return Err(kernel_err(format!(
                "layer_norm_rows: x={}, out={}, weight={hidden} and bias={} do not fit",
                x.len(),
                out.len(),
                bias.len()
            )));
        }
        self.for_row_blocks(out, hidden, |row, chunk| {
            let x = &x[row * hidden..][..chunk.len()];
            let rows = chunk.len() / hidden;
            crate::layer_norm_scalar(x, rows, hidden, weight, bias, epsilon, chunk);
        });
        Ok(())
    }

    /// [`crate::activation::gelu_erf_inplace`] over the pool.
    pub fn gelu_erf_rows(&self, x: &mut [f32]) {
        self.for_row_blocks(x, 1, |_, chunk| crate::activation::gelu_erf_inplace(chunk));
    }

    /// Rotate `[rows][heads * head_dim]` in place, row `i` at position `i`.
    /// The arithmetic of [`rope::rope_apply_inplace`], bit for bit.
    pub fn rope_rows(&self, x: &mut [f32], heads: usize, tables: &RopeTables) -> Result<()> {
        let (hd, half) = (tables.head_dim, tables.head_dim / 2);
        let width = heads * hd;
        if width == 0 || x.len() % width != 0 || x.len() / width * half > tables.cos.len() {
            return Err(kernel_err(format!(
                "rope_rows: x.len()={} does not fit {heads} heads of {hd} and {} positions",
                x.len(),
                tables.cos.len() / half
            )));
        }
        self.for_row_blocks(x, width, |row, chunk| {
            for (i, x) in chunk.chunks_exact_mut(width).enumerate() {
                let t = (row + i) * half..(row + i + 1) * half;
                rope::apply_rope_tables(x, hd, half, &tables.cos[t.clone()], &tables.sin[t]);
            }
        });
        Ok(())
    }

    /// `gate = gelu(gate) * up`, with [`mlp::gelu_tanh_inplace`]'s values.
    pub fn gelu_gate(&self, gate: &mut [f32], up: &[f32]) -> Result<()> {
        self.gate(gate, up, gelu_tanh_table_inplace)
    }

    /// `gate = silu(gate) * up`.
    pub fn silu_gate(&self, gate: &mut [f32], up: &[f32]) -> Result<()> {
        let mode = self.mode();
        self.gate(gate, up, move |x| match mode {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: an Avx2 backend exists only where AVX2 and FMA do.
            CpuKernelMode::Avx2 => unsafe { avx2::silu_inplace(x) },
            _ => mlp::silu_inplace(x),
        })
    }

    fn gate(&self, gate: &mut [f32], up: &[f32], f: impl Fn(&mut [f32]) + Sync) -> Result<()> {
        if gate.len() != up.len() {
            return Err(kernel_err(format!(
                "gate.len()={} must equal up.len()={}",
                gate.len(),
                up.len()
            )));
        }
        // 256 values at a time, so each block is activated and multiplied in L1.
        const STEP: usize = 256;
        let block = |from: usize, chunk: &mut [f32]| {
            let up = &up[from..from + chunk.len()];
            for (g, u) in chunk.chunks_mut(STEP).zip(up.chunks(STEP)) {
                f(g);
                g.iter_mut().zip(u).for_each(|(g, u)| *g *= u);
            }
        };
        self.for_row_blocks(gate, 1, block);
        Ok(())
    }

    /// [`Self::attention_full`] for texts laid end to end, each seeing only
    /// itself. `shape.rows` is the rows of all of them.
    pub fn attention_texts(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        lengths: &[usize],
        shape: FullAttentionShape,
        out: &mut [f32],
    ) -> Result<()> {
        let (qd, kd) = (
            shape.q_heads * shape.head_dim,
            shape.kv_heads * shape.head_dim,
        );
        let rows: usize = lengths.iter().sum();
        if rows != shape.rows
            || [q.len(), out.len()] != [rows * qd; 2]
            || [k.len(), v.len()] != [rows * kd; 2]
        {
            return Err(kernel_err(format!(
                "attention_texts: q={}, k={}, v={}, out={} and {rows} rows do not fit {shape:?}",
                q.len(),
                k.len(),
                v.len(),
                out.len()
            )));
        }
        let mut texts = Vec::with_capacity(lengths.len());
        let (mut at, mut rest) = (0, out);
        for &rows in lengths {
            let (out, after) = rest.split_at_mut(rows * qd);
            texts.push((at, rows, out));
            (at, rest) = (at + rows, after);
        }
        let one = |(at, rows, out): (usize, usize, &mut [f32])| {
            let kv = at * kd..(at + rows) * kd;
            let q = &q[at * qd..(at + rows) * qd];
            let shape = FullAttentionShape { rows, ..shape };
            self.attention_full(q, &k[kv.clone()], &v[kv], shape, out)
        };
        self.install(|| match self.pool() {
            Some(_) => texts.into_par_iter().try_for_each(one),
            None => texts.into_iter().try_for_each(one),
        })
    }

    /// `out = softmax(q · kᵀ · scale) · v`, for a whole sequence at once.
    ///
    /// Each block of rows is two matrix products on the linear microkernel, in
    /// place of a dot product and a weighted sum per pair of positions.
    pub fn attention_full(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        shape: FullAttentionShape,
        out: &mut [f32],
    ) -> Result<()> {
        let FullAttentionShape {
            rows,
            past,
            q_heads,
            kv_heads,
            head_dim: hd,
            causal,
            window,
            scale,
        } = shape;
        if !shape.is_valid() {
            return Err(kernel_err(format!("attention_full: bad shape {shape:?}")));
        }
        let (q_dim, kv_dim) = (q_heads * hd, kv_heads * hd);
        let total = past + rows;
        if [q.len(), out.len()] != [rows * q_dim; 2] || [k.len(), v.len()] != [total * kv_dim; 2] {
            return Err(kernel_err(format!(
                "attention_full: q={}, k={}, v={}, out={} do not fit {shape:?}",
                q.len(),
                k.len(),
                v.len(),
                out.len()
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        // Per head: k as [total][hd], v transposed to [hd][total].
        let packed: Vec<(Vec<f32>, Vec<f32>)> = (0..kv_heads)
            .map(|h| {
                let mut kp = Vec::with_capacity(total * hd);
                let mut vt = vec![0.0; hd * total];
                for row in 0..total {
                    let at = row * kv_dim + h * hd;
                    kp.extend_from_slice(&k[at..at + hd]);
                    for (d, x) in v[at..at + hd].iter().enumerate() {
                        vt[d * total + row] = *x;
                    }
                }
                (kp, vt)
            })
            .collect();
        let mode = self.mode();
        let work = |first: usize, out: &mut [f32]| {
            let n = out.len() / q_dim;
            // A causal block never reads past its own last row.
            let seen = if causal { past + first + n } else { total };
            let mut qp = vec![0.0; n * hd];
            let mut probs = vec![0.0; n * seen];
            let mut vp = Vec::with_capacity(hd * seen);
            let mut o = vec![0.0; n * hd];
            for h in 0..q_heads {
                let (kp, vt) = &packed[h / (q_heads / kv_heads)];
                for (i, dst) in qp.chunks_exact_mut(hd).enumerate() {
                    let at = (first + i) * q_dim + h * hd;
                    dst.copy_from_slice(&q[at..at + hd]);
                }
                let kp = &kp[..seen * hd];
                linear_out_by_in_chunk(mode, &qp, n, hd, kp, seen, None, &mut probs);
                for (i, p) in probs.chunks_exact_mut(seen).enumerate() {
                    let end = if causal { past + first + i + 1 } else { seen };
                    let start = window.map_or(0, |w| end.saturating_sub(w));
                    let (p, later) = p.split_at_mut(end);
                    let (earlier, p) = p.split_at_mut(start);
                    softmax_scaled(mode, p, scale);
                    earlier.fill(0.0);
                    later.fill(0.0);
                }
                vp.clear();
                vt.chunks_exact(total)
                    .for_each(|row| vp.extend_from_slice(&row[..seen]));
                linear_out_by_in_chunk(mode, &probs, n, seen, &vp, hd, None, &mut o);
                for (i, src) in o.chunks_exact(hd).enumerate() {
                    let at = i * q_dim + h * hd;
                    out[at..at + hd].copy_from_slice(src);
                }
            }
        };
        if self.pool().is_none() || rows * q_dim < MIN_PARALLEL_VALUES {
            work(0, out);
            return Ok(());
        }
        // Multiples of the microkernel's 4 rows; small enough that a causal
        // block's rows are nearly the same length.
        let block = (rows.div_ceil(self.num_threads() * 2).div_ceil(4) * 4).min(32);
        self.install(|| {
            out.par_chunks_mut(block * q_dim)
                .enumerate()
                .for_each(|(i, chunk)| work(i * block, chunk));
        });
        Ok(())
    }
}

fn softmax_scaled(mode: CpuKernelMode, x: &mut [f32], scale: f32) {
    match mode {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: an Avx2 backend exists only where AVX2 and FMA do.
        CpuKernelMode::Avx2 => unsafe { avx2::softmax_scaled(x, scale) },
        _ => {
            x.iter_mut().for_each(|x| *x *= scale);
            crate::softmax(x);
        }
    }
}

/// [`mlp::gelu_tanh_inplace`] from a table. That function rounds its input to
/// f16 first, so its 65,536 possible inputs are all of its answers.
fn gelu_tanh_table_inplace(x: &mut [f32]) {
    use half::f16;
    use half::slice::HalfFloatSliceExt;

    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t: Vec<f32> = (0..=u16::MAX).map(|b| f16::from_bits(b).to_f32()).collect();
        mlp::gelu_tanh_inplace(&mut t);
        t
    });
    let mut z = [f16::ZERO; 256];
    for x in x.chunks_mut(256) {
        let z = &mut z[..x.len()];
        z.convert_from_f32_slice(x);
        for (x, z) in x.iter_mut().zip(z) {
            // Past 10 the function returns its input unrounded.
            if *x < 10.0 || x.is_nan() {
                *x = table[z.to_bits() as usize];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    /// `e^x`, within 2 ulp over `[-87.3, 88.3]` and clamped outside it. The
    /// Cephes `expf` reduction and polynomial.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn exp(x: __m256) -> __m256 {
        let c = |v: f32| _mm256_set1_ps(v);
        let x = _mm256_max_ps(_mm256_min_ps(x, c(88.3)), c(-87.3));
        let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(x, c(std::f32::consts::LOG2_E)),
        );
        // ln 2 in two parts, the first exact in few bits.
        let r = _mm256_fnmadd_ps(n, c(0.693_359_4), x);
        let r = _mm256_fnmadd_ps(n, c(-2.121_944_4e-4), r);
        let mut p = c(1.987_569_1e-4);
        for k in [
            1.398_199_9e-3,
            8.333_452e-3,
            4.166_579_6e-2,
            1.666_666_5e-1,
            0.5,
            1.0,
            1.0,
        ] {
            p = _mm256_fmadd_ps(p, r, c(k));
        }
        let bits = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
        _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(bits)))
    }

    /// Run `f` over `x`, eight at a time, padding the last group with `pad`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn map(x: &mut [f32], pad: f32, f: impl Fn(__m256) -> __m256) {
        let mut chunks = x.chunks_exact_mut(8);
        for c in &mut chunks {
            // SAFETY: `c` is exactly eight floats.
            unsafe { _mm256_storeu_ps(c.as_mut_ptr(), f(_mm256_loadu_ps(c.as_ptr()))) };
        }
        let rest = chunks.into_remainder();
        if !rest.is_empty() {
            let mut last = [pad; 8];
            last[..rest.len()].copy_from_slice(rest);
            // SAFETY: `last` is exactly eight floats.
            unsafe { _mm256_storeu_ps(last.as_mut_ptr(), f(_mm256_loadu_ps(last.as_ptr()))) };
            rest.copy_from_slice(&last[..rest.len()]);
        }
    }

    /// # Safety
    /// The host must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn silu_inplace(x: &mut [f32]) {
        // SAFETY: the caller guarantees the features.
        unsafe {
            let one = _mm256_set1_ps(1.0);
            // Below this silu is 0 to f32 precision, and `exp` stops growing.
            let floor = _mm256_set1_ps(-88.0);
            map(x, 0.0, |z| {
                let z = _mm256_max_ps(z, floor);
                let e = exp(_mm256_sub_ps(_mm256_setzero_ps(), z));
                _mm256_div_ps(z, _mm256_add_ps(one, e))
            });
        }
    }

    /// `softmax(x * scale)`.
    ///
    /// # Safety
    /// The host must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn softmax_scaled(x: &mut [f32], scale: f32) {
        let max = x.iter().fold(f32::NEG_INFINITY, |m, x| m.max(x * scale));
        // SAFETY: the caller guarantees the features.
        unsafe {
            let (s, m) = (_mm256_set1_ps(scale), _mm256_set1_ps(max));
            map(x, 0.0, |v| exp(_mm256_fmsub_ps(v, s, m)));
        }
        let mut sums = [0.0_f32; 8];
        for c in x.chunks(8) {
            sums.iter_mut().zip(c).for_each(|(s, x)| *s += x);
        }
        let inv = 1.0 / sums.iter().sum::<f32>();
        x.iter_mut().for_each(|x| *x *= inv);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KernelBackend;
    use crate::attention::{
        scaled_dot_product_attention_bidirectional_with_scale,
        scaled_dot_product_attention_windowed_with_scale, scaled_dot_product_attention_with_scale,
    };

    fn check(shape: FullAttentionShape, q: &[f32], k: &[f32], v: &[f32], want: &[f32]) {
        for b in backends() {
            let mut got = vec![f32::NAN; q.len()];
            b.attention_full(q, k, v, shape, &mut got).unwrap();
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 2e-5, "{shape:?} {:?}: {g} vs {w}", b.mode());
            }
        }
    }

    fn backends() -> Vec<CpuKernelBackend> {
        let mut b = vec![CpuKernelBackend::scalar(), CpuKernelBackend::optimized()];
        for threads in [1, 6] {
            b.extend(CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Avx2, threads).ok());
        }
        b
    }

    fn noise(n: usize, span: f32) -> Vec<f32> {
        let mut s = 0x9E37_79B9_u32;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32 - 0.5) * span
            })
            .collect()
    }

    #[test]
    fn attention_matches_the_general_kernels_both_ways() {
        // Row counts on both sides of the tile, the block and the pool cutoff.
        for (rows, q_heads, kv_heads, head_dim) in [
            (1, 4, 1, 32),
            (7, 2, 2, 10),
            (45, 4, 2, 64),
            (131, 4, 1, 40),
        ] {
            let q = noise(rows * q_heads * head_dim, 6.0);
            let k = noise(rows * kv_heads * head_dim, 5.0);
            let v = noise(rows * kv_heads * head_dim, 2.0);
            let scale = 0.3;
            for causal in [true, false] {
                let general = if causal {
                    scaled_dot_product_attention_with_scale
                } else {
                    scaled_dot_product_attention_bidirectional_with_scale
                };
                let mut want = vec![0.0; q.len()];
                general(
                    &q, &k, &v, rows, q_heads, kv_heads, head_dim, scale, &mut want,
                )
                .unwrap();
                let shape = FullAttentionShape {
                    rows,
                    past: 0,
                    q_heads,
                    kv_heads,
                    head_dim,
                    causal,
                    window: None,
                    scale,
                };
                check(shape, &q, &k, &v, &want);
            }
            for window in [1, 5, rows, rows + 1] {
                let mut want = vec![0.0; q.len()];
                scaled_dot_product_attention_windowed_with_scale(
                    &q, &k, &v, rows, q_heads, kv_heads, head_dim, window, scale, &mut want,
                )
                .unwrap();
                let shape = FullAttentionShape {
                    rows,
                    past: 0,
                    q_heads,
                    kv_heads,
                    head_dim,
                    causal: true,
                    window: Some(window),
                    scale,
                };
                check(shape, &q, &k, &v, &want);
            }
        }
    }

    #[test]
    fn rows_after_a_past_give_what_the_whole_text_gives() {
        let (rows, q_heads, kv_heads, head_dim) = (75, 4, 2, 32);
        let (qd, kd) = (q_heads * head_dim, kv_heads * head_dim);
        let (q, k, v) = (
            noise(rows * qd, 4.0),
            noise(rows * kd, 4.0),
            noise(rows * kd, 2.0),
        );
        for window in [None, Some(9)] {
            let shape = |past| FullAttentionShape {
                rows: rows - past,
                past,
                q_heads,
                kv_heads,
                head_dim,
                causal: true,
                window,
                scale: 0.2,
            };
            for b in backends() {
                let mut whole = vec![0.0; q.len()];
                b.attention_full(&q, &k, &v, shape(0), &mut whole).unwrap();
                for past in [1, 8, 40, 74] {
                    let mut got = vec![f32::NAN; (rows - past) * qd];
                    b.attention_full(&q[past * qd..], &k, &v, shape(past), &mut got)
                        .unwrap();
                    for (g, w) in got.iter().zip(&whole[past * qd..]) {
                        assert!((g - w).abs() < 2e-5, "past {past} {window:?}: {g} vs {w}");
                    }
                }
            }
        }
    }

    #[test]
    fn texts_laid_end_to_end_give_what_each_gives_alone() {
        let (q_heads, kv_heads, head_dim) = (4, 2, 32);
        let (qd, kd) = (q_heads * head_dim, kv_heads * head_dim);
        let lengths = [5, 70, 1, 33];
        let rows: usize = lengths.iter().sum();
        let shape = |rows| FullAttentionShape {
            rows,
            past: 0,
            q_heads,
            kv_heads,
            head_dim,
            causal: true,
            window: None,
            scale: 0.2,
        };
        let (q, k, v) = (
            noise(rows * qd, 4.0),
            noise(rows * kd, 4.0),
            noise(rows * kd, 2.0),
        );
        for b in backends() {
            let (mut want, mut got) = (vec![0.0; q.len()], vec![0.0; q.len()]);
            let (mut turned, mut want_turned) = (q.clone(), q.clone());
            let mut at = 0;
            for n in lengths {
                let (a, c) = (at * qd..(at + n) * qd, at * kd..(at + n) * kd);
                let out = &mut want[a.clone()];
                b.attention_full(&q[a.clone()], &k[c.clone()], &v[c], shape(n), out)
                    .unwrap();
                let alone = RopeTables::new(head_dim, &[n], 1e4).unwrap();
                b.rope_rows(&mut want_turned[a], q_heads, &alone).unwrap();
                at += n;
            }
            b.attention_texts(&q, &k, &v, &lengths, shape(rows), &mut got)
                .unwrap();
            assert!(got == want, "attention {:?}", b.mode());
            let tables = RopeTables::new(head_dim, &lengths, 1e4).unwrap();
            b.rope_rows(&mut turned, q_heads, &tables).unwrap();
            assert!(turned == want_turned, "rope {:?}", b.mode());
            let short = &lengths[1..];
            assert!(
                b.attention_texts(&q, &k, &v, short, shape(rows), &mut got)
                    .is_err()
            );
        }
    }

    #[test]
    fn layer_norm_and_gelu_erf_are_bit_identical_to_the_general_kernels() {
        // Past MIN_PARALLEL_VALUES, so that the pool is used.
        let (rows, hidden) = (70, 256);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let wave = |n: usize, f: f32| {
            (0..n)
                .map(|i| (i as f32 * f).sin() * 3.0)
                .collect::<Vec<_>>()
        };
        let x = wave(rows * hidden, 0.37);
        let (weight, bias) = (wave(hidden, 0.11), wave(hidden, 0.23));
        let mut norm = vec![0.0; x.len()];
        crate::layer_norm_scalar(&x, rows, hidden, &weight, &bias, 1e-5, &mut norm);
        let mut gelu = x.clone();
        crate::activation::gelu_erf_inplace(&mut gelu);
        for threads in [1, 4] {
            let b =
                CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Scalar, threads).unwrap();
            let mut got = vec![0.0; x.len()];
            b.layer_norm_rows(&x, &weight, &bias, 1e-5, &mut got)
                .unwrap();
            assert!(bits(&got) == bits(&norm), "norm, {threads} threads");
            let mut got = x.clone();
            b.gelu_erf_rows(&mut got);
            assert!(bits(&got) == bits(&gelu), "gelu, {threads} threads");
            assert!(
                b.layer_norm_rows(&x[1..], &weight, &bias, 1e-5, &mut norm.clone())
                    .is_err()
            );
            assert!(
                b.layer_norm_rows(&x, &weight, &bias[1..], 1e-5, &mut norm.clone())
                    .is_err()
            );
            assert!(b.layer_norm_rows(&[], &[], &[], 1e-5, &mut []).is_err());
        }
    }

    #[test]
    fn rmsnorm_rope_and_gelu_are_bit_identical_to_the_general_kernels() {
        let (rows, heads, hd) = (67, 3, 128);
        let width = heads * hd;
        let x = noise(rows * width, 30.0);
        let weight = noise(width, 2.0);
        let mut norm = vec![0.0; x.len()];
        rmsnorm::rmsnorm(&x, rows, width, &weight, 1e-6, &mut norm).unwrap();
        let mut rotated = x.clone();
        for (pos, row) in rotated.chunks_exact_mut(width).enumerate() {
            rope::rope_apply_inplace(row, hd, pos, 1e6).unwrap();
        }
        // Every f16, its neighbours either side in f32, and values between.
        let mut z: Vec<f32> = (0..=u16::MAX)
            .map(|b| half::f16::from_bits(b).to_f32())
            .flat_map(|z| [z, z * 1.000_1, z * 0.999_9])
            .collect();
        z.extend(noise(100_000, 24.0));
        let mut gelu = z.clone();
        mlp::gelu_tanh_inplace(&mut gelu);
        let bits = |v: &[f32]| -> Vec<u32> {
            let canonical = |x: &f32| if x.is_nan() { f32::NAN } else { *x + 0.0 };
            v.iter().map(|x| canonical(x).to_bits()).collect()
        };
        for b in backends() {
            let mut got = vec![0.0; x.len()];
            b.rmsnorm_rows(&x, width, &weight, 1e-6, &mut got).unwrap();
            assert!(bits(&got) == bits(&norm), "rmsnorm {:?}", b.mode());
            let mut got = x.clone();
            let tables = RopeTables::new(hd, &[rows], 1e6).unwrap();
            b.rope_rows(&mut got, heads, &tables).unwrap();
            assert!(bits(&got) == bits(&rotated), "rope {:?}", b.mode());
            let mut got = z.clone();
            b.gelu_gate(&mut got, &vec![1.0; z.len()]).unwrap();
            assert!(bits(&got) == bits(&gelu), "gelu {:?}", b.mode());
        }
    }

    #[test]
    fn silu_matches_the_general_kernel_across_its_whole_range() {
        let mut x = noise(50_003, 250.0);
        x.extend(noise(50_000, 8.0));
        x.extend([0.0, -0.0, 1e-30, f32::MAX, f32::MIN]);
        let up = noise(x.len(), 2.0);
        let mut want = x.clone();
        mlp::silu_inplace(&mut want);
        want.iter_mut().zip(&up).for_each(|(w, u)| *w *= u);
        for b in backends() {
            let mut got = x.clone();
            b.silu_gate(&mut got, &up).unwrap();
            for ((g, w), x) in got.iter().zip(&want).zip(&x) {
                let near = (g - w).abs() <= 1e-6 * w.abs() + 1e-30;
                assert!(near || g == w, "{:?} silu({x}): {g} vs {w}", b.mode());
            }
        }
    }

    #[test]
    fn shapes_that_do_not_fit_are_refused() {
        let b = CpuKernelBackend::scalar();
        let shape = FullAttentionShape {
            rows: 2,
            past: 0,
            q_heads: 2,
            kv_heads: 1,
            head_dim: 4,
            causal: true,
            window: None,
            scale: 1.0,
        };
        for (causal, window) in [(true, Some(0)), (false, Some(1))] {
            let bad = FullAttentionShape {
                causal,
                window,
                ..shape
            };
            assert!(!bad.is_valid(), "{bad:?}");
        }
        let (q, kv, mut out) = ([0.0; 16], [0.0; 8], [0.0; 16]);
        assert!(b.attention_full(&q, &kv, &kv, shape, &mut out).is_ok());
        assert!(
            b.attention_full(&q, &kv[1..], &kv, shape, &mut out)
                .is_err()
        );
        let tables = RopeTables::new(4, &[1], 1e4).unwrap();
        assert!(
            b.rope_rows(&mut out, 2, &tables).is_err(),
            "too few positions"
        );
        assert!(RopeTables::new(3, &[1], 1e4).is_err());
        assert!(b.gelu_gate(&mut out, &[1.0]).is_err());
        let w = [1.0; 4];
        assert!(b.rmsnorm_rows(&q, 4, &w[1..], 1e-6, &mut out).is_err());
        assert!(b.cpu_thread_pool().is_none());
    }
}
