//! Device-resident decoder primitives: causal (optionally sliding-window)
//! grouped-query attention, tanh GELU, a scalar scale and a column-window
//! multiply. The CPU kernels in `crate::attention` and `crate::mlp` are the
//! references; `tests/decoder_ops_gpu.rs` holds these to them.

use cubecl::prelude::*;
use ocelotl_core::Result;

use super::{
    CubeClKernelBackend, GpuRuntime, WgpuDeviceBuffer, cubecl_wgpu_err, extract_wgpu_buf,
    tree_max_shared, tree_sum_shared,
};
use crate::{DeviceTensor, KernelBackend};

const ELEMENT_THREADS: u32 = 256;
const SCORE_TILE: u32 = 16;
const SOFTMAX_THREADS: u32 = 128;
const SOFTMAX_QUERIES: u32 = 8;

/// Shape of a causal attention call. `q` is `[rows][q_heads * head_dim]`, `k`
/// and `v` are `[rows][kv_heads * head_dim]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CausalAttentionShape {
    pub rows: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Each query sees itself and at most `window - 1` rows before it; `None`
    /// sees every earlier row.
    pub window: Option<usize>,
    pub scale: f32,
}

/// Workgroups of [`ELEMENT_THREADS`] covering `total` cells, at most 65,535 per
/// axis (the WebGPU limit). Kernels terminate past the output length.
pub(super) fn cell_count(total: usize) -> Result<CubeCount> {
    let groups = u32::try_from(total.div_ceil(ELEMENT_THREADS as usize))
        .map_err(|_| cubecl_wgpu_err("too many cells for one dispatch"))?;
    let x = groups.clamp(1, 65_535);
    Ok(CubeCount::Static(x, groups.div_ceil(x), 1))
}

pub(super) fn cell_dim() -> CubeDim {
    CubeDim::new_1d(ELEMENT_THREADS)
}

fn resident<'a>(op: &str, name: &str, t: &'a DeviceTensor) -> Result<&'a WgpuDeviceBuffer> {
    extract_wgpu_buf(t)
        .ok_or_else(|| cubecl_wgpu_err(format!("{op}: {name} is not device-resident")))
}

fn check_len(op: &str, name: &str, buf: &WgpuDeviceBuffer, expected: Option<usize>) -> Result<()> {
    if expected != Some(buf.len_f32) {
        return Err(cubecl_wgpu_err(format!(
            "{op}: {name} has {} values, expected {expected:?}",
            buf.len_f32
        )));
    }
    Ok(())
}

fn swap(buf: &WgpuDeviceBuffer, handle: cubecl::server::Handle) {
    *buf.handle
        .lock()
        .expect("WgpuDeviceBuffer handle mutex poisoned") = handle;
}

impl CubeClKernelBackend {
    /// `x = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`.
    pub fn gelu_tanh_inplace_d(&self, x: &DeviceTensor) -> Result<()> {
        let x = resident("gelu_tanh_inplace_d", "x", x)?;
        let n = x.len_f32;
        let out = x.client.empty(n * size_of::<f32>());
        // SAFETY: both lengths are the allocated ones; cells past them end early.
        unsafe {
            gelu_tanh_kernel::launch_unchecked::<GpuRuntime>(
                &x.client,
                cell_count(n)?,
                cell_dim(),
                ArrayArg::from_raw_parts(x.clone_handle(), n),
                ArrayArg::from_raw_parts(out.clone(), n),
            );
        }
        swap(x, out);
        Ok(())
    }

    /// `x *= alpha`.
    pub fn scale_inplace_d(&self, x: &DeviceTensor, alpha: f32) -> Result<()> {
        let x = resident("scale_inplace_d", "x", x)?;
        let n = x.len_f32;
        let out = x.client.empty(n * size_of::<f32>());
        // SAFETY: as in `gelu_tanh_inplace_d`.
        unsafe {
            scale_kernel::launch_unchecked::<GpuRuntime>(
                &x.client,
                cell_count(n)?,
                cell_dim(),
                ArrayArg::from_raw_parts(x.clone_handle(), n),
                ArrayArg::from_raw_parts(out.clone(), n),
                alpha,
            );
        }
        swap(x, out);
        Ok(())
    }

    /// `x[row][c] *= table[row][offset + c]` for `x` of `[rows][width]` and a
    /// wider `table` of `[rows][stride]`.
    pub fn mul_columns_inplace_d(
        &self,
        x: &DeviceTensor,
        rows: usize,
        table: &DeviceTensor,
        stride: usize,
        offset: usize,
    ) -> Result<()> {
        const OP: &str = "mul_columns_inplace_d";
        let (x, table) = (resident(OP, "x", x)?, resident(OP, "table", table)?);
        let n = x.len_f32;
        if rows == 0 || n % rows != 0 || offset + n / rows > stride {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {n} values in {rows} rows at column {offset} of {stride}"
            )));
        }
        check_len(OP, "table", table, rows.checked_mul(stride))?;
        let out = x.client.empty(n * size_of::<f32>());
        // SAFETY: the column window was checked to lie inside each table row.
        unsafe {
            mul_columns_kernel::launch_unchecked::<GpuRuntime>(
                &x.client,
                cell_count(n)?,
                cell_dim(),
                ArrayArg::from_raw_parts(x.clone_handle(), n),
                ArrayArg::from_raw_parts(table.clone_handle(), table.len_f32),
                ArrayArg::from_raw_parts(out.clone(), n),
                n / rows,
                stride,
                offset,
            );
        }
        swap(x, out);
        Ok(())
    }

    /// `x` rounded as `block_q8_0` stores it: per 32 values, steps of a 127th
    /// of the largest magnitude, the step itself an f16. The values of
    /// `q8_0::quantize_activations_q8_0`, dequantized. Returns a new tensor.
    pub fn round_to_q8_0_d(&self, x: &DeviceTensor) -> Result<DeviceTensor> {
        const OP: &str = "round_to_q8_0_d";
        let out = self.alloc(x.len())?;
        let (x, dst) = (resident(OP, "x", x)?, resident(OP, "out", &out)?);
        let n = x.len_f32;
        if n % 32 != 0 {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {n} values, not whole blocks"
            )));
        }
        let rounded = x.client.empty(n * size_of::<f32>());
        // SAFETY: `n` is both lengths and a multiple of the 32 values a thread
        // reads and writes; threads past the last block end early.
        unsafe {
            round_to_q8_0_kernel::launch_unchecked::<GpuRuntime>(
                &x.client,
                cell_count(n / 32)?,
                cell_dim(),
                ArrayArg::from_raw_parts(x.clone_handle(), n),
                ArrayArg::from_raw_parts(rounded.clone(), n),
            );
        }
        swap(dst, rounded);
        Ok(out)
    }

    /// Causal attention over a whole prompt, `out` shaped as `q`.
    pub fn attention_causal_d(
        &self,
        q: &DeviceTensor,
        k: &DeviceTensor,
        v: &DeviceTensor,
        shape: CausalAttentionShape,
        out: &DeviceTensor,
    ) -> Result<()> {
        const OP: &str = "attention_causal_d";
        let (q, k) = (resident(OP, "q", q)?, resident(OP, "k", k)?);
        let (v, out) = (resident(OP, "v", v)?, resident(OP, "out", out)?);
        let CausalAttentionShape {
            rows,
            q_heads,
            kv_heads,
            head_dim,
            window,
            scale,
        } = shape;
        if rows == 0
            || head_dim == 0
            || kv_heads == 0
            || q_heads == 0
            || q_heads % kv_heads != 0
            || window == Some(0)
        {
            return Err(cubecl_wgpu_err(format!("{OP}: invalid shape {shape:?}")));
        }
        let q_len = rows.checked_mul(q_heads * head_dim);
        let kv_len = rows.checked_mul(kv_heads * head_dim);
        check_len(OP, "q", q, q_len)?;
        check_len(OP, "k", k, kv_len)?;
        check_len(OP, "v", v, kv_len)?;
        check_len(OP, "out", out, q_len)?;
        let score_len = rows
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(q_heads))
            .filter(|n| u32::try_from(*n).is_ok())
            .ok_or_else(|| cubecl_wgpu_err(format!("{OP}: {rows} rows is too many")))?;

        let client = &q.client;
        let scores = client.empty(score_len * size_of::<f32>());
        let output = client.empty(out.len_f32 * size_of::<f32>());
        let window = window.unwrap_or(rows).min(rows);
        let (rows_u, heads_u) = (rows as u32, q_heads as u32);
        let tiles = rows_u.div_ceil(SCORE_TILE);
        // SAFETY: every length above was checked against the shape, and both
        // kernels bound rows and columns by it.
        unsafe {
            causal_scores_kernel::launch_unchecked::<GpuRuntime>(
                client,
                CubeCount::Static(tiles, tiles, heads_u),
                CubeDim::new_1d(SCORE_TILE * SCORE_TILE),
                ArrayArg::from_raw_parts(q.clone_handle(), q.len_f32),
                ArrayArg::from_raw_parts(k.clone_handle(), k.len_f32),
                ArrayArg::from_raw_parts(scores.clone(), score_len),
                rows,
                head_dim,
                q_heads,
                kv_heads,
                window,
                scale,
            );
            causal_softmax_v_kernel::launch_unchecked::<GpuRuntime>(
                client,
                CubeCount::Static(rows_u.div_ceil(SOFTMAX_QUERIES), heads_u, 1),
                CubeDim::new_1d(SOFTMAX_THREADS),
                ArrayArg::from_raw_parts(scores, score_len),
                ArrayArg::from_raw_parts(v.clone_handle(), v.len_f32),
                ArrayArg::from_raw_parts(output.clone(), out.len_f32),
                rows,
                head_dim,
                q_heads,
                kv_heads,
                window,
            );
        }
        swap(out, output);
        Ok(())
    }
}

#[cube(launch_unchecked)]
fn gelu_tanh_kernel(x: &Array<f32>, out: &mut Array<f32>) {
    let i = ABSOLUTE_POS;
    if i >= out.len() {
        terminate!();
    }
    let v = x[i];
    // tanh saturates long before 10; past it some drivers overflow to NaN.
    let z = f32::clamp(v, f32::new(-10.0), f32::new(10.0));
    let t = f32::tanh(0.797_884_6 * z * (1.0 + 0.044_715 * z * z));
    out[i] = 0.5 * v * (1.0 + t);
}

#[cube(launch_unchecked)]
fn scale_kernel(x: &Array<f32>, out: &mut Array<f32>, alpha: f32) {
    let i = ABSOLUTE_POS;
    if i >= out.len() {
        terminate!();
    }
    out[i] = x[i] * alpha;
}

#[cube(launch_unchecked)]
fn mul_columns_kernel(
    x: &Array<f32>,
    table: &Array<f32>,
    out: &mut Array<f32>,
    width: usize,
    stride: usize,
    offset: usize,
) {
    let i = ABSOLUTE_POS;
    if i >= out.len() {
        terminate!();
    }
    out[i] = x[i] * table[i / width * stride + offset + i % width];
}

/// Nearest integer, ties to even. The drivers' own round leaves ties open.
#[cube]
fn round_ties_even(v: f32) -> f32 {
    let low = f32::floor(v);
    let rest = v - low;
    let odd = low - 2.0 * f32::floor(low * 0.5);
    if rest > 0.5 || (rest == 0.5 && odd == 1.0) {
        low + 1.0
    } else {
        low
    }
}

/// `v >= 0` rounded to f16 precision, on its bits: a driver may drop a cast to
/// f16 and back.
#[cube]
fn round_to_half(v: f32) -> f32 {
    if v < 6.103_515_6e-5 {
        // Subnormal half: a multiple of 2^-24.
        round_ties_even(v * 16_777_216.0) * 5.960_464_5e-8
    } else {
        let bits = u32::reinterpret(v);
        let rest = bits & 0x1fff;
        let kept = bits >> 13;
        let up = rest > 0x1000 || (rest == 0x1000 && (kept & 1) == 1);
        f32::reinterpret((kept + u32::cast_from(up)) << 13)
    }
}

/// One thread per block of 32.
#[cube(launch_unchecked)]
fn round_to_q8_0_kernel(x: &Array<f32>, out: &mut Array<f32>) {
    let base = ABSOLUTE_POS * 32;
    if base >= out.len() {
        terminate!();
    }
    let mut peak = f32::new(0.0);
    for i in 0..32usize {
        peak = f32::max(peak, f32::abs(x[base + i]));
    }
    let step = peak / 127.0;
    let mut inverse = f32::new(0.0);
    if peak > 0.0 {
        inverse = 127.0 / peak;
    }
    let stored = round_to_half(step);
    for i in 0..32usize {
        let q = f32::clamp(
            round_ties_even(x[base + i] * inverse),
            f32::new(-128.0),
            f32::new(127.0),
        );
        out[base + i] = q * stored;
    }
}

/// `scores[h][i][j] = q_i . k_j * scale`, one cube per 16x16 tile and head.
/// Tiles with no visible pair are skipped; masked cells of the others hold
/// values the softmax never reads. Rows are staged in shared memory, padded to
/// 33 so 16 threads reading one column hit different banks.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn causal_scores_kernel(
    q: &Array<f32>,
    k: &Array<f32>,
    scores: &mut Array<f32>,
    rows: usize,
    head_dim: usize,
    q_heads: usize,
    kv_heads: usize,
    window: usize,
    scale: f32,
) {
    let i0 = CUBE_POS_X as usize * 16;
    let j0 = CUBE_POS_Y as usize * 16;
    let h = CUBE_POS_Z as usize;
    // Above the diagonal, or wholly older than the window of the first query.
    if j0 > i0 + 15 || j0 + 15 + window <= i0 {
        terminate!();
    }
    let kh = h / (q_heads / kv_heads);
    let tid = UNIT_POS as usize;
    let ty = tid / 16;
    let tx = tid % 16;
    let mut qt = SharedMemory::<f32>::new(16usize * 33);
    let mut kt = SharedMemory::<f32>::new(16usize * 33);
    let mut acc = f32::new(0.0);
    for c0 in range_stepped(0usize, head_dim, 32usize) {
        for e in range_stepped(tid, 512usize, 256usize) {
            let r = e / 32;
            let c = e % 32;
            let col = c0 + c;
            let mut qx = f32::new(0.0);
            let mut kx = f32::new(0.0);
            if col < head_dim {
                if i0 + r < rows {
                    qx = q[((i0 + r) * q_heads + h) * head_dim + col];
                }
                if j0 + r < rows {
                    kx = k[((j0 + r) * kv_heads + kh) * head_dim + col];
                }
            }
            qt[r * 33 + c] = qx;
            kt[r * 33 + c] = kx;
        }
        sync_cube();
        for c in 0..32usize {
            acc += qt[ty * 33 + c] * kt[tx * 33 + c];
        }
        sync_cube();
    }
    let i = i0 + ty;
    let j = j0 + tx;
    if i < rows && j < rows {
        scores[(h * rows + i) * rows + j] = acc * scale;
    }
}

/// First row query `i` sees: `max(0, i + 1 - window)`.
#[cube]
fn first_visible(i: usize, window: usize) -> usize {
    usize::saturating_sub(i + 1, window)
}

/// Softmax over each query's visible scores, then the probabilities times V.
/// One cube per 8 queries and head; each thread owns one output column.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn causal_softmax_v_kernel(
    scores: &Array<f32>,
    v: &Array<f32>,
    out: &mut Array<f32>,
    rows: usize,
    head_dim: usize,
    q_heads: usize,
    kv_heads: usize,
    window: usize,
) {
    let q0 = CUBE_POS_X as usize * 8;
    let h = CUBE_POS_Y as usize;
    let kh = h / (q_heads / kv_heads);
    let tid = UNIT_POS as usize;
    let threads = CUBE_DIM as usize;
    let mut red = SharedMemory::<f32>::new(128usize);
    // [0..8): row max, [8..16): 1 / row sum.
    let mut stats = SharedMemory::<f32>::new(16usize);

    for qq in 0..8usize {
        let i = q0 + qq;
        // Uniform across the cube, so the barriers inside are safe.
        if i < rows {
            let base = (h * rows + i) * rows;
            let first = first_visible(i, window);
            let mut m = f32::new(-3.0e38);
            for j in range_stepped(first + tid, i + 1, threads) {
                m = f32::max(m, scores[base + j]);
            }
            red[tid] = m;
            sync_cube();
            tree_max_shared(&mut red, tid, threads);
            let row_max = red[0];
            sync_cube();
            let mut s = f32::new(0.0);
            for j in range_stepped(first + tid, i + 1, threads) {
                s += f32::exp(scores[base + j] - row_max);
            }
            red[tid] = s;
            sync_cube();
            tree_sum_shared(&mut red, tid, threads);
            if tid == 0 {
                stats[qq] = row_max;
                stats[8 + qq] = f32::new(1.0) / red[0];
            }
            sync_cube();
        }
    }

    let mut end = q0 + 8;
    if end > rows {
        end = rows;
    }
    for t in range_stepped(tid, head_dim, threads) {
        let mut acc = Array::<f32>::new(8usize);
        for qq in 0..8usize {
            acc[qq] = f32::new(0.0);
        }
        for j in first_visible(q0, window)..end {
            let value = v[(j * kv_heads + kh) * head_dim + t];
            for qq in 0..8usize {
                let i = q0 + qq;
                if i < rows && j <= i && j >= first_visible(i, window) {
                    let p = f32::exp(scores[(h * rows + i) * rows + j] - stats[qq]);
                    acc[qq] += p * value;
                }
            }
        }
        for qq in 0..8usize {
            let i = q0 + qq;
            if i < rows {
                out[(i * q_heads + h) * head_dim + t] = acc[qq] * stats[8 + qq];
            }
        }
    }
}
