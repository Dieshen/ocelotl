//! Device kernels for models that run one long pass and stop, such as text
//! embedders. The GPU counterpart of `crate::encoder`; the CPU kernels are the
//! references and `tests/encoder_ops_gpu.rs` holds these to them.
//!
//! The row count is a run-time argument in all of them. As a compile-time one
//! it builds a new pipeline for every text length: Harrier 270m took 251 ms a
//! text over 40 different lengths and 59 ms over 40 of the same.

use cubecl::prelude::*;
use ocelotl_core::Result;

use super::decoder_ops::{check_len, resident, swap};
use super::{CubeClKernelBackend, GpuRuntime, cubecl_wgpu_err, tree_max_shared, tree_sum_shared};
use crate::DeviceTensor;
use crate::encoder::FullAttentionShape;

const NORM_THREADS: u32 = 64;
/// Values per vector load.
const LANES: usize = 4;
/// Output block of one workgroup, and the micro-tile each thread holds.
const BLOCK: usize = 64;
const TILE: usize = 4;
/// Vectors of the inner dimension staged through shared memory at a time.
const STAGE: usize = 8;

/// `count` workgroups, wrapped onto a second axis at WebGPU's 65,535.
fn group_count(op: &str, count: usize) -> Result<CubeCount> {
    let count = u32::try_from(count)
        .map_err(|_| cubecl_wgpu_err(format!("{op}: too many rows for one dispatch")))?;
    let x = count.clamp(1, 65_535);
    Ok(CubeCount::Static(x, count.div_ceil(x), 1))
}

impl CubeClKernelBackend {
    /// `rmsnorm_d` with a workgroup per row in place of a thread per row.
    pub fn rmsnorm_rows_d(
        &self,
        x: &DeviceTensor,
        hidden: usize,
        weight: &DeviceTensor,
        eps: f32,
        out: &DeviceTensor,
    ) -> Result<()> {
        const OP: &str = "rmsnorm_rows_d";
        let (x, out) = (resident(OP, "x", x)?, resident(OP, "out", out)?);
        let weight = resident(OP, "weight", weight)?;
        if hidden == 0 || x.len_f32 == 0 || x.len_f32 % hidden != 0 {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {} values are not rows of {hidden}",
                x.len_f32
            )));
        }
        check_len(OP, "weight", weight, Some(hidden))?;
        check_len(OP, "out", out, Some(x.len_f32))?;
        let rows = x.len_f32 / hidden;
        let output = x.client.empty(size_of::<f32>() * out.len_f32);
        // SAFETY: lengths were checked above and the kernel stops past `rows`.
        unsafe {
            rmsnorm_rows_kernel::launch_unchecked::<GpuRuntime>(
                &x.client,
                group_count(OP, rows)?,
                CubeDim::new_1d(NORM_THREADS),
                ArrayArg::from_raw_parts(x.clone_handle(), x.len_f32),
                ArrayArg::from_raw_parts(weight.clone_handle(), hidden),
                ArrayArg::from_raw_parts(output.clone(), out.len_f32),
                rows,
                hidden,
                eps,
            );
        }
        swap(out, output);
        Ok(())
    }

    /// `linear_d` without a bias, reading four values per load.
    /// `in_features` must be a multiple of four.
    pub fn linear_rows_d(
        &self,
        x: &DeviceTensor,
        in_features: usize,
        weight: &DeviceTensor,
        out_features: usize,
        out: &DeviceTensor,
    ) -> Result<()> {
        const OP: &str = "linear_rows_d";
        let (x, out) = (resident(OP, "x", x)?, resident(OP, "out", out)?);
        let weight = resident(OP, "weight", weight)?;
        if in_features == 0
            || out_features == 0
            || in_features % LANES != 0
            || x.len_f32 == 0
            || x.len_f32 % in_features != 0
        {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {} values are not rows of {in_features}, a multiple of {LANES}",
                x.len_f32
            )));
        }
        let rows = x.len_f32 / in_features;
        check_len(OP, "weight", weight, out_features.checked_mul(in_features))?;
        check_len(OP, "out", out, rows.checked_mul(out_features))?;
        let groups = |n: usize| {
            u32::try_from(n.div_ceil(BLOCK))
                .ok()
                .filter(|n| *n <= 65_535)
                .ok_or_else(|| cubecl_wgpu_err(format!("{OP}: {n} is too many for one dispatch")))
        };
        let side = (BLOCK / TILE) as u32;
        let output = x.client.empty(size_of::<f32>() * out.len_f32);
        // SAFETY: lengths were checked above, and the kernel bounds every row
        // and output it reads or writes.
        unsafe {
            linear_rows_kernel::launch_unchecked::<GpuRuntime>(
                &x.client,
                CubeCount::Static(groups(out_features)?, groups(rows)?, 1),
                CubeDim::new_2d(side, side),
                LANES,
                ArrayArg::from_raw_parts(x.clone_handle(), x.len_f32 / LANES),
                ArrayArg::from_raw_parts(weight.clone_handle(), weight.len_f32 / LANES),
                ArrayArg::from_raw_parts(output.clone(), out.len_f32),
                rows,
                in_features / LANES,
                out_features,
            );
        }
        swap(out, output);
        Ok(())
    }

    /// The device counterpart of [`crate::CpuKernelBackend::attention_full`]:
    /// scores, softmax and weighted values as three kernels.
    /// `head_dim` must be a multiple of four.
    pub fn attention_full_d(
        &self,
        q: &DeviceTensor,
        k: &DeviceTensor,
        v: &DeviceTensor,
        shape: FullAttentionShape,
        out: &DeviceTensor,
    ) -> Result<()> {
        const OP: &str = "attention_full_d";
        let (q, k) = (resident(OP, "q", q)?, resident(OP, "k", k)?);
        let (v, out) = (resident(OP, "v", v)?, resident(OP, "out", out)?);
        let FullAttentionShape {
            rows,
            q_heads,
            kv_heads,
            head_dim,
            causal,
            scale,
        } = shape;
        if rows == 0
            || q_heads == 0
            || kv_heads == 0
            || q_heads % kv_heads != 0
            || head_dim == 0
            || head_dim % LANES != 0
        {
            return Err(cubecl_wgpu_err(format!("{OP}: invalid shape {shape:?}")));
        }
        let q_len = rows.checked_mul(q_heads * head_dim);
        let kv_len = rows.checked_mul(kv_heads * head_dim);
        check_len(OP, "q", q, q_len)?;
        check_len(OP, "k", k, kv_len)?;
        check_len(OP, "v", v, kv_len)?;
        check_len(OP, "out", out, q_len)?;
        let cells = rows
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(q_heads))
            .filter(|n| u32::try_from(*n).is_ok())
            .ok_or_else(|| cubecl_wgpu_err(format!("{OP}: {rows} rows is too many")))?;

        let client = &q.client;
        let scores = client.empty(cells * size_of::<f32>());
        let probs = client.empty(cells * size_of::<f32>());
        let output = client.empty(out.len_f32 * size_of::<f32>());
        let (blocks, heads) = (rows.div_ceil(BLOCK) as u32, q_heads as u32);
        let side = (BLOCK / TILE) as u32;
        let vectors = head_dim / LANES;
        // SAFETY: lengths were checked above, and every kernel bounds the rows
        // and columns it touches by `rows` and `head_dim`.
        unsafe {
            attention_scores_kernel::launch_unchecked::<GpuRuntime>(
                client,
                CubeCount::Static(blocks, blocks, heads),
                CubeDim::new_2d(side, side),
                LANES,
                ArrayArg::from_raw_parts(q.clone_handle(), q.len_f32 / LANES),
                ArrayArg::from_raw_parts(k.clone_handle(), k.len_f32 / LANES),
                ArrayArg::from_raw_parts(scores.clone(), cells),
                rows,
                vectors,
                q_heads,
                kv_heads,
                causal,
                scale,
            );
            attention_softmax_kernel::launch_unchecked::<GpuRuntime>(
                client,
                group_count(OP, rows * q_heads)?,
                CubeDim::new_1d(NORM_THREADS),
                ArrayArg::from_raw_parts(scores, cells),
                ArrayArg::from_raw_parts(probs.clone(), cells),
                rows,
                q_heads,
                causal,
            );
            attention_values_kernel::launch_unchecked::<GpuRuntime>(
                client,
                CubeCount::Static(vectors.div_ceil(BLOCK) as u32, blocks, heads),
                CubeDim::new_2d(side, side),
                LANES,
                ArrayArg::from_raw_parts(probs, cells),
                ArrayArg::from_raw_parts(v.clone_handle(), v.len_f32 / LANES),
                ArrayArg::from_raw_parts(output.clone(), out.len_f32 / LANES),
                rows,
                vectors,
                q_heads,
                kv_heads,
                causal,
            );
        }
        swap(out, output);
        Ok(())
    }
}

/// One workgroup per row. Each thread sums the squares of a strided slice and
/// the partials are summed by halving, as in `layer_norm_row_f32`.
#[cube(launch_unchecked)]
fn rmsnorm_rows_kernel(
    x: &Array<f32>,
    weight: &Array<f32>,
    output: &mut Array<f32>,
    rows: usize,
    #[comptime] hidden: usize,
    eps: f32,
) {
    let row = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    if row >= rows {
        terminate!();
    }
    let start = row * hidden;
    let tid = UNIT_POS as usize;
    let threads = CUBE_DIM as usize;
    let mut sums = SharedMemory::<f32>::new(64usize);
    let mut sum = f32::new(0.0);
    for c in range_stepped(tid, hidden, threads) {
        let v = x[start + c];
        sum += v * v;
    }
    sums[tid] = sum;
    sync_cube();
    tree_sum_shared(&mut sums, tid, threads);
    let inv_rms = f32::new(1.0) / f32::sqrt(sums[0] / f32::cast_from(hidden as u32) + eps);
    for c in range_stepped(tid, hidden, threads) {
        output[start + c] = x[start + c] * inv_rms * weight[c];
    }
}

/// Where shared memory keeps vector `k` of line `tile * TILE + line`.
///
/// Neighbouring threads must land on neighbouring vectors. AMD interleaves
/// shared memory over 32 banks a word at a time, so with the lines laid end to
/// end every thread of a row would read the same bank and wait in turn.
#[cube]
fn staged(k: usize, line: usize, tile: usize) -> usize {
    (k * TILE + line) * (BLOCK / TILE) + tile
}

/// A workgroup computes a `BLOCK x BLOCK` piece of the output and each thread a
/// `TILE x TILE` piece of that, held in registers. The inner dimension passes
/// through shared memory [`STAGE`] vectors at a time. Accumulators stay
/// vectors to the end, so the sum order is one sum per lane, then the lanes.
#[cube(launch_unchecked)]
fn linear_rows_kernel<N: Size>(
    x: &Array<Vector<f32, N>>,
    weight: &Array<Vector<f32, N>>,
    output: &mut Array<f32>,
    rows: usize,
    #[comptime] in_vectors: usize,
    #[comptime] out_features: usize,
) {
    let (tx, ty) = (UNIT_POS_X as usize, UNIT_POS_Y as usize);
    let tid = UNIT_POS as usize;
    let threads = 256usize;
    let row0 = CUBE_POS_Y as usize * BLOCK;
    let col0 = CUBE_POS_X as usize * BLOCK;
    let mut xs = SharedMemory::<Vector<f32, N>>::new(BLOCK * STAGE);
    let mut ws = SharedMemory::<Vector<f32, N>>::new(BLOCK * STAGE);
    let mut acc = Array::<Vector<f32, N>>::new(TILE * TILE);
    #[unroll]
    for i in 0..TILE * TILE {
        acc[i] = Vector::new(0.0);
    }
    let zero = Vector::new(0.0);
    for stage in 0..in_vectors.div_ceil(STAGE) {
        let k0 = stage * STAGE;
        #[unroll]
        for l in 0..BLOCK * STAGE / 256 {
            let e = tid + l * threads;
            let line = e / STAGE;
            let k = k0 + e % STAGE;
            let (row, col) = (row0 + line, col0 + line);
            let mut xv = zero;
            let mut wv = zero;
            if k < in_vectors {
                if row < rows {
                    xv = x[row * in_vectors + k];
                }
                if col < out_features {
                    wv = weight[col * in_vectors + k];
                }
            }
            let at = staged(e % STAGE, line % TILE, line / TILE);
            xs[at] = xv;
            ws[at] = wv;
        }
        sync_cube();
        #[unroll]
        for k in 0..STAGE {
            let mut wr = Array::<Vector<f32, N>>::new(TILE);
            #[unroll]
            for j in 0..TILE {
                wr[j] = ws[staged(k, j, tx)];
            }
            #[unroll]
            for i in 0..TILE {
                let xr = xs[staged(k, i, ty)];
                #[unroll]
                for j in 0..TILE {
                    acc[i * TILE + j] = fma(xr, wr[j], acc[i * TILE + j]);
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for i in 0..TILE {
        #[unroll]
        for j in 0..TILE {
            let row = row0 + ty * TILE + i;
            let col = col0 + tx * TILE + j;
            if row < rows && col < out_features {
                let a = acc[i * TILE + j];
                let mut sum = f32::new(0.0);
                #[unroll]
                for l in 0..N::value() {
                    sum += a[l];
                }
                output[row * out_features + col] = sum;
            }
        }
    }
}

/// `scores[h][i][j] = q_i . k_j * scale`, blocked as in [`linear_rows_kernel`].
/// Blocks a causal model never reads are skipped.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn attention_scores_kernel<N: Size>(
    q: &Array<Vector<f32, N>>,
    k: &Array<Vector<f32, N>>,
    scores: &mut Array<f32>,
    rows: usize,
    #[comptime] vectors: usize,
    #[comptime] q_heads: usize,
    #[comptime] kv_heads: usize,
    #[comptime] causal: bool,
    scale: f32,
) {
    let (tx, ty) = (UNIT_POS_X as usize, UNIT_POS_Y as usize);
    let tid = UNIT_POS as usize;
    let row0 = CUBE_POS_Y as usize * BLOCK;
    let col0 = CUBE_POS_X as usize * BLOCK;
    let h = CUBE_POS_Z as usize;
    let kh = h / (q_heads / kv_heads);
    if causal && col0 > row0 {
        terminate!();
    }
    let mut qs = SharedMemory::<Vector<f32, N>>::new(BLOCK * STAGE);
    let mut ks = SharedMemory::<Vector<f32, N>>::new(BLOCK * STAGE);
    let mut acc = Array::<Vector<f32, N>>::new(TILE * TILE);
    let zero = Vector::new(0.0);
    #[unroll]
    for i in 0..TILE * TILE {
        acc[i] = zero;
    }
    for stage in 0..vectors.div_ceil(STAGE) {
        #[unroll]
        for l in 0..BLOCK * STAGE / 256 {
            let e = tid + l * 256;
            let line = e / STAGE;
            let c = stage * STAGE + e % STAGE;
            let mut qv = zero;
            let mut kv = zero;
            if c < vectors {
                if row0 + line < rows {
                    qv = q[((row0 + line) * q_heads + h) * vectors + c];
                }
                if col0 + line < rows {
                    kv = k[((col0 + line) * kv_heads + kh) * vectors + c];
                }
            }
            let at = staged(e % STAGE, line % TILE, line / TILE);
            qs[at] = qv;
            ks[at] = kv;
        }
        sync_cube();
        #[unroll]
        for c in 0..STAGE {
            let mut kr = Array::<Vector<f32, N>>::new(TILE);
            #[unroll]
            for j in 0..TILE {
                kr[j] = ks[staged(c, j, tx)];
            }
            #[unroll]
            for i in 0..TILE {
                let qr = qs[staged(c, i, ty)];
                #[unroll]
                for j in 0..TILE {
                    acc[i * TILE + j] = fma(qr, kr[j], acc[i * TILE + j]);
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for i in 0..TILE {
        #[unroll]
        for j in 0..TILE {
            let row = row0 + ty * TILE + i;
            let col = col0 + tx * TILE + j;
            if row < rows && col < rows {
                let a = acc[i * TILE + j];
                let mut sum = f32::new(0.0);
                #[unroll]
                for l in 0..N::value() {
                    sum += a[l];
                }
                scores[(h * rows + row) * rows + col] = sum * scale;
            }
        }
    }
}

/// One past the last column [`attention_values_kernel`] reads for `row`: the
/// end of its block when causal, otherwise every row.
#[cube]
fn columns_read(row: usize, rows: usize, causal: bool) -> usize {
    let mut end = rows;
    if causal {
        end = (row / BLOCK + 1) * BLOCK;
        if end > rows {
            end = rows;
        }
    }
    end
}

/// Softmax over the columns each row sees, one workgroup per head and row.
/// Hidden columns that the next kernel reads are written as zero.
#[cube(launch_unchecked)]
fn attention_softmax_kernel(
    scores: &Array<f32>,
    probs: &mut Array<f32>,
    rows: usize,
    #[comptime] q_heads: usize,
    #[comptime] causal: bool,
) {
    let line = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    if line >= rows * q_heads {
        terminate!();
    }
    let row = line % rows;
    let base = line * rows;
    let tid = UNIT_POS as usize;
    let threads = CUBE_DIM as usize;
    let mut seen = rows;
    if causal {
        seen = row + 1;
    }
    let mut red = SharedMemory::<f32>::new(64usize);
    let mut max = f32::new(-3.0e38);
    for j in range_stepped(tid, seen, threads) {
        max = f32::max(max, scores[base + j]);
    }
    red[tid] = max;
    sync_cube();
    tree_max_shared(&mut red, tid, threads);
    let max = red[0];
    sync_cube();
    let mut sum = f32::new(0.0);
    for j in range_stepped(tid, seen, threads) {
        sum += f32::exp(scores[base + j] - max);
    }
    red[tid] = sum;
    sync_cube();
    tree_sum_shared(&mut red, tid, threads);
    let inv = f32::new(1.0) / red[0];
    for j in range_stepped(tid, columns_read(row, rows, causal), threads) {
        let mut p = f32::new(0.0);
        if j < seen {
            p = f32::exp(scores[base + j] - max) * inv;
        }
        probs[base + j] = p;
    }
}

/// `out[i][h] = sum_j probs[h][i][j] * v_j`. A thread holds four rows by four
/// vectors of the head; the sum over `j` passes through shared memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn attention_values_kernel<N: Size>(
    probs: &Array<f32>,
    v: &Array<Vector<f32, N>>,
    out: &mut Array<Vector<f32, N>>,
    rows: usize,
    #[comptime] vectors: usize,
    #[comptime] q_heads: usize,
    #[comptime] kv_heads: usize,
    #[comptime] causal: bool,
) {
    let (tx, ty) = (UNIT_POS_X as usize, UNIT_POS_Y as usize);
    let tid = UNIT_POS as usize;
    let row0 = CUBE_POS_Y as usize * BLOCK;
    let col0 = CUBE_POS_X as usize * BLOCK;
    let h = CUBE_POS_Z as usize;
    let kh = h / (q_heads / kv_heads);
    let mut ps = SharedMemory::<f32>::new(BLOCK * STAGE);
    let mut vs = SharedMemory::<Vector<f32, N>>::new(BLOCK * STAGE);
    let mut acc = Array::<Vector<f32, N>>::new(TILE * TILE);
    let zero = Vector::new(0.0);
    #[unroll]
    for i in 0..TILE * TILE {
        acc[i] = zero;
    }
    let end = columns_read(row0, rows, causal);
    for stage in 0..end.div_ceil(STAGE) {
        #[unroll]
        for l in 0..BLOCK * STAGE / 256 {
            let e = tid + l * 256;
            // Neighbouring threads read neighbouring columns of `probs` and
            // neighbouring vectors of `v`.
            let (line, pj) = (e / STAGE, stage * STAGE + e % STAGE);
            let mut p = f32::new(0.0);
            if row0 + line < rows && pj < end {
                p = probs[(h * rows + row0 + line) * rows + pj];
            }
            ps[staged(e % STAGE, line % TILE, line / TILE)] = p;
            let (c, vj) = (e % BLOCK, stage * STAGE + e / BLOCK);
            let mut value = zero;
            if col0 + c < vectors && vj < end {
                value = v[(vj * kv_heads + kh) * vectors + col0 + c];
            }
            vs[staged(e / BLOCK, c % TILE, c / TILE)] = value;
        }
        sync_cube();
        #[unroll]
        for j in 0..STAGE {
            let mut vr = Array::<Vector<f32, N>>::new(TILE);
            #[unroll]
            for c in 0..TILE {
                vr[c] = vs[staged(j, c, tx)];
            }
            #[unroll]
            for i in 0..TILE {
                let p = Vector::new(ps[staged(j, i, ty)]);
                #[unroll]
                for c in 0..TILE {
                    acc[i * TILE + c] = fma(p, vr[c], acc[i * TILE + c]);
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for i in 0..TILE {
        #[unroll]
        for c in 0..TILE {
            let row = row0 + ty * TILE + i;
            let col = col0 + tx * TILE + c;
            if row < rows && col < vectors {
                out[(row * q_heads + h) * vectors + col] = acc[i * TILE + c];
            }
        }
    }
}
