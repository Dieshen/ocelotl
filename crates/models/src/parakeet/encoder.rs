//! Parakeet FastConformer encoder block and stack.
//!
//! One block, in the order the exported graph runs it (five LayerNorms, not two
//! — the "macaron" sandwich):
//!
//! ```text
//! x += 0.5 * feed_forward1(norm_feed_forward1(x))
//! x +=       self_attn    (norm_self_att      (x), pos)
//! x +=       conv         (norm_conv          (x))
//! x += 0.5 * feed_forward2(norm_feed_forward2(x))
//! out = norm_out(x)
//! ```
//!
//! The checkpoint carries **no biases** on any of the projections or FFN linears
//! (`use_bias: false`), only on the norms and the convolution module's pointwise
//! stages — so every `linear_out_by_in` here passes `None`.

use ocelotl_core::{OcelotlError, Result, RuntimeError};
use ocelotl_kernels::activation::{add_scaled_inplace, glu_halves};
use ocelotl_kernels::conv::{batch_norm_inference, depthwise_conv1d};
use ocelotl_kernels::mlp::silu_inplace;
use ocelotl_kernels::relpos::rel_shift;
use ocelotl_kernels::{KernelBackend, LinearWeight, layer_norm_whisper_scalar, transpose_2d};
use rayon::prelude::*;

/// LayerNorm epsilon used throughout the encoder.
pub const LN_EPS: f32 = 1e-5;
/// Conformer convolution-module depthwise kernel.
pub const CONV_KERNEL: usize = 9;
/// BatchNorm epsilon (PyTorch default).
pub const BN_EPS: f32 = 1e-5;

fn rt<S: Into<String>>(m: S) -> OcelotlError {
    OcelotlError::Runtime(RuntimeError { message: m.into() })
}

/// Weights for one Conformer block, in the checkpoint's native layouts.
#[derive(Debug, Clone, Default)]
pub struct BlockWeights {
    pub norm_ff1_w: Vec<f32>,
    pub norm_ff1_b: Vec<f32>,
    pub ff1_l1: LinearWeight,
    pub ff1_l2: LinearWeight,
    pub norm_attn_w: Vec<f32>,
    pub norm_attn_b: Vec<f32>,
    pub q_proj: LinearWeight,
    pub k_proj: LinearWeight,
    pub v_proj: LinearWeight,
    pub o_proj: LinearWeight,
    pub pos_proj: LinearWeight,
    /// `[heads][head_dim]`, one pair **per block** (`untie_biases: true`).
    pub bias_u: Vec<f32>,
    pub bias_v: Vec<f32>,
    pub norm_conv_w: Vec<f32>,
    pub norm_conv_b: Vec<f32>,
    pub pw1: LinearWeight,
    pub dw: Vec<f32>,
    pub bn_mean: Vec<f32>,
    pub bn_var: Vec<f32>,
    pub bn_w: Vec<f32>,
    pub bn_b: Vec<f32>,
    pub pw2: LinearWeight,
    pub norm_ff2_w: Vec<f32>,
    pub norm_ff2_b: Vec<f32>,
    pub ff2_l1: LinearWeight,
    pub ff2_l2: LinearWeight,
    pub norm_out_w: Vec<f32>,
    pub norm_out_b: Vec<f32>,
}

/// Encoder shape constants.
#[derive(Debug, Clone, Copy)]
pub struct EncoderShape {
    pub d_model: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
}

impl Default for EncoderShape {
    fn default() -> Self {
        Self {
            d_model: 1024,
            heads: 8,
            head_dim: 128,
            ffn: 4096,
        }
    }
}

/// Elements below which row- or channel-wise element work stays serial.
/// Source: chosen, not measured as a crossover: 2^16 f32 values is tens of
/// microseconds of scalar work, the same order as one rayon dispatch.
const PARALLEL_ELEMENTWISE_MIN: usize = 1 << 16;

/// Split `rows` into one chunk per pool thread (or `None` to run serially).
/// The element-wise kernels below are independent per row or per channel, so
/// running them on chunks gives bit-identical results.
fn row_chunk(
    kernels: &dyn KernelBackend,
    rows: usize,
    row_len: usize,
) -> Option<(&rayon::ThreadPool, usize)> {
    let pool = kernels.cpu_thread_pool()?;
    if rows * row_len < PARALLEL_ELEMENTWISE_MIN {
        return None;
    }
    Some((
        pool,
        rows.div_ceil(pool.current_num_threads().max(1)).max(1),
    ))
}

/// `layer_norm_whisper_scalar` over `[rows][d]`, row chunks on the pool.
#[allow(clippy::too_many_arguments)]
fn layer_norm_rows(
    kernels: &dyn KernelBackend,
    x: &[f32],
    rows: usize,
    d: usize,
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
) {
    match row_chunk(kernels, rows, d) {
        Some((pool, chunk)) => pool.install(|| {
            out.par_chunks_mut(chunk * d)
                .zip(x.par_chunks(chunk * d))
                .for_each(|(o, xi)| {
                    layer_norm_whisper_scalar(xi, o.len() / d, d, weight, bias, LN_EPS, o)
                });
        }),
        None => layer_norm_whisper_scalar(x, rows, d, weight, bias, LN_EPS, out),
    }
}

/// `silu_inplace` over `[rows][row_len]`, row chunks on the pool.
fn silu_rows(kernels: &dyn KernelBackend, x: &mut [f32], rows: usize, row_len: usize) {
    match row_chunk(kernels, rows, row_len) {
        Some((pool, chunk)) => {
            pool.install(|| x.par_chunks_mut(chunk * row_len).for_each(silu_inplace))
        }
        None => silu_inplace(x),
    }
}

/// `glu_halves` from `[rows][2*half]` to `[rows][half]`, row chunks on the pool.
fn glu_rows(
    kernels: &dyn KernelBackend,
    x: &[f32],
    rows: usize,
    half: usize,
    out: &mut [f32],
) -> Result<()> {
    match row_chunk(kernels, rows, 2 * half) {
        Some((pool, chunk)) => pool.install(|| {
            out.par_chunks_mut(chunk * half)
                .zip(x.par_chunks(chunk * 2 * half))
                .try_for_each(|(o, xi)| glu_halves(xi, o.len() / half, half, o))
        }),
        None => glu_halves(x, rows, half, out),
    }
}

/// Depthwise conv1d (k = `CONV_KERNEL`, same padding) then inference BatchNorm
/// then SiLU over channel-major `[channels][time]`, channel chunks on the pool.
/// Each channel uses only its own input row, weights and statistics.
fn depthwise_bn_silu(
    kernels: &dyn KernelBackend,
    chan: &[f32],
    channels: usize,
    time: usize,
    w: &BlockWeights,
    out: &mut [f32],
) -> Result<()> {
    let run = |c0: usize, input: &[f32], out: &mut [f32]| -> Result<()> {
        let n = out.len() / time;
        depthwise_conv1d(
            input,
            n,
            time,
            &w.dw[c0 * CONV_KERNEL..(c0 + n) * CONV_KERNEL],
            None,
            CONV_KERNEL,
            1,
            CONV_KERNEL / 2,
            out,
        )?;
        batch_norm_inference(
            out,
            n,
            time,
            &w.bn_mean[c0..c0 + n],
            &w.bn_var[c0..c0 + n],
            &w.bn_w[c0..c0 + n],
            &w.bn_b[c0..c0 + n],
            BN_EPS,
        )?;
        silu_inplace(out);
        Ok(())
    };
    match row_chunk(kernels, channels, time) {
        Some((pool, chunk)) => pool.install(|| {
            out.par_chunks_mut(chunk * time)
                .zip(chan.par_chunks(chunk * time))
                .enumerate()
                .try_for_each(|(i, (o, input))| run(i * chunk, input, o))
        }),
        None => run(0, chan, out),
    }
}

/// Macaron half-step FFN: `linear1 -> SiLU -> linear2`, no biases.
fn feed_forward(
    x: &[f32],
    rows: usize,
    shape: EncoderShape,
    l1: &LinearWeight,
    l2: &LinearWeight,
    kernels: &dyn KernelBackend,
) -> Result<Vec<f32>> {
    let mut hidden = vec![0.0_f32; rows * shape.ffn];
    l1.linear(
        kernels,
        x,
        rows,
        shape.d_model,
        shape.ffn,
        None,
        &mut hidden,
    )?;
    silu_rows(kernels, &mut hidden, rows, shape.ffn);
    let mut out = vec![0.0_f32; rows * shape.d_model];
    l2.linear(
        kernels,
        &hidden,
        rows,
        shape.ffn,
        shape.d_model,
        None,
        &mut out,
    )?;
    Ok(out)
}

/// Relative-position multi-head self-attention (Transformer-XL form).
///
/// `score = ((q + bias_u)·kᵀ + rel_shift((q + bias_v)·pᵀ)) / √head_dim`
///
/// `pos` is the `[2T-1, d_model]` sinusoidal table; `pos_proj` is the block's
/// `relative_k_proj`. `bias_u`/`bias_v` are **per block** — a shared pair loads
/// without complaint and silently changes every score, which is why they are
/// stored per `BlockWeights` rather than once for the stack.
///
/// # All three products are GEMMs
///
/// `QKᵀ`, `QPᵀ` and `probs·V` were originally written as hand-rolled scalar
/// loops, which cost far more than their share of the arithmetic suggests:
/// attention is **2.3% of this encoder's multiply-accumulates but was 74.5% of
/// its wall time**, because everything around it went through the AVX2
/// microkernel and it did not. A MAC count ranks attention near the bottom of
/// the optimization list and is simply the wrong instrument here.
///
/// Each product is a matrix multiply once the head's slice is made contiguous,
/// and [`KernelBackend::linear_out_by_in`] computes exactly `X · Wᵀ` for a
/// `[out][in]` weight — which is the shape all three already have:
///
/// | product | X | W (as `[out][in]`) |
/// |---|---|---|
/// | `AC = (q+bias_u)·kᵀ` | `[rows][hd]` | `k_h` as `[rows][hd]` |
/// | `BD = (q+bias_v)·pᵀ` | `[rows][hd]` | `p_h` as `[pos_rows][hd]` |
/// | `ctx = probs·V` | `[rows][rows]` | `v_hᵀ` as `[hd][rows]` |
///
/// The per-head gather that makes them contiguous is `O(rows·hd)` against an
/// `O(rows²·hd)` GEMM, so it disappears into the win. The softmax stays scalar:
/// it is `O(rows²)` with no reuse, so there is no matrix multiply to hand off.
///
/// Accumulation order changes relative to the naive loops (4x4 register tiling
/// instead of a straight sum), so the block outputs shift slightly at the f32
/// floor. The stage-by-stage parity gates cover that.
fn self_attention(
    x: &[f32],
    rows: usize,
    pos: &[f32],
    shape: EncoderShape,
    w: &BlockWeights,
    kernels: &dyn KernelBackend,
) -> Result<Vec<f32>> {
    let (d, h, hd) = (shape.d_model, shape.heads, shape.head_dim);
    let pos_rows = 2 * rows - 1;
    let mut q = vec![0.0_f32; rows * d];
    let mut k = vec![0.0_f32; rows * d];
    let mut v = vec![0.0_f32; rows * d];
    w.q_proj.linear(kernels, x, rows, d, d, None, &mut q)?;
    w.k_proj.linear(kernels, x, rows, d, d, None, &mut k)?;
    w.v_proj.linear(kernels, x, rows, d, d, None, &mut v)?;
    let mut p = vec![0.0_f32; pos_rows * d];
    w.pos_proj
        .linear(kernels, pos, pos_rows, d, d, None, &mut p)?;

    let scale = 1.0_f32 / (hd as f32).sqrt();
    let heads = AttentionInputs {
        q: &q,
        k: &k,
        v: &v,
        p: &p,
        rows,
        d,
        hd,
        scale,
        w,
    };

    // Heads are independent: each reads its own `head_dim` slice of q/k/v/p
    // and produces its own slice of the context. Run them on the backend's
    // pool when it has one; each head's arithmetic is unchanged, so the output
    // does not depend on whether or how they run in parallel.
    let per_head: Vec<Result<Vec<f32>>> = match kernels.cpu_thread_pool() {
        Some(pool) => pool.install(|| {
            (0..h)
                .into_par_iter()
                .map(|head| attention_head(&heads, head, kernels))
                .collect()
        }),
        None => (0..h)
            .map(|head| attention_head(&heads, head, kernels))
            .collect(),
    };
    let mut context = vec![0.0_f32; rows * d];
    for (head, ctx_h) in per_head.into_iter().enumerate() {
        let ctx_h = ctx_h?;
        let off = head * hd;
        for i in 0..rows {
            context[i * d + off..i * d + off + hd].copy_from_slice(&ctx_h[i * hd..(i + 1) * hd]);
        }
    }
    let mut out = vec![0.0_f32; rows * d];
    w.o_proj
        .linear(kernels, &context, rows, d, d, None, &mut out)?;
    Ok(out)
}

/// What every head of one attention call reads: the full projections and the
/// block's biases. Shared by reference across the heads.
struct AttentionInputs<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    p: &'a [f32],
    rows: usize,
    d: usize,
    hd: usize,
    scale: f32,
    w: &'a BlockWeights,
}

/// One head of relative-position self-attention, returning its
/// `[rows][head_dim]` context. See [`self_attention`] for the products.
fn attention_head(
    a: &AttentionInputs<'_>,
    head: usize,
    kernels: &dyn KernelBackend,
) -> Result<Vec<f32>> {
    let (rows, d, hd) = (a.rows, a.d, a.hd);
    let pos_rows = 2 * rows - 1;
    let off = head * hd;

    // Gather this head's slice out of the [rows][d_model] projections into
    // contiguous [rows][head_dim] buffers, folding the two biases in as we go.
    // Both bias variants are materialized because AC and BD need different
    // ones and each is consumed by a separate GEMM.
    let mut qu = vec![0.0_f32; rows * hd]; // q_h + bias_u
    let mut qv = vec![0.0_f32; rows * hd]; // q_h + bias_v
    let mut kh = vec![0.0_f32; rows * hd];
    let mut vt = vec![0.0_f32; hd * rows]; // v_h TRANSPOSED, [hd][rows]
    for i in 0..rows {
        let qi = &a.q[i * d + off..i * d + off + hd];
        let ki = &a.k[i * d + off..i * d + off + hd];
        let vi = &a.v[i * d + off..i * d + off + hd];
        for t in 0..hd {
            qu[i * hd + t] = qi[t] + a.w.bias_u[off + t];
            qv[i * hd + t] = qi[t] + a.w.bias_v[off + t];
            kh[i * hd + t] = ki[t];
            // Transposed on the way in: the context GEMM needs V as an
            // [out][in] = [head_dim][rows] weight.
            vt[t * rows + i] = vi[t];
        }
    }
    let mut ph = vec![0.0_f32; pos_rows * hd];
    for j in 0..pos_rows {
        ph[j * hd..(j + 1) * hd].copy_from_slice(&a.p[j * d + off..j * d + off + hd]);
    }

    // AC[i][j] = sum_t qu[i][t] * kh[j][t]
    let mut ac = vec![0.0_f32; rows * rows];
    kernels.linear_out_by_in(&qu, rows, hd, &kh, rows, None, &mut ac)?;
    // BD_wide[i][j] = sum_t qv[i][t] * ph[j][t]
    let mut bd_wide = vec![0.0_f32; rows * pos_rows];
    kernels.linear_out_by_in(&qv, rows, hd, &ph, pos_rows, None, &mut bd_wide)?;
    let mut bd = vec![0.0_f32; rows * rows];
    rel_shift(&bd_wide, rows, &mut bd)?;

    // Softmax stays scalar: O(rows^2) with no reuse, nothing to hand to a
    // matrix kernel. Heads run in parallel, so this no longer runs serially.
    for i in 0..rows {
        let row = &mut ac[i * rows..(i + 1) * rows];
        for (j, s) in row.iter_mut().enumerate() {
            *s = (*s + bd[i * rows + j]) * a.scale;
        }
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0_f32;
        for s in row.iter_mut() {
            *s = (*s - max).exp();
            sum += *s;
        }
        let inv = 1.0 / sum;
        for s in row.iter_mut() {
            *s *= inv;
        }
    }

    // ctx[i][t] = sum_j probs[i][j] * vt[t][j] = sum_j probs[i][j] * v_h[j][t]
    let mut ctx_h = vec![0.0_f32; rows * hd];
    kernels.linear_out_by_in(&ac, rows, rows, &vt, hd, None, &mut ctx_h)?;
    Ok(ctx_h)
}
/// Conformer convolution module:
/// `pointwise(2d) -> GLU -> depthwise(k9) -> BatchNorm -> SiLU -> pointwise`.
///
/// The pointwise stages are `k = 1` convolutions, i.e. per-timestep matmuls, so
/// they route through `linear_out_by_in`. Only the depthwise stage and the
/// BatchNorm need the channel-major `[channels][time]` layout, which is why this
/// transposes in and back out.
fn conv_module(
    x: &[f32],
    rows: usize,
    shape: EncoderShape,
    w: &BlockWeights,
    kernels: &dyn KernelBackend,
) -> Result<Vec<f32>> {
    let d = shape.d_model;
    // pointwise1: d -> 2d, then GLU halves back to d (time-major rows).
    let mut wide = vec![0.0_f32; rows * 2 * d];
    w.pw1.linear(kernels, x, rows, d, 2 * d, None, &mut wide)?;
    let mut gated = vec![0.0_f32; rows * d];
    glu_rows(kernels, &wide, rows, d, &mut gated)?;

    // depthwise + BatchNorm want [channels][time].
    let mut chan = transpose_2d(&gated, rows, d);
    let mut dw_out = vec![0.0_f32; d * rows];
    depthwise_bn_silu(kernels, &chan, d, rows, w, &mut dw_out)?;
    chan = transpose_2d(&dw_out, d, rows);

    let mut out = vec![0.0_f32; rows * d];
    w.pw2.linear(kernels, &chan, rows, d, d, None, &mut out)?;
    Ok(out)
}

/// Base for the sinusoidal relative-position table (NeMo `RelPositionalEncoding`).
pub const POS_BASE: f32 = 10_000.0;

/// Build the `[2*rows-1][d_model]` relative-position table this encoder expects.
///
/// Split out so the table can be diffed against the reference on its own. It is
/// a pure function of `rows`, which makes it the cheapest possible check and the
/// one most worth having: the table is shared by all 24 blocks, so an error in
/// it is an error everywhere at once and looks like a systemic attention bug.
pub fn rel_pos_table(rows: usize, shape: EncoderShape) -> Result<Vec<f32>> {
    ocelotl_kernels::relpos::sinusoidal_rel_pos_table(rows, shape.d_model, POS_BASE)
}

/// Run the full Conformer stack over a subsampler output of `[rows][d_model]`.
///
/// Consumes `x` in place and returns it, so a caller streaming several
/// utterances reuses one buffer. `blocks` must be ordered `0..n`.
pub fn encode(
    x: &mut [f32],
    rows: usize,
    shape: EncoderShape,
    blocks: &[BlockWeights],
    kernels: &dyn KernelBackend,
) -> Result<()> {
    if blocks.is_empty() {
        return Err(rt("encoder has no Conformer blocks"));
    }
    if rows == 0 {
        return Err(rt("encoder needs at least one frame"));
    }
    let pos = rel_pos_table(rows, shape)?;
    for w in blocks {
        block_forward(x, rows, &pos, shape, w, kernels)?;
    }
    Ok(())
}

/// Run one Conformer block in place on `x` (`[rows][d_model]`).
pub fn block_forward(
    x: &mut [f32],
    rows: usize,
    pos: &[f32],
    shape: EncoderShape,
    w: &BlockWeights,
    kernels: &dyn KernelBackend,
) -> Result<()> {
    let d = shape.d_model;
    if x.len() != rows * d {
        return Err(rt(format!(
            "block_forward x.len()={} does not match rows*d_model={}",
            x.len(),
            rows * d
        )));
    }
    let mut norm = vec![0.0_f32; rows * d];

    layer_norm_rows(kernels, x, rows, d, &w.norm_ff1_w, &w.norm_ff1_b, &mut norm);
    let ff1 = feed_forward(&norm, rows, shape, &w.ff1_l1, &w.ff1_l2, kernels)?;
    add_scaled_inplace(x, &ff1, 0.5)?;

    layer_norm_rows(
        kernels,
        x,
        rows,
        d,
        &w.norm_attn_w,
        &w.norm_attn_b,
        &mut norm,
    );
    let attn = self_attention(&norm, rows, pos, shape, w, kernels)?;
    add_scaled_inplace(x, &attn, 1.0)?;

    layer_norm_rows(
        kernels,
        x,
        rows,
        d,
        &w.norm_conv_w,
        &w.norm_conv_b,
        &mut norm,
    );
    let cv = conv_module(&norm, rows, shape, w, kernels)?;
    add_scaled_inplace(x, &cv, 1.0)?;

    layer_norm_rows(kernels, x, rows, d, &w.norm_ff2_w, &w.norm_ff2_b, &mut norm);
    let ff2 = feed_forward(&norm, rows, shape, &w.ff2_l1, &w.ff2_l2, kernels)?;
    add_scaled_inplace(x, &ff2, 0.5)?;

    layer_norm_rows(kernels, x, rows, d, &w.norm_out_w, &w.norm_out_b, &mut norm);
    x.copy_from_slice(&norm);
    Ok(())
}
