//! The greedy TDT loop on the GPU, f32 throughout.
//!
//! Five kernels per step, all reading the loop state from a small device
//! buffer, so the host never decides anything mid-loop:
//!
//! 1. LSTM gates, once per layer: `W_ih·x + W_hh·h + b_ih + b_hh`. Layer 0
//!    gathers its input row from the embedding at the state's previous token.
//! 2. LSTM cell, once per layer, into a *candidate* state.
//! 3. The joint's prediction projection of the last layer's candidate output.
//!
//!    Kernels 1-3 run only when the state says the prediction is stale (at the
//!    start, and after a non-blank); after a blank they return at once, which
//!    is the reference's "reuse the prediction after a blank".
//! 4. The joint head over `relu(pred_proj + enc_proj[t])`, the ReLU computed
//!    inline.
//! 5. One cube of control: argmax over the tokens (the first maximum, as the
//!    reference's strict `>` scan picks), argmax over the durations, record the
//!    step, commit the candidate state only on a non-blank, and advance `t` by
//!    the reference's three rules.
//!
//! The host launches steps in chunks of at most 32 and reads the 9-value state
//! between chunks to see whether the loop is done; the steps are read back once
//! at the end.

use std::sync::Arc;

use cubecl::prelude::*;
use ocelotl_core::Result;

use super::{GpuDevice, GpuRuntime, cubecl_wgpu_err, extract_wgpu_buf};
use crate::DeviceTensor;
use crate::transducer::{
    DeviceTransducer, TransducerOutput, TransducerShape, TransducerStep, TransducerWeights,
};

// Loop-state slots (u32).
const T: usize = 0;
const EMITTED: usize = 1;
const NSTEPS: usize = 2;
const NEED: usize = 3;
const PREV: usize = 4;
const DONE: usize = 5;
const EVALS: usize = 6;
const OVERFLOW: usize = 7;
const STATE_LEN: usize = 8;
/// u32 values per recorded step: frame, prev, token, duration index, duration.
const RECORD: usize = 5;
/// Outputs per GEMV cube; each output gets 32 threads.
const GEMV_OUTS: u32 = 8;
/// Most steps launched between two reads of the loop state.
const CHUNK_MAX: usize = 32;

/// `out[o] (+)= W1[o]·x1 + W2[o]·x2 + b1[o] + b2[o]` for 8 outputs per cube, 32
/// threads per output reading weight rows coalesced, halved in shared memory.
/// `x1` starts at `x1_offset`, plus `state[PREV] * in1` when `embed`; `x2` at
/// `x2_offset`. Skips the whole
/// cube when the loop is done or (`gated`) the prediction is current.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn tdt_gemv(
    w1: &Array<f32>,
    x1: &Array<f32>,
    w2: &Array<f32>,
    x2: &Array<f32>,
    b1: &Array<f32>,
    b2: &Array<f32>,
    out: &mut Array<f32>,
    state: &Array<u32>,
    in1: usize,
    in2: usize,
    outs: usize,
    x1_offset: usize,
    x2_offset: usize,
    #[comptime] embed: bool,
    #[comptime] gated: bool,
    #[comptime] two_bias: bool,
) {
    if state[DONE] == 1u32 {
        terminate!();
    }
    if gated && state[NEED] == 0u32 {
        terminate!();
    }
    let lane = UNIT_POS as usize % 32;
    let g = UNIT_POS as usize / 32;
    let o = CUBE_POS_X as usize * 8 + g;
    let mut red = SharedMemory::<f32>::new(256usize);
    let mut x1_base = x1_offset;
    if embed {
        x1_base += state[PREV] as usize * in1;
    }
    let mut acc = f32::new(0.0);
    if o < outs {
        for i in range_stepped(lane, in1, 32usize) {
            acc += w1[o * in1 + i] * x1[x1_base + i];
        }
        for i in range_stepped(lane, in2, 32usize) {
            acc += w2[o * in2 + i] * x2[x2_offset + i];
        }
    }
    red[UNIT_POS as usize] = acc;
    sync_cube();
    let mut half = 16usize;
    while half > 0 {
        if lane < half {
            red[UNIT_POS as usize] += red[UNIT_POS as usize + half];
        }
        sync_cube();
        half /= 2;
    }
    if lane == 0 && o < outs {
        let mut y = red[UNIT_POS as usize] + b1[o];
        if two_bias {
            y += b2[o];
        }
        out[o] = y;
    }
}

/// LSTM cell for one layer: gates `[i|f|g|o]` and the committed `c` at
/// `offset`, into the candidate `h`, `c` at the same offset.
#[cube(launch_unchecked)]
fn tdt_lstm_cell(
    gates: &Array<f32>,
    c: &Array<f32>,
    cand_h: &mut Array<f32>,
    cand_c: &mut Array<f32>,
    state: &Array<u32>,
    hidden: usize,
    offset: usize,
) {
    if state[DONE] == 1u32 || state[NEED] == 0u32 {
        terminate!();
    }
    let k = ABSOLUTE_POS;
    if k < hidden {
        let one = f32::new(1.0);
        let i = one / (one + f32::exp(-gates[k]));
        let f = one / (one + f32::exp(-gates[hidden + k]));
        let gg = f32::tanh(gates[2 * hidden + k]);
        let o = one / (one + f32::exp(-gates[3 * hidden + k]));
        let nc = f * c[offset + k] + i * gg;
        cand_c[offset + k] = nc;
        cand_h[offset + k] = o * f32::tanh(nc);
    }
}

/// Joint head: `logits[o] = b[o] + W[o]·relu(pp + enc[t])`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn tdt_joint_head(
    w: &Array<f32>,
    b: &Array<f32>,
    pp: &Array<f32>,
    enc: &Array<f32>,
    logits: &mut Array<f32>,
    state: &Array<u32>,
    jh: usize,
    outs: usize,
) {
    if state[DONE] == 1u32 {
        terminate!();
    }
    let lane = UNIT_POS as usize % 32;
    let g = UNIT_POS as usize / 32;
    let o = CUBE_POS_X as usize * 8 + g;
    let base = state[T] as usize * jh;
    let mut red = SharedMemory::<f32>::new(256usize);
    let mut acc = f32::new(0.0);
    if o < outs {
        for i in range_stepped(lane, jh, 32usize) {
            let hv = f32::max(pp[i] + enc[base + i], f32::new(0.0));
            acc += w[o * jh + i] * hv;
        }
    }
    red[UNIT_POS as usize] = acc;
    sync_cube();
    let mut half = 16usize;
    while half > 0 {
        if lane < half {
            red[UNIT_POS as usize] += red[UNIT_POS as usize + half];
        }
        sync_cube();
        half /= 2;
    }
    if lane == 0 && o < outs {
        logits[o] = red[UNIT_POS as usize] + b[o];
    }
}

/// One cube of 256: decide the step, record it, commit, advance.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn tdt_control(
    logits: &Array<f32>,
    durations: &Array<u32>,
    cand_h: &Array<f32>,
    cand_c: &Array<f32>,
    h: &mut Array<f32>,
    c: &mut Array<f32>,
    records: &mut Array<u32>,
    state: &mut Array<u32>,
    vocab: usize,
    n_durations: usize,
    blank: u32,
    max_tokens: u32,
    max_steps: u32,
    frames: u32,
    state_len: usize,
) {
    if state[DONE] == 1u32 {
        terminate!();
    }
    let tid = UNIT_POS as usize;
    let mut best = SharedMemory::<f32>::new(256usize);
    let mut at = SharedMemory::<u32>::new(256usize);
    let mut commit = SharedMemory::<u32>::new(1usize);

    // Each thread's first maximum over its strided slice, then a halving
    // reduction that keeps the larger value, or on a tie the smaller index:
    // together, the first maximum overall, as a strict `>` scan finds it.
    let mut bv = f32::new(-3.0e38);
    let mut bi = u32::new(0);
    let mut seen = false;
    for j in range_stepped(tid, vocab, 256usize) {
        if !seen || logits[j] > bv {
            bv = logits[j];
            bi = j as u32;
            seen = true;
        }
    }
    best[tid] = bv;
    if seen {
        at[tid] = bi;
    } else {
        at[tid] = vocab as u32; // larger than any real index: never wins a tie
    }
    sync_cube();
    let mut half = 128usize;
    while half > 0 {
        if tid < half {
            let ov = best[tid + half];
            let oi = at[tid + half];
            if ov > best[tid] || (ov == best[tid] && oi < at[tid]) {
                best[tid] = ov;
                at[tid] = oi;
            }
        }
        sync_cube();
        half /= 2;
    }

    if tid == 0 {
        let step = state[NSTEPS];
        if step >= max_steps {
            state[OVERFLOW] = 1u32;
            state[DONE] = 1u32;
            commit[0] = 0u32;
        } else {
            let token = at[0];
            let mut di = 0usize;
            let mut dv = logits[vocab];
            for d in 1..n_durations {
                if logits[vocab + d] > dv {
                    dv = logits[vocab + d];
                    di = d;
                }
            }
            let duration = durations[di];
            let t = state[T];
            let r = step as usize * 5;
            records[r] = t;
            records[r + 1] = state[PREV];
            records[r + 2] = token;
            records[r + 3] = di as u32;
            records[r + 4] = duration;
            state[NSTEPS] = step + 1;
            if state[NEED] == 1u32 {
                state[EVALS] = state[EVALS] + 1;
            }
            let mut emitted = state[EMITTED];
            if token != blank {
                commit[0] = 1u32;
                state[PREV] = token;
                state[NEED] = 1u32;
                emitted += 1;
            } else {
                commit[0] = 0u32;
                state[NEED] = 0u32;
            }
            let mut nt = t;
            if duration > 0 {
                nt = t + duration;
                emitted = 0u32;
            } else if token == blank || emitted == max_tokens {
                nt = t + 1;
                emitted = 0u32;
            }
            state[T] = nt;
            state[EMITTED] = emitted;
            if nt >= frames {
                state[DONE] = 1u32;
            }
        }
    }
    sync_cube();
    if commit[0] == 1u32 {
        for k in range_stepped(tid, state_len, 256usize) {
            h[k] = cand_h[k];
            c[k] = cand_c[k];
        }
    }
}

type Handle = cubecl::server::Handle;

struct Layer {
    w_ih: Handle,
    w_hh: Handle,
    b_ih: Handle,
    b_hh: Handle,
}

/// The decoder's weights resident on the GPU.
pub(super) struct GpuTransducer {
    client: ComputeClient<GpuRuntime>,
    shape: TransducerShape,
    embedding: Handle,
    layers: Vec<Layer>,
    pred_w: Handle,
    pred_b: Handle,
    head_w: Handle,
    head_b: Handle,
    durations: Handle,
    dummy: Handle,
}

impl GpuTransducer {
    pub(super) fn place(shape: &TransducerShape, w: &TransducerWeights<'_>) -> Result<Self> {
        w.validate(shape)?;
        let client = GpuRuntime::client(&GpuDevice::default());
        let up = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
        let durations: Vec<u32> = shape.durations.iter().map(|&d| d as u32).collect();
        Ok(Self {
            embedding: up(w.embedding),
            layers: w
                .layers
                .iter()
                .map(|l| Layer {
                    w_ih: up(l.weight_ih),
                    w_hh: up(l.weight_hh),
                    b_ih: up(l.bias_ih),
                    b_hh: up(l.bias_hh),
                })
                .collect(),
            pred_w: up(w.pred_proj_w),
            pred_b: up(w.pred_proj_b),
            head_w: up(w.head_w),
            head_b: up(w.head_b),
            durations: client.create_from_slice(u32::as_bytes(&durations)),
            dummy: up(&[0.0]),
            shape: shape.clone(),
            client,
        })
    }

    /// Launch [`tdt_gemv`]: `out = W1·x1[off1..] (+ W2·x2[off2..]) + b1 (+ b2)`.
    /// `x1_len`/`x2_len` are the whole buffers' lengths.
    #[allow(clippy::too_many_arguments)]
    fn gemv(
        &self,
        (w1, x1, x1_len, off1, in1): (&Handle, &Handle, usize, usize, usize),
        second: Option<(&Handle, &Handle, usize, usize, usize)>,
        (b1, b2): (&Handle, Option<&Handle>),
        out: &Handle,
        outs: usize,
        state: &Handle,
        embed: bool,
    ) {
        let (w2, x2, x2_len, off2, in2) = second.unwrap_or((&self.dummy, &self.dummy, 1, 0, 0));
        unsafe {
            tdt_gemv::launch_unchecked::<GpuRuntime>(
                &self.client,
                CubeCount::Static((outs as u32).div_ceil(GEMV_OUTS), 1, 1),
                CubeDim::new_1d(32 * GEMV_OUTS),
                ArrayArg::from_raw_parts(w1.clone(), outs * in1),
                ArrayArg::from_raw_parts(x1.clone(), x1_len),
                ArrayArg::from_raw_parts(w2.clone(), (outs * in2).max(1)),
                ArrayArg::from_raw_parts(x2.clone(), x2_len),
                ArrayArg::from_raw_parts(b1.clone(), outs),
                ArrayArg::from_raw_parts(
                    b2.unwrap_or(&self.dummy).clone(),
                    if b2.is_some() { outs } else { 1 },
                ),
                ArrayArg::from_raw_parts(out.clone(), outs),
                ArrayArg::from_raw_parts(state.clone(), STATE_LEN),
                in1,
                in2,
                outs,
                off1,
                off2,
                embed,
                true,
                b2.is_some(),
            );
        }
    }
}

impl DeviceTransducer for GpuTransducer {
    fn greedy(&self, encoder_projected: &DeviceTensor, frames: usize) -> Result<TransducerOutput> {
        let s = &self.shape;
        let (h, jh, width) = (s.pred_hidden, s.joint_hidden, s.joint_width());
        let enc = extract_wgpu_buf(encoder_projected)
            .ok_or_else(|| cubecl_wgpu_err("transducer: encoder output is not on this GPU"))?;
        if encoder_projected.len() != frames * jh {
            return Err(cubecl_wgpu_err(format!(
                "transducer: encoder output has {} values, expected {frames}x{jh}",
                encoder_projected.len()
            )));
        }
        let enc = enc.clone_handle();
        let layers = self.layers.len();
        let client = &self.client;
        let zeros = |n: usize| client.create_from_slice(f32::as_bytes(&vec![0.0_f32; n]));
        let (hs, cs, cand_h, cand_c) = (
            zeros(layers * h),
            zeros(layers * h),
            zeros(layers * h),
            zeros(layers * h),
        );
        let gates = zeros(4 * h);
        let pp = zeros(jh);
        let logits = zeros(width);
        let mut init = [0u32; STATE_LEN];
        init[NEED] = 1;
        init[PREV] = s.blank;
        init[DONE] = u32::from(frames == 0);
        let state = client.create_from_slice(u32::as_bytes(&init));
        // Steps can be at most `max_tokens_per_step` per frame (each frame
        // either advances or emits; a full budget forces it forward), and the
        // loop stops at `max_steps`.
        let capacity = (frames * s.max_tokens_per_step + 1).min(s.max_steps);
        let records =
            client.create_from_slice(u32::as_bytes(&vec![0u32; capacity.max(1) * RECORD]));

        let step = || {
            for l in 0..layers {
                let lw = &self.layers[l];
                let lh = layers * h;
                // Layer 0's input is the embedding row of the previous token;
                // layer l > 0 reads layer l-1's candidate output. Both add
                // W_hh times this layer's committed h.
                let x = if l == 0 {
                    (&lw.w_ih, &self.embedding, s.vocab * h, 0, h)
                } else {
                    (&lw.w_ih, &cand_h, lh, (l - 1) * h, h)
                };
                self.gemv(
                    x,
                    Some((&lw.w_hh, &hs, lh, l * h, h)),
                    (&lw.b_ih, Some(&lw.b_hh)),
                    &gates,
                    4 * h,
                    &state,
                    l == 0,
                );
                unsafe {
                    tdt_lstm_cell::launch_unchecked::<GpuRuntime>(
                        client,
                        CubeCount::Static((h as u32).div_ceil(256), 1, 1),
                        CubeDim::new_1d(256),
                        ArrayArg::from_raw_parts(gates.clone(), 4 * h),
                        ArrayArg::from_raw_parts(cs.clone(), layers * h),
                        ArrayArg::from_raw_parts(cand_h.clone(), layers * h),
                        ArrayArg::from_raw_parts(cand_c.clone(), layers * h),
                        ArrayArg::from_raw_parts(state.clone(), STATE_LEN),
                        h,
                        l * h,
                    );
                }
            }
            self.gemv(
                (&self.pred_w, &cand_h, layers * h, (layers - 1) * h, h),
                None,
                (&self.pred_b, None),
                &pp,
                jh,
                &state,
                false,
            );
            unsafe {
                tdt_joint_head::launch_unchecked::<GpuRuntime>(
                    client,
                    CubeCount::Static((width as u32).div_ceil(GEMV_OUTS), 1, 1),
                    CubeDim::new_1d(32 * GEMV_OUTS),
                    ArrayArg::from_raw_parts(self.head_w.clone(), width * jh),
                    ArrayArg::from_raw_parts(self.head_b.clone(), width),
                    ArrayArg::from_raw_parts(pp.clone(), jh),
                    ArrayArg::from_raw_parts(enc.clone(), (frames * jh).max(1)),
                    ArrayArg::from_raw_parts(logits.clone(), width),
                    ArrayArg::from_raw_parts(state.clone(), STATE_LEN),
                    jh,
                    width,
                );
                tdt_control::launch_unchecked::<GpuRuntime>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(256),
                    ArrayArg::from_raw_parts(logits.clone(), width),
                    ArrayArg::from_raw_parts(self.durations.clone(), s.durations.len()),
                    ArrayArg::from_raw_parts(cand_h.clone(), layers * h),
                    ArrayArg::from_raw_parts(cand_c.clone(), layers * h),
                    ArrayArg::from_raw_parts(hs.clone(), layers * h),
                    ArrayArg::from_raw_parts(cs.clone(), layers * h),
                    ArrayArg::from_raw_parts(records.clone(), capacity.max(1) * RECORD),
                    ArrayArg::from_raw_parts(state.clone(), STATE_LEN),
                    s.vocab,
                    s.durations.len(),
                    s.blank,
                    s.max_tokens_per_step as u32,
                    s.max_steps.min(capacity) as u32,
                    frames as u32,
                    layers * h,
                );
            }
        };

        let read_state = || -> Result<Vec<u32>> {
            let bytes = client
                .read_one(state.clone())
                .map_err(|e| cubecl_wgpu_err(format!("transducer state readback: {e:?}")))?;
            Ok(u32::from_bytes(&bytes).to_vec())
        };
        let mut st = init.to_vec();
        while st[DONE] == 0 {
            // Launch about as many steps as the remaining frames will need
            // (a step advances 0-4 frames; about 0.6 steps per frame in real
            // speech), between 4 and 32, so the last chunk wastes few launches
            // on a finished loop. Correctness does not depend on this number.
            let remaining = frames.saturating_sub(st[T] as usize);
            let chunk = (remaining * 3 / 5).clamp(4, CHUNK_MAX);
            for _ in 0..chunk {
                step();
            }
            st = read_state()?;
        }
        if st[OVERFLOW] == 1 {
            return Err(cubecl_wgpu_err(format!(
                "TDT decode exceeded {} steps at frame {} of {frames}",
                s.max_steps.min(capacity),
                st[T]
            )));
        }
        let n = st[NSTEPS] as usize;
        let bytes = client
            .read_one(records.clone())
            .map_err(|e| cubecl_wgpu_err(format!("transducer records readback: {e:?}")))?;
        let rec = u32::from_bytes(&bytes);
        let mut out = TransducerOutput {
            prednet_evals: st[EVALS] as usize,
            ..Default::default()
        };
        for r in rec[..n * RECORD].chunks_exact(RECORD) {
            let step = TransducerStep {
                frame: r[0] as usize,
                prev_token: r[1],
                token: r[2],
                duration_index: r[3] as usize,
                duration: r[4] as usize,
            };
            if step.token != s.blank {
                out.tokens.push(step.token);
                out.frames.push(step.frame);
            }
            out.steps.push(step);
        }
        Ok(out)
    }
}

/// Place a transducer on the default GPU.
pub(super) fn place(
    shape: &TransducerShape,
    weights: &TransducerWeights<'_>,
) -> Result<Box<dyn DeviceTransducer>> {
    Ok(Box::new(GpuTransducer::place(shape, weights)?))
}

#[allow(dead_code)]
fn _assert_send_sync(_: Arc<GpuTransducer>) {}
