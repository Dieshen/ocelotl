//! Spike: what one Parakeet TDT decode step costs on the GPU, f32.
//!
//! One step is seven launches at the real shapes: two LSTM layers (a GEMV over
//! `[x; h]` into 2560 gates, then the pointwise cell), the joint's prediction
//! projection (640 x 640), the joint head (8198 x 640), and one argmax cube that
//! would also update the loop state. A window takes about 108 steps. The loop
//! is timed queued (one sync at the end, as a device-driven loop would run) and
//! with a host sync after every step (as a host-driven loop would).
//!
//! `cargo test --release -p ocelotl-kernels --features cubecl-vulkan
//! --test parakeet_decode_step_spike_gpu -- --ignored --nocapture`

#![cfg(feature = "cubecl-wgpu")]

use std::time::Instant;

use cubecl::prelude::*;
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

const GROUP: u32 = 32;
const OUTS_PER_CUBE: u32 = 8;

/// `y[o] = b[o] + W1[o]·x1 + W2[o]·x2`, 32 threads per output, 8 outputs per
/// cube; each group reads its weight rows coalesced and halves in shared memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv2(
    w1: &Array<f32>,
    x1: &Array<f32>,
    w2: &Array<f32>,
    x2: &Array<f32>,
    b: &Array<f32>,
    y: &mut Array<f32>,
    in1: usize,
    in2: usize,
    outs: usize,
) {
    let lane = UNIT_POS as usize % 32;
    let g = UNIT_POS as usize / 32;
    let o = CUBE_POS_X as usize * 8 + g;
    let mut red = SharedMemory::<f32>::new(256usize);
    let mut acc = f32::new(0.0);
    if o < outs {
        for i in range_stepped(lane, in1, 32usize) {
            acc += w1[o * in1 + i] * x1[i];
        }
        for i in range_stepped(lane, in2, 32usize) {
            acc += w2[o * in2 + i] * x2[i];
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
        y[o] = red[UNIT_POS as usize] + b[o];
    }
}

#[cube(launch_unchecked)]
fn lstm_point(
    gates: &Array<f32>,
    c: &Array<f32>,
    h_out: &mut Array<f32>,
    c_out: &mut Array<f32>,
    hidden: usize,
) {
    let k = ABSOLUTE_POS;
    if k < hidden {
        let i = f32::new(1.0) / (f32::new(1.0) + f32::exp(-gates[k]));
        let f = f32::new(1.0) / (f32::new(1.0) + f32::exp(-gates[hidden + k]));
        let gg = f32::tanh(gates[2 * hidden + k]);
        let o = f32::new(1.0) / (f32::new(1.0) + f32::exp(-gates[3 * hidden + k]));
        let nc = f * c[k] + i * gg;
        c_out[k] = nc;
        h_out[k] = o * f32::tanh(nc);
    }
}

/// One cube: argmax over the first `vocab` logits, written to `state[0]`.
#[cube(launch_unchecked)]
fn argmax_step(logits: &Array<f32>, state: &mut Array<f32>, vocab: usize) {
    let tid = UNIT_POS as usize;
    let mut best = SharedMemory::<f32>::new(256usize);
    let mut at = SharedMemory::<f32>::new(256usize);
    let mut bv = f32::new(-3.0e38);
    let mut bi = f32::new(0.0);
    for j in range_stepped(tid, vocab, 256usize) {
        if logits[j] > bv {
            bv = logits[j];
            bi = f32::cast_from(j as u32);
        }
    }
    best[tid] = bv;
    at[tid] = bi;
    sync_cube();
    let mut half = 128usize;
    while half > 0 {
        if tid < half && best[tid + half] > best[tid] {
            best[tid] = best[tid + half];
            at[tid] = at[tid + half];
        }
        sync_cube();
        half /= 2;
    }
    if tid == 0 {
        state[0] = at[0];
    }
}

fn data(len: usize, seed: u32, amp: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s as f32 / u32::MAX as f32) * 2.0 - 1.0) * amp
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU; timing only"]
fn decode_step_on_the_gpu() {
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let up = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
    let (h, vocab_all, vocab) = (640usize, 8198usize, 8193usize);
    let g = 4 * h;
    let w_ih = [up(&data(g * h, 1, 0.04)), up(&data(g * h, 2, 0.04))];
    let w_hh = [up(&data(g * h, 3, 0.04)), up(&data(g * h, 4, 0.04))];
    let b_g = [up(&data(g, 5, 0.1)), up(&data(g, 6, 0.1))];
    let w_pred = up(&data(h * h, 7, 0.04));
    let w_none = up(&[0.0]);
    let b_pred = up(&data(h, 8, 0.1));
    let w_head = up(&data(vocab_all * h, 9, 0.04));
    let b_head = up(&data(vocab_all, 10, 0.1));
    let x = up(&data(h, 11, 1.0));
    let hs = [up(&data(h, 12, 1.0)), up(&data(h, 13, 1.0))];
    let cs = [up(&data(h, 14, 1.0)), up(&data(h, 15, 1.0))];
    let (h_new, c_new) = (
        [up(&vec![0.0; h]), up(&vec![0.0; h])],
        [up(&vec![0.0; h]), up(&vec![0.0; h])],
    );
    let gates = up(&vec![0.0; g]);
    let hidden = up(&vec![0.0; h]);
    let logits = up(&vec![0.0; vocab_all]);
    let state = up(&[0.0; 4]);

    let gemv = |w1: &cubecl::server::Handle,
                x1: &cubecl::server::Handle,
                in1: usize,
                w2: &cubecl::server::Handle,
                x2: &cubecl::server::Handle,
                in2: usize,
                b: &cubecl::server::Handle,
                y: &cubecl::server::Handle,
                outs: usize| unsafe {
        gemv2::launch_unchecked::<WgpuRuntime>(
            &client,
            CubeCount::Static((outs as u32).div_ceil(OUTS_PER_CUBE), 1, 1),
            CubeDim::new_1d(GROUP * OUTS_PER_CUBE),
            ArrayArg::from_raw_parts(w1.clone(), outs * in1),
            ArrayArg::from_raw_parts(x1.clone(), in1),
            ArrayArg::from_raw_parts(w2.clone(), (outs * in2).max(1)),
            ArrayArg::from_raw_parts(x2.clone(), in2.max(1)),
            ArrayArg::from_raw_parts(b.clone(), outs),
            ArrayArg::from_raw_parts(y.clone(), outs),
            in1,
            in2,
            outs,
        );
    };
    let step = || {
        for l in 0..2 {
            let xin = if l == 0 { &x } else { &h_new[0] };
            gemv(&w_ih[l], xin, h, &w_hh[l], &hs[l], h, &b_g[l], &gates, g);
            unsafe {
                lstm_point::launch_unchecked::<WgpuRuntime>(
                    &client,
                    CubeCount::Static((h as u32).div_ceil(256), 1, 1),
                    CubeDim::new_1d(256),
                    ArrayArg::from_raw_parts(gates.clone(), g),
                    ArrayArg::from_raw_parts(cs[l].clone(), h),
                    ArrayArg::from_raw_parts(h_new[l].clone(), h),
                    ArrayArg::from_raw_parts(c_new[l].clone(), h),
                    h,
                );
            }
        }
        gemv(
            &w_pred, &h_new[1], h, &w_none, &w_none, 0, &b_pred, &hidden, h,
        );
        gemv(
            &w_head, &hidden, h, &w_none, &w_none, 0, &b_head, &logits, vocab_all,
        );
        unsafe {
            argmax_step::launch_unchecked::<WgpuRuntime>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(256),
                ArrayArg::from_raw_parts(logits.clone(), vocab_all),
                ArrayArg::from_raw_parts(state.clone(), 4),
                vocab,
            );
        }
    };
    let sync = || client.read_one(state.clone()).expect("sync");

    step();
    sync();
    // The timing means nothing unless the kernels compute: check the head GEMV
    // and the argmax against the host on the values the step just produced.
    let read = |hd: &cubecl::server::Handle| {
        f32::from_bytes(&client.read_one(hd.clone()).unwrap()).to_vec()
    };
    let (hid, got) = (read(&hidden), read(&logits));
    let (wh, bh) = (data(vocab_all * h, 9, 0.04), data(vocab_all, 10, 0.1));
    let want: Vec<f32> = (0..vocab_all)
        .map(|o| bh[o] + (0..h).map(|i| wh[o * h + i] * hid[i]).sum::<f32>())
        .collect();
    let worst = got
        .iter()
        .zip(&want)
        .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
    let scale = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    assert!(
        scale > 0.1 && worst <= 1e-5 * scale,
        "head GEMV off by {worst} (scale {scale})"
    );
    let arg = (0..vocab)
        .max_by(|&a, &b| want[a].total_cmp(&want[b]))
        .unwrap();
    assert_eq!(read(&state)[0] as usize, arg, "argmax");
    assert!(hid.iter().any(|v| *v != 0.0), "joint hidden never written");
    eprintln!("DECODE_SPIKE head GEMV max_abs={worst:.2e} scale={scale:.2e}, argmax {arg} matches");
    let steps = 108;
    for round in 0..3 {
        let t = Instant::now();
        for _ in 0..steps {
            step();
        }
        sync();
        let queued = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        for _ in 0..steps {
            step();
            sync();
        }
        let synced = t.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "DECODE_SPIKE round {round}: {steps} steps queued {queued:.2} ms ({:.1} us/step), host-synced {synced:.2} ms ({:.1} us/step)",
            queued * 1e3 / steps as f64,
            synced * 1e3 / steps as f64
        );
    }
}
