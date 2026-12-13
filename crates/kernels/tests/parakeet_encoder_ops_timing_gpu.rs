//! Where the Parakeet encoder's GPU time goes, by operation.
//!
//! Each device op runs at the real shapes of one 15 s window (188 rows,
//! `d_model` 1024, FFN 4096, 8 heads x 128), `REPS` launches back to back, then
//! one 1-value readback to wait for the queue. Per-op time times the op's count
//! per window (24 blocks) gives an attribution whose sum is checked by eye
//! against the measured encoder total. Timing only, no assertions on speed.
//!
//! `cargo test --release -p ocelotl-kernels --features cubecl-vulkan
//! --test parakeet_encoder_ops_timing_gpu -- --ignored --nocapture`

#![cfg(feature = "cubecl-wgpu")]

use std::time::Instant;

use ocelotl_kernels::conformer::RelPosAttentionShape;
use ocelotl_kernels::{CubeClKernelBackend, DeviceTensor, KernelBackend, LinearWeight};

const REPS: usize = 50;
const ROWS: usize = 188;
const D: usize = 1024;
const FFN: usize = 4096;
const HEADS: usize = 8;
const BLOCKS: usize = 24;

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

/// Microseconds per launch of `op`, with the queue drained before and after.
fn time(sync: &DeviceTensor, mut op: impl FnMut()) -> f64 {
    op();
    sync.to_host_owned().unwrap();
    let t = Instant::now();
    for _ in 0..REPS {
        op();
    }
    sync.to_host_owned().unwrap();
    t.elapsed().as_secs_f64() * 1e6 / REPS as f64
}

#[test]
#[ignore = "needs a GPU; timing only"]
fn encoder_op_attribution() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let up = |v: &[f32]| gpu.upload(v).unwrap();
    let sync = up(&[0.0]);
    let x = up(&data(ROWS * D, 1, 1.0));
    let wide = up(&data(ROWS * FFN, 2, 1.0));
    let (lnw, lnb) = (up(&data(D, 3, 1.0)), up(&data(D, 4, 0.1)));
    let place = |o: usize, i: usize, s: u32| {
        gpu.place_linear(&LinearWeight::F32(data(o * i, s, 0.03)), o, i)
            .unwrap()
    };
    let (w_up, w_down, w_dd, w_pw1) = (
        place(FFN, D, 5),
        place(D, FFN, 6),
        place(D, D, 7),
        place(2 * D, D, 8),
    );
    let pos = up(&data((2 * ROWS - 1) * D, 9, 1.0));
    let (q, k, v, p) = (
        up(&data(ROWS * D, 10, 1.0)),
        up(&data(ROWS * D, 11, 1.0)),
        up(&data(ROWS * D, 12, 1.0)),
        up(&data((2 * ROWS - 1) * D, 13, 1.0)),
    );
    let (bu, bv) = (up(&data(D, 14, 0.1)), up(&data(D, 15, 0.1)));
    let (dw, sc, sh) = (
        up(&data(D * 9, 16, 0.3)),
        up(&data(D, 17, 1.0)),
        up(&data(D, 18, 0.1)),
    );
    let out_d = gpu.alloc(ROWS * D).unwrap();
    let out_f = gpu.alloc(ROWS * FFN).unwrap();
    let out_2d = gpu.alloc(ROWS * 2 * D).unwrap();
    let out_p = gpu.alloc((2 * ROWS - 1) * D).unwrap();
    let shape = RelPosAttentionShape {
        rows: ROWS,
        heads: HEADS,
        head_dim: D / HEADS,
        scale: 1.0 / ((D / HEADS) as f32).sqrt(),
    };

    // (name, launches per block, microseconds per launch)
    let rows: Vec<(&str, usize, f64)> = vec![
        (
            "layer_norm",
            5,
            time(&sync, || {
                gpu.layer_norm_d(&x, ROWS, D, &lnw, &lnb, 1e-5, &out_d)
                    .unwrap()
            }),
        ),
        (
            "linear 1024->4096",
            2,
            time(&sync, || {
                gpu.linear_placed_d(&x, ROWS, &w_up, None, &out_f).unwrap()
            }),
        ),
        (
            "linear 4096->1024",
            2,
            time(&sync, || {
                gpu.linear_placed_d(&wide, ROWS, &w_down, None, &out_d)
                    .unwrap()
            }),
        ),
        (
            "linear 1024->1024 (q,k,v,o,pw2)",
            5,
            time(&sync, || {
                gpu.linear_placed_d(&x, ROWS, &w_dd, None, &out_d).unwrap()
            }),
        ),
        (
            "linear pos 375x1024->1024",
            1,
            time(&sync, || {
                gpu.linear_placed_d(&pos, 2 * ROWS - 1, &w_dd, None, &out_p)
                    .unwrap()
            }),
        ),
        (
            "linear 1024->2048 (pw1)",
            1,
            time(&sync, || {
                gpu.linear_placed_d(&x, ROWS, &w_pw1, None, &out_2d)
                    .unwrap()
            }),
        ),
        (
            "silu 188x4096",
            2,
            time(&sync, || gpu.silu_inplace_d(&out_f).unwrap()),
        ),
        (
            "add_scaled",
            4,
            time(&sync, || gpu.add_scaled_inplace_d(&out_d, &x, 0.5).unwrap()),
        ),
        (
            "relpos_attention",
            1,
            time(&sync, || {
                gpu.relpos_attention_d(&q, &k, &v, &p, &bu, &bv, shape, &out_d)
                    .unwrap()
            }),
        ),
        (
            "glu",
            1,
            time(&sync, || gpu.glu_d(&out_2d, ROWS, D, &out_d).unwrap()),
        ),
        (
            "depthwise_affine_silu",
            1,
            time(&sync, || {
                gpu.depthwise_affine_silu_d(&out_d, ROWS, D, &dw, 9, &sc, &sh, &x)
                    .unwrap()
            }),
        ),
        (
            "alloc 188x1024",
            13,
            time(&sync, || drop(gpu.alloc(ROWS * D).unwrap())),
        ),
    ];
    let mut total = 0.0;
    for (name, per_block, us) in &rows {
        let window_ms = us * (*per_block * BLOCKS) as f64 / 1e3;
        total += window_ms;
        eprintln!(
            "ENC_OP {name:<34} {us:>8.1} us x {:>3} = {window_ms:>6.2} ms",
            per_block * BLOCKS
        );
    }
    eprintln!("ENC_OP total {total:.2} ms per window");
}
