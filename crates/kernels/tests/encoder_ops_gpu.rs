//! `cubecl_backend::encoder_ops` against the CPU kernels, and their timing.
//!
//! Needs a GPU, so ignored by default:
//! `cargo test --release -p ocelotl-kernels --features cubecl-vulkan
//! --test encoder_ops_gpu -- --ignored --nocapture --test-threads 1`

#![cfg(feature = "_gpu")]

use std::time::Instant;

use ocelotl_kernels::cubecl_backend::{Precision, RowsWeight, Turn};
use ocelotl_kernels::encoder::{FullAttentionShape, RopeTables};
use ocelotl_kernels::rope::rope_tables_ggml;
use ocelotl_kernels::{CpuKernelBackend, CubeClKernelBackend, KernelBackend};

fn data(len: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32 - 0.5) * 4.0
        })
        .collect()
}

/// Normalized mean squared error, held to llama.cpp's limit for a backend
/// against its CPU on everything but a matrix product, `1e-7`.
fn assert_close(what: &str, got: &[f32], want: &[f32]) {
    assert_within(1e-7, what, got, want);
}

fn assert_within(limit: f64, what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}");
    let sq = |v: f64| v * v;
    let error: f64 = got
        .iter()
        .zip(want)
        .map(|(a, b)| sq(f64::from(a - b)))
        .sum();
    let nmse = error / want.iter().map(|v| sq(f64::from(*v))).sum::<f64>();
    assert!(nmse < limit, "{what}: NMSE {nmse:e}");
}

/// Whether this runtime multiplies Q8_0 weights as bytes. The others leave the
/// inputs in floating point.
const BYTES: bool = cfg!(any(
    feature = "cubecl-vulkan",
    feature = "cubecl-hip",
    feature = "cubecl-cuda"
));

/// What Q8_0 weights are multiplied by there: each 32 inputs rounded to 127 steps of
/// the largest.
fn round_blocks(x: &[f32]) -> Vec<f32> {
    x.chunks(32)
        .flat_map(|block| {
            let step = block.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
            block.iter().map(move |v| match step > 0.0 {
                true => (v / step).round() * step,
                false => 0.0,
            })
        })
        .collect()
}

/// Leave NaN in the memory the next buffers will come from. Fresh device memory
/// is zero, which hides a kernel that reads what it never wrote.
fn soil(gpu: &CubeClKernelBackend, len: usize) {
    let nan = vec![f32::NAN; len];
    let held: Vec<_> = (0..6).map(|_| gpu.upload(&nan).unwrap()).collect();
    held.last().unwrap().to_host_owned().unwrap();
}

#[test]
#[ignore = "needs a GPU"]
fn rmsnorm_rows_matches_the_cpu() {
    let (gpu, cpu) = (CubeClKernelBackend::new_gpu(0), CpuKernelBackend::scalar());
    // Narrower than the workgroup, off its multiples, and more rows than one
    // dispatch axis holds.
    for (rows, hidden) in [
        (1, 640),
        (1, 2560),
        (1, 40),
        (3, 40),
        (129, 1023),
        (512, 256),
        (70_000, 8),
    ] {
        let (x, w) = (data(rows * hidden, 1), data(hidden, 2));
        let mut want = vec![0.0; x.len()];
        cpu.rmsnorm(&x, rows, hidden, &w, 1e-6, &mut want).unwrap();
        soil(&gpu, x.len());
        let out = gpu.alloc(x.len()).unwrap();
        let (x, w) = (gpu.upload(&x).unwrap(), gpu.upload(&w).unwrap());
        gpu.rmsnorm_rows_d(&x, hidden, &w, 1e-6, &out).unwrap();
        let got = out.to_host_owned().unwrap();
        assert_close(&format!("rmsnorm {rows}x{hidden}"), &got, &want);
        assert!(gpu.rmsnorm_rows_d(&x, hidden + 1, &w, 1e-6, &out).is_err());
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_norm_with_what_follows_it_matches_the_cpu() {
    let (gpu, cpu) = (CubeClKernelBackend::new_gpu(0), CpuKernelBackend::scalar());
    let up = |x: &[f32]| gpu.upload(x).unwrap();
    // More threads than half a row has values, and heads of one position.
    for (positions, heads, hidden) in [
        (1, 1, 2560),
        (1, 8, 256),
        (5, 2, 512),
        (33, 3, 40),
        (2, 1, 1024),
    ] {
        let rows = positions * heads;
        let what = format!("{positions} positions, {heads} heads of {hidden}");
        let (x, w) = (data(rows * hidden, 1), data(hidden, 2));
        let mut normed = vec![0.0; x.len()];
        cpu.rmsnorm(&x, rows, hidden, &w, 1e-6, &mut normed)
            .unwrap();
        let (x, w) = (up(&x), up(&w));

        let residual = data(rows * hidden, 3);
        let sum = up(&residual);
        gpu.rmsnorm_add_d(&x, hidden, &w, 1e-6, &sum).unwrap();
        let want: Vec<f32> = normed.iter().zip(&residual).map(|(n, r)| n + r).collect();
        assert_close(&what, &sum.to_host_owned().unwrap(), &want);
        let short = up(&residual[1..]);
        assert!(gpu.rmsnorm_add_d(&x, hidden, &w, 1e-6, &short).is_err());

        let tables = RopeTables::new(hidden, &[positions], 1e4).unwrap();
        let mut turned = normed.clone();
        cpu.rope_rows(&mut turned, heads, &tables).unwrap();
        let half = hidden / 2;
        let (cos, sin): (Vec<f32>, Vec<f32>) = (0..positions * half)
            .map(|i| {
                let frequency = 1e4_f32.powf(-2.0 * (i % half) as f32 / hidden as f32);
                let angle = (i / half) as f32 * frequency;
                (angle.cos(), angle.sin())
            })
            .unzip();
        let short = up(&cos[1..]);
        let (cos, sin) = (up(&cos), up(&sin));
        let turn = |sin| Turn {
            cos: &cos,
            sin,
            heads,
            width: hidden,
        };
        for (rope, want) in [(None, &normed), (Some(turn(&sin)), &turned)] {
            // Into the middle of a longer buffer, which keeps the rest.
            let (from, spare) = (3 * heads * hidden, 2 * hidden);
            let to = from + want.len();
            let around = data(to + spare, 4);
            let out = up(&around);
            let after = gpu.text_spans_after(positions, 3).unwrap();
            gpu.rmsnorm_into_d(&x, hidden, &w, 1e-6, rope, &out, Some(&after))
                .unwrap();
            let got = out.to_host_owned().unwrap();
            assert_close(&what, &got[from..to], want);
            assert!(got[..from] == around[..from], "{what}: wrote before");
            assert!(got[to..] == around[to..], "{what}: wrote after");
            let after = gpu.text_spans_after(positions, 6).unwrap();
            let result = gpu.rmsnorm_into_d(&x, hidden, &w, 1e-6, rope, &out, Some(&after));
            assert!(result.is_err(), "{what}: past the end");
            let out = up(&around);
            gpu.rmsnorm_into_d(&x, hidden, &w, 1e-6, rope, &out, None)
                .unwrap();
            let got = out.to_host_owned().unwrap();
            assert_close(&what, &got[..want.len()], want);
            assert!(got[want.len()..] == around[want.len()..], "{what}: start");
        }
        let (rope, out) = (Some(turn(&short)), up(&normed));
        let result = gpu.rmsnorm_into_d(&x, hidden, &w, 1e-6, rope, &out, None);
        assert!(result.is_err(), "{what}: a short table");
    }
}

/// Two or three steps in one launch, against the steps.
#[test]
#[ignore = "needs a GPU"]
fn joined_steps_match_the_cpu() {
    let (gpu, cpu) = (CubeClKernelBackend::new_gpu(0), CpuKernelBackend::scalar());
    let up = |x: &[f32]| gpu.upload(x).unwrap();
    // One row takes more threads than many; and a width off their multiples.
    for (rows, hidden) in [(1, 2048), (3, 2048), (70, 128), (9, 12)] {
        let what = format!("{rows} rows of {hidden}");
        let (x, y) = (data(rows * hidden, 1), data(rows * hidden, 2));
        // Small enough for epsilon to matter.
        let x: Vec<f32> = x.iter().map(|x| x * 1e-3).collect();
        let y: Vec<f32> = y.iter().map(|y| y * 1e-3).collect();
        let w = data(hidden, 3);
        let sum: Vec<f32> = x.iter().zip(&y).map(|(x, y)| x + y).collect();
        let normed = |x: &[f32]| {
            let mut out = vec![0.0; x.len()];
            cpu.rmsnorm(x, rows, hidden, &w, 1e-6, &mut out).unwrap();
            out
        };
        soil(&gpu, x.len());
        let (on_device, weight) = (up(&x), up(&w));
        let got = gpu
            .add_rmsnorm_d(&on_device, &up(&y), &weight, 1e-6)
            .unwrap();
        assert_close(&what, &on_device.to_host_owned().unwrap(), &sum);
        assert_close(&what, &got.to_host_owned().unwrap(), &normed(&sum));
        let short = up(&y[1..]);
        assert!(
            gpu.add_rmsnorm_d(&on_device, &short, &weight, 1e-6)
                .is_err()
        );

        let mut gate = data(rows * hidden, 4);
        gate[..2].copy_from_slice(&[-200.0, 200.0]);
        let mut want = gate.clone();
        cpu.silu_gate(&mut want, &normed(&x)).unwrap();
        let gated = up(&gate);
        gpu.silu_gate_rmsnorm_d(&gated, &up(&x), &weight, 1e-6)
            .unwrap();
        assert_close(&what, &gated.to_host_owned().unwrap(), &want);
        assert!(
            gpu.silu_gate_rmsnorm_d(&short, &up(&x), &weight, 1e-6)
                .is_err()
        );

        let mut want = gate.clone();
        cpu.silu_gate(&mut want, &y).unwrap();
        let rows = gate.chunks_exact(hidden).zip(y.chunks_exact(hidden));
        let halves: Vec<f32> = rows.flat_map(|(gate, up)| [gate, up].concat()).collect();
        let got = gpu.silu_gate_halves_d(&up(&halves), hidden).unwrap();
        assert_close(&what, &got.to_host_owned().unwrap(), &want);
        assert!(gpu.silu_gate_halves_d(&up(&halves), hidden + 4).is_err());
    }
}

/// Qwen3.5 turns the first quarter of a head, whose values pair up among themselves.
#[test]
#[ignore = "needs a GPU"]
fn a_part_of_a_row_can_turn() {
    let (gpu, cpu) = (CubeClKernelBackend::new_gpu(0), CpuKernelBackend::scalar());
    let up = |x: &[f32]| gpu.upload(x).unwrap();
    // More of a row left over than the workgroup has threads, and less.
    for (hidden, width) in [(256, 64), (12, 8), (40, 2), (256, 256)] {
        let (positions, heads) = (5, 3);
        let rows = positions * heads;
        let (x, w) = (data(rows * hidden, 1), data(hidden, 2));
        let mut want = vec![0.0; x.len()];
        cpu.rmsnorm(&x, rows, hidden, &w, 1e-6, &mut want).unwrap();
        for (row, values) in want.chunks_exact_mut(hidden).enumerate() {
            cpu.rope_apply_inplace(&mut values[..width], width, row / heads, 1e4)
                .unwrap();
        }
        let (cos, sin) = rope_tables_ggml(width, 0..positions, 1e4, None).unwrap();
        let (x, w, cos, sin) = (up(&x), up(&w), up(&cos), up(&sin));
        let run = |width| {
            soil(&gpu, want.len());
            let out = gpu.alloc(want.len()).unwrap();
            let turn = Turn {
                cos: &cos,
                sin: &sin,
                heads,
                width,
            };
            gpu.rmsnorm_into_d(&x, hidden, &w, 1e-6, Some(turn), &out, None)
                .map(|()| out)
        };
        let got = run(width).unwrap().to_host_owned().unwrap();
        assert_close(&format!("{width} of {hidden}"), &got, &want);
        for width in [0, width - 1, hidden + 2] {
            assert!(run(width).is_err(), "{width} of {hidden}");
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn linear_rows_matches_the_cpu() {
    let (gpu, cpu) = (CubeClKernelBackend::new_gpu(0), CpuKernelBackend::scalar());
    // Rows, outputs and the inner dimension on and off their tile, and rows on
    // both sides of each change of tile.
    for (rows, inp, out) in [
        (1, 4, 1),
        (1, 2560, 256),
        (3, 256, 2560),
        (4, 644, 33),
        (5, 644, 33),
        (16, 644, 33),
        (17, 132, 32),
        (32, 68, 31),
        (33, 640, 64),
        (77, 644, 131),
        (256, 36, 257),
        (257, 100, 130),
    ] {
        let (x, w) = (data(rows * inp, 3), data(out * inp, 4));
        let mut want = vec![0.0; rows * out];
        cpu.linear_out_by_in(&x, rows, inp, &w, out, None, &mut want)
            .unwrap();
        let x = gpu.upload(&x).unwrap();
        for precision in [Precision::F32, Precision::F16] {
            let w = gpu.place_rows_weight(&w, inp, out, precision).unwrap();
            soil(&gpu, rows * out);
            let o = gpu.alloc(rows * out).unwrap();
            gpu.linear_rows_d(&x, &w, &o).unwrap();
            let what = format!("linear {rows}x{inp}->{out} {:?}", w.precision());
            // llama.cpp allows a backend's matrix product 5e-4.
            let limit = match w.precision() {
                Precision::F32 => 1e-7,
                Precision::F16 => 1e-6,
            };
            assert_within(limit, &what, &o.to_host_owned().unwrap(), &want);
            let short = gpu.alloc(rows * out + 1).unwrap();
            assert!(gpu.linear_rows_d(&x, &w, &short).is_err());
        }
        assert!(
            gpu.place_rows_weight(&w, inp + 1, out, Precision::F32)
                .is_err()
        );
    }
}

/// The same bits as from the same weights in f32, whatever reads them.
#[test]
#[ignore = "needs a GPU"]
fn bf16_weights_give_the_products_of_their_f32_values() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    for (rows, inp, out) in [
        (1, 4, 1),
        (1, 2560, 1075),
        (1, 644, 33),
        (3, 644, 33),
        (300, 644, 131),
    ] {
        let bits: Vec<u16> = data(out * inp, 4)
            .iter()
            .map(|w| (w.to_bits() >> 16) as u16)
            .collect();
        let wide: Vec<f32> = bits
            .iter()
            .map(|bits| f32::from_bits(u32::from(*bits) << 16))
            .collect();
        let x = gpu.upload(&data(rows * inp, 3)).unwrap();
        let product = |w: RowsWeight| {
            soil(&gpu, rows * out);
            let o = gpu.alloc(rows * out).unwrap();
            gpu.linear_rows_d(&x, &w, &o).unwrap();
            let o = o.to_host_owned().unwrap();
            o.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        let want = product(
            gpu.place_rows_weight(&wide, inp, out, Precision::F32)
                .unwrap(),
        );
        assert!(want.iter().any(|v| *v != 0));
        let got = product(gpu.place_rows_bf16(&bits, inp, out).unwrap());
        assert!(got == want, "{rows}x{inp}->{out}");
        assert!(gpu.place_rows_bf16(&bits, inp + 1, out).is_err());
    }
}

#[test]
#[ignore = "needs a GPU"]
fn q8_0_weights_match_their_f32_values() {
    let (gpu, cpu) = (CubeClKernelBackend::new_gpu(0), CpuKernelBackend::scalar());
    // Rows on every tile, outputs and inputs off them.
    for (rows, inp, out) in [
        (1, 32, 1),
        (16, 640, 33),
        (15, 1024, 32),
        (17, 96, 33),
        (77, 640, 131),
        (300, 1024, 130),
    ] {
        // Every byte value, with scales of both signs' worth of exponents.
        let raw: Vec<u8> = (0..out * inp / 32)
            .flat_map(|b| {
                let scale = half::f16::from_f32(0.001 * (1 + b % 97) as f32);
                let q = (0..32).map(move |j| (b * 37 + j * 11) as u8);
                scale.to_le_bytes().into_iter().chain(q)
            })
            .collect();
        let wide = ocelotl_kernels::q8_0::dequantize_rows(&raw);
        let x = data(rows * inp, 14);
        let mut want = vec![0.0; rows * out];
        let seen = if BYTES { round_blocks(&x) } else { x.clone() };
        cpu.linear_out_by_in(&seen, rows, inp, &wide, out, None, &mut want)
            .unwrap();
        let w = gpu.place_rows_q8_0(&raw, inp, out).unwrap();
        let x = gpu.upload(&x).unwrap();
        soil(&gpu, rows * out);
        let o = gpu.alloc(rows * out).unwrap();
        gpu.linear_rows_d(&x, &w, &o).unwrap();
        let what = format!("q8 {rows}x{inp}->{out}");
        assert_within(1e-6, &what, &o.to_host_owned().unwrap(), &want);
        assert!(gpu.place_rows_q8_0(&raw[1..], inp, out).is_err());
    }
}

#[test]
#[ignore = "needs a GPU"]
fn q8_0_keeps_broken_rows_broken_and_empty_rows_empty() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    // One output, the sum of 64 inputs times 0.5.
    let block = [&half::f16::from_f32(0.5).to_le_bytes()[..], &[1; 32]].concat();
    let w = gpu.place_rows_q8_0(&block.repeat(2), 64, 1).unwrap();
    let mut x = vec![1.0; 6 * 64];
    x[..64].fill(f32::NAN);
    x[64 + 40] = f32::NAN;
    x[2 * 64 + 3] = f32::INFINITY;
    x[3 * 64..4 * 64].fill(0.0);
    // Past f16, which the others round to.
    let tiny = if BYTES { 1e-30 } else { 1e-3 };
    x[4 * 64..5 * 64].fill(tiny);
    let o = gpu.alloc(6).unwrap();
    gpu.linear_rows_d(&gpu.upload(&x).unwrap(), &w, &o).unwrap();
    let got = o.to_host_owned().unwrap();
    assert!(got[..3].iter().all(|v| !v.is_finite()), "{got:?}");
    assert_eq!(got[3], 0.0);
    assert!((got[4] / (32.0 * tiny) - 1.0).abs() < 1e-3, "{got:?}");
    assert!((got[5] - 32.0).abs() < 1e-3, "{got:?}");
}

#[test]
#[ignore = "needs a GPU"]
fn weights_f16_cannot_hold_stay_f32() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let place = |w: &[f32]| gpu.place_rows_weight(w, 4, 1, Precision::F16).unwrap();
    assert_eq!(place(&[1.0, 2.0, 7e4, 0.0]).precision(), Precision::F32);
}

#[test]
#[ignore = "needs a GPU"]
fn gates_match_the_cpu() {
    let (gpu, cpu) = (CubeClKernelBackend::new_gpu(0), CpuKernelBackend::scalar());
    let mut gate: Vec<f32> = data(4096, 12).iter().map(|v| v * 6.0).collect();
    gate.extend([0.0, -200.0, 200.0, -1e30]);
    let up = data(gate.len(), 13);
    let run = |silu: bool| {
        let mut want = gate.clone();
        soil(&gpu, gate.len());
        let (g, u) = (gpu.upload(&gate).unwrap(), gpu.upload(&up).unwrap());
        if silu {
            cpu.silu_gate(&mut want, &up).unwrap();
            gpu.silu_gate_d(&g, &u).unwrap();
        } else {
            cpu.gelu_gate(&mut want, &up).unwrap();
            gpu.gelu_gate_d(&g, &u).unwrap();
        }
        // The CPU's GELU rounds to f16, as ggml's does.
        let limit = if silu { 1e-12 } else { 5e-7 };
        assert_within(limit, "gate", &g.to_host_owned().unwrap(), &want);
    };
    run(true);
    run(false);

    let want: Vec<f32> = (gate.iter().zip(&up))
        .map(|(gate, up)| up / (1.0 + (-gate.max(-88.0)).exp()))
        .collect();
    let (g, u) = (gpu.upload(&gate).unwrap(), gpu.upload(&up).unwrap());
    gpu.sigmoid_gate_d(&g, &u).unwrap();
    assert_within(1e-12, "sigmoid", &g.to_host_owned().unwrap(), &want);
}

#[test]
#[ignore = "needs a GPU"]
fn attention_full_matches_the_cpu() {
    let (gpu, cpu) = (CubeClKernelBackend::new_gpu(0), CpuKernelBackend::scalar());
    // One text and several of mixed lengths, on and off the block and the
    // stage; shared and unshared heads; a head wider than one workgroup.
    let cases: [(&[usize], usize, usize, usize); 7] = [
        (&[1], 4, 1, 256),
        (&[3], 2, 2, 12),
        (&[64], 3, 3, 256),
        (&[77], 16, 8, 128),
        (&[70], 2, 1, 516),
        (&[5, 139, 64, 1, 65], 4, 1, 256),
        (&[130, 7, 129], 16, 8, 128),
    ];
    for (lengths, q_heads, kv_heads, head_dim) in cases {
        // Windows inside a stage, across its edge and across a block, and one
        // longer than any text.
        let windows = [Some(1), Some(7), Some(65), Some(500)].map(|w| (true, w));
        for (causal, window) in [(true, None), (false, None)].into_iter().chain(windows) {
            let rows: usize = lengths.iter().sum();
            let shape = |rows| FullAttentionShape {
                rows,
                past: 0,
                q_heads,
                kv_heads,
                head_dim,
                causal,
                window,
                scale: 1.0 / (head_dim as f32).sqrt(),
            };
            let (qd, kd) = (q_heads * head_dim, kv_heads * head_dim);
            let (q, k, v) = (data(rows * qd, 9), data(rows * kd, 10), data(rows * kd, 11));
            // The CPU runs the texts one at a time.
            let mut want = vec![0.0; q.len()];
            let mut at = 0;
            for &n in lengths {
                let (a, b) = (at * qd..(at + n) * qd, at * kd..(at + n) * kd);
                let out = &mut want[a.clone()];
                cpu.attention_full(&q[a], &k[b.clone()], &v[b], shape(n), out)
                    .unwrap();
                at += n;
            }
            soil(&gpu, q.len());
            let out = gpu.alloc(q.len()).unwrap();
            let up = |x: &[f32]| gpu.upload(x).unwrap();
            let (q, k, v) = (up(&q), up(&k), up(&v));
            let spans = gpu.text_spans(lengths).unwrap();
            gpu.attention_full_d(&q, &k, &v, &spans, shape(rows), &out)
                .unwrap();
            let what = format!("{lengths:?} {:?}", shape(rows));
            assert_close(&what, &out.to_host_owned().unwrap(), &want);
            let odd = shape(rows + 1);
            assert!(gpu.attention_full_d(&q, &k, &v, &spans, odd, &out).is_err());
        }
    }
    assert!(gpu.text_spans(&[]).is_err());
    assert!(gpu.text_spans(&[3, 0]).is_err());
}

/// New rows against a cache: the last rows of a whole pass, and nothing read
/// from the room left after them.
#[test]
#[ignore = "needs a GPU"]
fn attention_after_a_past_matches_the_cpu() {
    let (gpu, cpu) = (CubeClKernelBackend::new_gpu(0), CpuKernelBackend::scalar());
    let (q_heads, kv_heads, spare) = (8, 2, 30);
    for (past, rows, head_dim) in [
        (0, 1, 256),
        (1, 1, 256),
        (63, 1, 256),
        (64, 1, 256),
        (200, 1, 256),
        (700, 1, 256),
        (300, 3, 256),
        (511, 4, 256),
        (5, 70, 256),
        (64, 64, 256),
        (100, 131, 256),
        (127, 1, 512),
        (300, 2, 512),
        (130, 1, 40),
    ] {
        let (qd, kd) = (q_heads * head_dim, kv_heads * head_dim);
        let total = past + rows;
        let (q, k, v) = (
            data(rows * qd, 9),
            data(total * kd, 10),
            data(total * kd, 11),
        );
        for window in [None, Some(1), Some(7), Some(65), Some(500)] {
            let shape = FullAttentionShape {
                rows,
                past,
                q_heads,
                kv_heads,
                head_dim,
                causal: true,
                window,
                scale: 1.0 / (head_dim as f32).sqrt(),
            };
            let mut want = vec![0.0; q.len()];
            cpu.attention_full(&q, &k, &v, shape, &mut want).unwrap();
            soil(&gpu, (total + spare) * qd);
            let out = gpu.alloc(q.len()).unwrap();
            let cache = |x: &[f32]| {
                let room = vec![f32::NAN; spare * kd];
                gpu.upload(&[x, &room].concat()).unwrap()
            };
            let spans = gpu.text_spans_after(rows, past).unwrap();
            let (q, k, v) = (gpu.upload(&q).unwrap(), cache(&k), cache(&v));
            gpu.attention_full_d(&q, &k, &v, &spans, shape, &out)
                .unwrap();
            let what = format!("past {past} rows {rows} heads of {head_dim} window {window:?}");
            assert_close(&what, &out.to_host_owned().unwrap(), &want);
            let other = gpu.text_spans_after(rows, past + 1).unwrap();
            assert!(
                gpu.attention_full_d(&q, &k, &v, &other, shape, &out)
                    .is_err(),
                "{what}: spans of another past"
            );
            let short = gpu.alloc((total - 1) * kd).unwrap();
            assert!(
                gpu.attention_full_d(&q, &short, &v, &spans, shape, &out)
                    .is_err()
            );
        }
    }
}

/// Queued microseconds per call at Harrier 270m's shapes.
#[test]
#[ignore = "needs a GPU; timing"]
fn encoder_op_timing() {
    const N: usize = 200;
    let gpu = CubeClKernelBackend::new_gpu(0);
    let time = |what: &str, out: &ocelotl_kernels::DeviceTensor, op: &dyn Fn()| {
        op();
        out.to_host_owned().unwrap();
        let start = Instant::now();
        (0..N).for_each(|_| op());
        out.to_host_owned().unwrap();
        let us = start.elapsed().as_secs_f64() * 1e6 / N as f64;
        println!("{what:32} {us:7.1} us");
    };
    for rows in [16, 128, 1024] {
        for (inp, out) in [(640, 2048), (2048, 640), (640, 1024), (640, 256)] {
            let x = gpu.upload(&data(rows * inp, 5)).unwrap();
            let weight = data(out * inp, 6);
            let w = gpu.upload(&weight).unwrap();
            let o = gpu.alloc(rows * out).unwrap();
            let shape = format!("{rows}x{inp}->{out}");
            time(&format!("linear_d {shape}"), &o, &|| {
                gpu.linear_d(&x, rows, inp, &w, out, None, &o).unwrap()
            });
            for precision in [Precision::F32, Precision::F16] {
                let w = gpu.place_rows_weight(&weight, inp, out, precision).unwrap();
                time(&format!("{precision:?} {shape}"), &o, &|| {
                    gpu.linear_rows_d(&x, &w, &o).unwrap()
                });
            }
        }
        let x = gpu.upload(&data(rows * 640, 7)).unwrap();
        let w = gpu.upload(&data(640, 8)).unwrap();
        let o = gpu.alloc(rows * 640).unwrap();
        time(&format!("rmsnorm_d {rows}x640"), &o, &|| {
            gpu.rmsnorm_d(&x, rows, 640, &w, 1e-6, &o).unwrap()
        });
        time(&format!("rmsnorm_rows_d {rows}x640"), &o, &|| {
            gpu.rmsnorm_rows_d(&x, 640, &w, 1e-6, &o).unwrap()
        });
    }
}
