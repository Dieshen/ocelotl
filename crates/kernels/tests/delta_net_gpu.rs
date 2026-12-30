//! The device kernels of a gated DeltaNet layer against the CPU ones, and their timing.
//!
//! Needs a GPU, so ignored by default:
//! `cargo test --release -p ocelotl-kernels --features cubecl-vulkan
//! --test delta_net_gpu -- --ignored --nocapture --test-threads 1`

#![cfg(feature = "_gpu")]

use std::time::Instant;

use ocelotl_kernels::cubecl_backend::DeltaNetTensors;
use ocelotl_kernels::delta_net::{
    DeltaNetRows, DeltaNetShape, causal_depthwise, gated_delta_net, l2_normalize_rows,
};
use ocelotl_kernels::mlp::silu_inplace;
use ocelotl_kernels::{CubeClKernelBackend, DeviceTensor, KernelBackend};

/// llama.cpp's own limit for a backend against its CPU, on everything but a matrix
/// product (`tests/test-backend-ops.cpp`, b11606). Chosen before the first run.
const LIMIT: f64 = 1e-7;

fn data(len: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as f32 / u32::MAX as f32 * 2.0 - 1.0
        })
        .collect()
}

fn assert_close(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}");
    let square = |x: f64| x * x;
    let pairs = got.iter().zip(want);
    let error: f64 = pairs.map(|(g, w)| square(f64::from(g - w))).sum();
    let nmse = error / want.iter().map(|w| square(f64::from(*w))).sum::<f64>();
    println!("{what}: NMSE {nmse:.2e}");
    assert!(nmse <= LIMIT, "{what}: NMSE {nmse:e}");
}

/// Leave NaN in the memory the next buffers will come from. Fresh device memory is
/// zero, which hides a kernel that does not write all of its output.
fn soil(gpu: &CubeClKernelBackend, len: usize) {
    let nan = vec![f32::NAN; len];
    let held: Vec<_> = (0..6).map(|_| gpu.upload(&nan).unwrap()).collect();
    held.last().unwrap().to_host_owned().unwrap();
}

/// Rows of every head: what a layer hands to the DeltaNet.
struct Tokens {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    log_decay: Vec<f32>,
    rate: Vec<f32>,
}

impl Tokens {
    fn new(rows: usize, shape: DeltaNetShape) -> Self {
        let keys = rows * shape.key_heads * shape.width;
        let cells = rows * shape.value_heads;
        let (mut q, mut k) = (data(keys, 1), data(keys, 2));
        l2_normalize_rows(&mut q, shape.width, 1e-6);
        l2_normalize_rows(&mut k, shape.width, 1e-6);
        // From tokens that keep nearly all of the matrix to some that drop most of it.
        let log_decay = data(cells, 4).iter().map(|x| -4.0 * x.powi(8)).collect();
        Self {
            q,
            k,
            v: data(cells * shape.width, 3),
            log_decay,
            rate: data(cells, 5).iter().map(|x| x.abs()).collect(),
        }
    }

    fn on_the_cpu(&self, rows: usize, shape: DeltaNetShape, state: &mut [f32]) -> Vec<f32> {
        let mut out = vec![0.0; self.v.len()];
        let tokens = DeltaNetRows {
            q: &self.q,
            k: &self.k,
            v: &self.v,
            log_decay: &self.log_decay,
            rate: &self.rate,
        };
        gated_delta_net(rows, shape, tokens, state, &mut out).unwrap();
        out
    }

    /// Rows `from..to` as the device wants them.
    fn upload(
        &self,
        gpu: &CubeClKernelBackend,
        shape: DeltaNetShape,
        (from, to): (usize, usize),
    ) -> [DeviceTensor; 3] {
        let width = shape.key_heads * shape.width;
        let keys: Vec<f32> = (from..to)
            .flat_map(|row| {
                let here = row * width..(row + 1) * width;
                [&self.q[here.clone()], &self.k[here]].concat()
            })
            .collect();
        let heads = shape.value_heads;
        let rates: Vec<f32> = (from * heads..to * heads)
            .flat_map(|at| [self.log_decay[at].exp(), self.rate[at]])
            .collect();
        let line = heads * shape.width;
        [&keys, &self.v[from * line..to * line], &rates].map(|x| gpu.upload(x).unwrap())
    }
}

/// `rows` tokens on from `state`, in pieces of these sizes.
fn on_the_gpu(
    gpu: &CubeClKernelBackend,
    tokens: &Tokens,
    rows: usize,
    shape: DeltaNetShape,
    state: &DeviceTensor,
    sizes: &[usize],
) -> Vec<f32> {
    let (mut got, mut from) = (Vec::new(), 0);
    for size in sizes.iter().cycle() {
        let to = (from + size).min(rows);
        let [queries_and_keys, values, rates] = &tokens.upload(gpu, shape, (from, to));
        let out = gpu.alloc(values.len()).unwrap();
        let tokens = DeltaNetTensors {
            queries_and_keys,
            values,
            rates,
        };
        gpu.gated_delta_net_d(to - from, shape, tokens, state, &out)
            .unwrap();
        got.extend(out.to_host_owned().unwrap());
        from = to;
        if from == rows {
            break;
        }
    }
    got
}

const QWEN: DeltaNetShape = DeltaNetShape {
    key_heads: 16,
    value_heads: 16,
    width: 128,
};

#[test]
#[ignore = "needs a GPU"]
fn gated_delta_net_matches_the_cpu() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let shape = |key_heads, value_heads, width| DeltaNetShape {
        key_heads,
        value_heads,
        width,
    };
    // A head narrower than a workgroup, one that ends inside its second, key heads
    // that serve several value heads, and the real one over a long text.
    for (rows, shape) in [
        (1, shape(1, 1, 4)),
        (9, shape(2, 6, 4)),
        (33, shape(3, 6, 40)),
        (1, QWEN),
        (1024, QWEN),
    ] {
        let what = format!("{rows} rows of {shape:?}");
        let tokens = Tokens::new(rows, shape);
        let start = data(shape.state_len(), 6);
        let mut state = start.clone();
        let want = tokens.on_the_cpu(rows, shape, &mut state);
        for sizes in [&[rows][..], &[1, 2, 7, 40]] {
            soil(&gpu, want.len());
            let kept = gpu.upload(&start).unwrap();
            let got = on_the_gpu(&gpu, &tokens, rows, shape, &kept, sizes);
            assert_close(&format!("{what}, out"), &got, &want);
            let kept = kept.to_host_owned().unwrap();
            assert_close(&format!("{what}, state"), &kept, &state);
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_delta_net_that_does_not_fit_is_refused() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let shape = DeltaNetShape {
        key_heads: 2,
        value_heads: 4,
        width: 8,
    };
    let tokens = Tokens::new(3, shape);
    let [keys, values, rates] = tokens.upload(&gpu, shape, (0, 3));
    let state = gpu.upload(&vec![0.0; shape.state_len()]).unwrap();
    let out = gpu.alloc(values.len()).unwrap();
    let run = |rows, shape, values: &DeviceTensor, state: &DeviceTensor| {
        let tokens = DeltaNetTensors {
            queries_and_keys: &keys,
            values,
            rates: &rates,
        };
        gpu.gated_delta_net_d(rows, shape, tokens, state, &out)
    };
    run(3, shape, &values, &state).unwrap();
    assert!(run(2, shape, &values, &state).is_err());
    assert!(run(0, shape, &values, &state).is_err());
    assert!(run(3, shape, &rates, &state).is_err());
    assert!(run(3, shape, &values, &values).is_err());
    let three = DeltaNetShape {
        key_heads: 3,
        ..shape
    };
    assert!(run(3, three, &values, &state).is_err());
    let odd = DeltaNetShape { width: 6, ..shape };
    assert!(run(3, odd, &values, &state).is_err());
}

#[test]
#[ignore = "needs a GPU"]
fn the_convolution_goes_on_where_it_stopped() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    // Pieces shorter than what it looks back, as long, and longer.
    for (rows, channels, kernel, sizes) in [
        (20, 40, 4, &[20][..]),
        (20, 40, 4, &[1]),
        (20, 40, 4, &[2, 1, 3, 7]),
        (11, 300, 2, &[1, 4]),
        (130, 6144, 4, &[129, 1]),
    ] {
        let what = format!("{rows} rows of {channels}, {kernel} deep, by {sizes:?}");
        let history = kernel - 1;
        let all = data((history + rows) * channels, 7);
        let weight = data(channels * kernel, 8);
        let mut want = vec![0.0; rows * channels];
        causal_depthwise(&all, &weight, channels, kernel, &mut want).unwrap();
        silu_inplace(&mut want);

        soil(&gpu, want.len());
        let (before, x) = all.split_at(history * channels);
        let recent = gpu.upload(before).unwrap();
        let weight = gpu.upload(&weight).unwrap();
        let (mut got, mut rest) = (Vec::new(), x);
        for size in sizes.iter().cycle() {
            let (piece, later) = rest.split_at((size * channels).min(rest.len()));
            let x = gpu.upload(piece).unwrap();
            let out = gpu.alloc(piece.len()).unwrap();
            gpu.causal_depthwise_silu_d(&recent, &x, &weight, channels, &out)
                .unwrap();
            gpu.keep_recent_rows_d(&recent, &x, channels).unwrap();
            got.extend(out.to_host_owned().unwrap());
            rest = later;
            if rest.is_empty() {
                break;
            }
        }
        assert_close(&what, &got, &want);
        let left = recent.to_host_owned().unwrap();
        assert!(left == all[rows * channels..], "{what}: what is left");
        assert!(
            gpu.causal_depthwise_silu_d(&recent, &recent, &recent, channels, &recent)
                .is_err(),
            "{what}: a kernel no deeper than its history"
        );
        assert!(
            gpu.keep_recent_rows_d(&recent, &weight, channels + 1)
                .is_err()
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn rates_match_the_cpu() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let (rows, heads) = (103, 6);
    let mut alpha: Vec<f32> = data(rows * heads, 1).iter().map(|x| x * 25.0).collect();
    let mut beta: Vec<f32> = data(rows * heads, 2).iter().map(|x| x * 12.0).collect();
    alpha[..3].copy_from_slice(&[-200.0, 200.0, 19.0]);
    beta[..3].copy_from_slice(&[-200.0, 200.0, 0.0]);
    let bias = data(heads, 3);
    let decay: Vec<f32> = data(heads, 4).iter().map(|x| -0.1 - x.abs()).collect();
    let want: Vec<f32> = (alpha.iter().zip(&beta).enumerate())
        .flat_map(|(i, (alpha, beta))| {
            let x = alpha + bias[i % heads];
            let soft = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
            [(soft * decay[i % heads]).exp(), 1.0 / (1.0 + (-beta).exp())]
        })
        .collect();
    soil(&gpu, want.len());
    let [a, b, bias, decay] = [&alpha, &beta, &bias, &decay].map(|x| gpu.upload(x).unwrap());
    let out = gpu.alloc(want.len()).unwrap();
    gpu.delta_net_rates_d(&a, &b, &bias, &decay, &out).unwrap();
    let got = out.to_host_owned().unwrap();
    // Apart: one is near 1 where the other may be small.
    let every_other =
        |x: &[f32], from| -> Vec<f32> { x.iter().skip(from).step_by(2).copied().collect() };
    for (from, what) in [(0, "what is kept"), (1, "the rate")] {
        assert_close(what, &every_other(&got, from), &every_other(&want, from));
    }
    assert!(gpu.delta_net_rates_d(&a, &b, &a, &decay, &out).is_err());
    assert!(
        gpu.delta_net_rates_d(&a, &bias, &bias, &decay, &out)
            .is_err()
    );
}

/// Rows from long to so short that epsilon is most of what they are divided by.
#[test]
#[ignore = "needs a GPU"]
fn l2_norms_match_the_cpu() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    for width in [4, 40, 128] {
        for size in [1.0, 1e-3, 1e-5] {
            let x: Vec<f32> = data(33 * width, 1).iter().map(|x| x * size).collect();
            let mut want = x.clone();
            l2_normalize_rows(&mut want, width, 1e-6);
            soil(&gpu, x.len());
            let (norm, out) = (
                gpu.place_l2_norm(width).unwrap(),
                gpu.alloc(x.len()).unwrap(),
            );
            gpu.l2_normalize_rows_d(&gpu.upload(&x).unwrap(), &norm, 1e-6, &out)
                .unwrap();
            let what = format!("rows of {width}, up to {size}");
            assert_close(&what, &out.to_host_owned().unwrap(), &want);
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn columns_go_where_they_are_sent() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let (rows, stride) = (37, 24);
    let x = data(rows * stride, 1);
    let on_device = gpu.upload(&x).unwrap();
    for (first, width) in [(0, 24), (0, 12), (12, 12), (5, 1), (23, 1)] {
        let want: Vec<f32> = x
            .chunks_exact(stride)
            .flat_map(|row| row[first..first + width].to_vec())
            .collect();
        soil(&gpu, want.len());
        let out = gpu.alloc(want.len()).unwrap();
        gpu.columns_d(&on_device, stride, first, width, &out, None)
            .unwrap();
        assert!(out.to_host_owned().unwrap() == want, "{width} from {first}");

        // Into a cache behind three positions, with room for two more.
        let around = data((3 + rows + 2) * width, 9);
        let cache = gpu.upload(&around).unwrap();
        let after = gpu.text_spans_after(rows, 3).unwrap();
        gpu.columns_d(&on_device, stride, first, width, &cache, Some(&after))
            .unwrap();
        let got = cache.to_host_owned().unwrap();
        let here = 3 * width..(3 + rows) * width;
        assert!(got[here.clone()] == want, "{width} from {first}, cached");
        assert!(got[..here.start] == around[..here.start]);
        assert!(got[here.end..] == around[here.end..]);
        let after = gpu.text_spans_after(rows, 6).unwrap();
        assert!(
            gpu.columns_d(&on_device, stride, first, width, &cache, Some(&after))
                .is_err(),
            "past the end of the cache"
        );
    }
    let out = gpu.alloc(rows * 12).unwrap();
    for (stride, first, width) in [(24, 13, 12), (24, 0, 0), (25, 0, 12), (24, 0, 11)] {
        let result = gpu.columns_d(&on_device, stride, first, width, &out, None);
        assert!(result.is_err(), "{width} from {first} of {stride}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn zeros_are_all_written() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    // On and off a whole workgroup, and more of them than one dispatch axis holds.
    for len in [1, 256, 1000, 65_536 * 256 + 7] {
        soil(&gpu, len);
        let zeros = gpu.zeros_d(len).unwrap().to_host_owned().unwrap();
        assert!(
            zeros.len() == len && zeros.iter().all(|x| *x == 0.0),
            "{len}"
        );
    }
}

/// Milliseconds a call: the slope between a short and a long queue, so that the wait at
/// the end cancels. Median of five, and the range.
fn time(gpu: &CubeClKernelBackend, what: &str, (few, many): (usize, usize), call: impl Fn()) {
    let fence = gpu.upload(&[1.0; 16]).unwrap();
    let queue = |calls: usize| {
        let started = Instant::now();
        (0..calls).for_each(|_| call());
        gpu.scale_inplace_d(&fence, 1.0).unwrap();
        fence.to_host_owned().unwrap();
        started.elapsed().as_secs_f64() * 1e3
    };
    queue(few);
    let mut slopes: Vec<f64> = (0..5)
        .map(|_| (queue(many) - queue(few)) / (many - few) as f64)
        .collect();
    slopes.sort_by(f64::total_cmp);
    println!(
        "{what:44} {:8.4} ms  ({:.4} to {:.4})",
        slopes[2], slopes[0], slopes[4]
    );
}

/// A report and not a gate: each step of Qwen3.5-2B's DeltaNet layer that is not a
/// matrix product, for a written token and for a prompt. The model has 18 such layers.
#[test]
#[ignore = "needs an idle GPU"]
fn delta_net_timing() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let up = |len: usize| gpu.upload(&data(len, 1)).unwrap();
    let shape = QWEN;
    let half = shape.key_heads * shape.width;
    let channels = 3 * half;
    let weight = up(channels * 4);
    let recent = up(channels * 3);
    let (bias, decay) = (up(16), up(16));
    let norm = gpu.upload(&vec![1.0; shape.width]).unwrap();
    let state = gpu.upload(&vec![0.0; shape.state_len()]).unwrap();
    for rows in [1, 8, 128, 1024] {
        let queued = if rows < 128 { (100, 600) } else { (10, 40) };
        let tokens = Tokens::new(rows, shape);
        let [keys, values, rates] = &tokens.upload(&gpu, shape, (0, rows));
        let (mixed, alpha) = (up(rows * channels), up(rows * 16));
        let alloc = |len: usize| gpu.alloc(rows * len).unwrap();
        let (conv, pairs) = (alloc(channels), alloc(2 * half));
        let (out, fresh) = (alloc(half), alloc(32));
        let normed = alloc(2 * half);
        let name = |step: &str| format!("{rows:4} rows, {step}");
        time(&gpu, &name("gated_delta_net_d"), queued, || {
            let tokens = DeltaNetTensors {
                queries_and_keys: keys,
                values,
                rates,
            };
            gpu.gated_delta_net_d(rows, shape, tokens, &state, &out)
                .unwrap();
        });
        time(&gpu, &name("causal_depthwise_silu_d"), queued, || {
            gpu.causal_depthwise_silu_d(&recent, &mixed, &weight, channels, &conv)
                .unwrap();
        });
        time(&gpu, &name("keep_recent_rows_d"), queued, || {
            gpu.keep_recent_rows_d(&recent, &mixed, channels).unwrap();
        });
        time(&gpu, &name("delta_net_rates_d"), queued, || {
            gpu.delta_net_rates_d(&alpha, &alpha, &bias, &decay, &fresh)
                .unwrap();
        });
        time(&gpu, &name("columns_d, queries and keys"), queued, || {
            gpu.columns_d(&conv, channels, 0, 2 * half, &pairs, None)
                .unwrap();
        });
        time(
            &gpu,
            &name("rmsnorm_rows_d, queries and keys"),
            queued,
            || {
                gpu.rmsnorm_rows_d(keys, shape.width, &norm, 1e-6, &normed)
                    .unwrap();
            },
        );
        assert!(state.to_host_owned().unwrap().iter().all(|x| x.is_finite()));
    }
}
