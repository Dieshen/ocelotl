//! The device kernels of a feed-forward with experts against the same on the host. The
//! products with packed weights are in `ocelotl-models`' `packed_linear_gpu`.
//!
//! Needs a GPU, so ignored by default:
//! `cargo test --release -p ocelotl-kernels --features cubecl-vulkan
//! --test experts_gpu -- --ignored --nocapture --test-threads 1`

#![cfg(feature = "_gpu")]

use ocelotl_kernels::cubecl_backend::{ExpertsWeight, Precision};
use ocelotl_kernels::{CubeClKernelBackend, KernelBackend};

/// llama.cpp's own limit for a backend against its CPU, on everything but a matrix
/// product. Chosen before the first run.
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

fn assert_close(what: &str, got: &[f32], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}");
    let pairs = got.iter().zip(want);
    let error: f64 = pairs.map(|(g, w)| (f64::from(*g) - w).powi(2)).sum();
    let nmse = error / want.iter().map(|w| w * w).sum::<f64>();
    println!("{what}: NMSE {nmse:.2e}");
    assert!(nmse <= LIMIT, "{what}: NMSE {nmse:e}");
}

/// Leave NaN in the memory the next buffers will come from.
fn soil(gpu: &CubeClKernelBackend, len: usize) {
    let nan = vec![f32::NAN; len];
    let held: Vec<_> = (0..6).map(|_| gpu.upload(&nan).unwrap()).collect();
    held.last().unwrap().to_host_owned().unwrap();
}

/// The experts of each row, the largest first and of equals the first, and their shares.
fn choose(logits: &[f32], count: usize, used: usize) -> (Vec<usize>, Vec<f64>) {
    let (mut ids, mut shares) = (Vec::new(), Vec::new());
    for row in logits.chunks_exact(count) {
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        let part = |e: &usize| f64::from(row[*e] - row[order[0]]).exp();
        let sum: f64 = order[..used].iter().map(part).sum();
        shares.extend(order[..used].iter().map(|e| part(e) / sum));
        ids.extend_from_slice(&order[..used]);
    }
    (ids, shares)
}

#[test]
#[ignore = "needs a GPU"]
fn experts_are_chosen_as_on_the_host() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    // Qwen3.6-35B-A3B's own, fewer experts than a workgroup has threads, and all of them.
    for (rows, count, used) in [
        (1, 256, 8),
        (300, 256, 8),
        (40, 6, 2),
        (7, 5, 5),
        (9, 70, 1),
    ] {
        let mut logits: Vec<f32> = data(rows * count, 3).iter().map(|x| x * 20.0).collect();
        // In every row the last one taken and the first one not taken are equal, so that
        // only their places decide which of them is in.
        if used < count {
            for row in logits.chunks_exact_mut(count) {
                let (order, _) = choose(row, count, count);
                row[order[used]] = row[order[used - 1]];
            }
        } else {
            logits[1] = logits[count - 1];
        }
        // And one row far below zero: what counts is the distance.
        logits[(rows - 1) * count..]
            .iter_mut()
            .for_each(|x| *x -= 500.0);
        let (ids, shares) = choose(&logits, count, used);
        soil(&gpu, rows * used);
        let logits = gpu.upload(&logits).unwrap();
        let chosen = gpu.choose_experts_d(&logits, count, used).unwrap();
        let got = chosen.ids().to_host_owned().unwrap();
        let got: Vec<usize> = got.iter().map(|id| *id as usize).collect();
        assert_eq!(got, ids, "{used} of {count}");
        let got = chosen.shares().to_host_owned().unwrap();
        assert_close(&format!("{rows} rows, {used} of {count}"), &got, &shares);
    }
    let logits = gpu.upload(&data(24, 1)).unwrap();
    for (count, used) in [(6, 0), (6, 7), (5, 2), (0, 0)] {
        assert!(gpu.choose_experts_d(&logits, count, used).is_err());
    }
}

/// From a token's row through its experts and back: up, down, and added up.
#[test]
#[ignore = "needs a GPU"]
fn dense_experts_are_those_of_the_host() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let (h, f, count, used) = (16, 20, 6, 2);
    for rows in [1, 40] {
        let logits = data(rows * count, 5);
        let (ids, shares) = choose(&logits, count, used);
        let (x, up) = (data(rows * h, 6), data(count * f * h, 7));
        let (down, shared) = (data(count * h * f, 8), data(rows * h, 9));
        let gate: Vec<f32> = data(rows, 10).iter().map(|x| x * 3.0).collect();
        // `matrix` is `[count][outputs][inputs]`.
        let through = |x: &[f64], matrix: &[f32], inputs: usize, expert: usize| -> Vec<f64> {
            let outputs = matrix.len() / count / inputs;
            let own = &matrix[expert * outputs * inputs..][..outputs * inputs];
            let dot = |w: &[f32]| w.iter().zip(x).map(|(w, x)| f64::from(*w) * x).sum();
            own.chunks_exact(inputs).map(dot).collect()
        };
        let (mut wide, mut made, mut sum) = (Vec::new(), Vec::new(), Vec::new());
        for (row, x) in x.chunks_exact(h).enumerate() {
            let x: Vec<f64> = x.iter().map(|x| f64::from(*x)).collect();
            let sigmoid = 1.0 / (1.0 + (-f64::from(gate[row])).exp());
            let mut out: Vec<f64> = shared[row * h..][..h]
                .iter()
                .map(|x| f64::from(*x) * sigmoid)
                .collect();
            for place in row * used..(row + 1) * used {
                let own = through(&x, &up, h, ids[place]);
                let back = through(&own, &down, f, ids[place]);
                for (out, back) in out.iter_mut().zip(&back) {
                    *out += back * shares[place];
                }
                wide.extend(own);
                made.extend(back);
            }
            sum.extend(out);
        }

        soil(&gpu, made.len());
        let place = |w: &[f32], inputs| {
            gpu.place_rows_weight(w, inputs, w.len() / inputs, Precision::F32)
                .unwrap()
        };
        let (up, down) = (place(&up, h), place(&down, f));
        let [logits, x, shared, gate] =
            [&logits, &x, &shared, &gate].map(|x| gpu.upload(x).unwrap());
        let chosen = gpu.choose_experts_d(&logits, count, used).unwrap();
        let got_wide = gpu
            .experts_product_d(&x, &chosen, false, ExpertsWeight::Dense(&up))
            .unwrap();
        let what = format!("{rows} rows");
        assert_close(&what, &got_wide.to_host_owned().unwrap(), &wide);
        let got_made = gpu
            .experts_product_d(&got_wide, &chosen, true, ExpertsWeight::Dense(&down))
            .unwrap();
        assert_close(&what, &got_made.to_host_owned().unwrap(), &made);
        let got = gpu
            .add_experts_d(&got_made, &chosen, &shared, &gate)
            .unwrap();
        assert_close(&what, &got.to_host_owned().unwrap(), &sum);

        // A row for each token where one for each of its experts is due, and the like.
        let wrong = gpu.experts_product_d(&x, &chosen, true, ExpertsWeight::Dense(&up));
        assert!(wrong.is_err());
        let wrong = gpu.experts_product_d(&got_wide, &chosen, false, ExpertsWeight::Dense(&down));
        assert!(wrong.is_err());
        assert!(gpu.add_experts_d(&x, &chosen, &shared, &gate).is_err());
        assert!(gpu.add_experts_d(&got_made, &chosen, &shared, &x).is_err());
    }
}

/// Logits that are not numbers must not make a product read past the weights.
#[test]
#[ignore = "needs a GPU"]
fn broken_logits_stay_inside_the_weights() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    soil(&gpu, 4);
    let logits = gpu.upload(&[f32::NAN; 12]).unwrap();
    let chosen = gpu.choose_experts_d(&logits, 6, 2).unwrap();
    let weight = gpu
        .place_rows_weight(&data(6 * 8 * 4, 1), 4, 48, Precision::F32)
        .unwrap();
    let x = gpu.upload(&data(8, 2)).unwrap();
    let out = gpu
        .experts_product_d(&x, &chosen, false, ExpertsWeight::Dense(&weight))
        .unwrap();
    assert_eq!(out.to_host_owned().unwrap().len(), 4 * 8);
}
