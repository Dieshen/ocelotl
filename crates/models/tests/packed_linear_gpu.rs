//! GPU-packed GGUF linears against the loader's dequantizer.
//!
//! Needs a GPU, so ignored by default:
//! `cargo test --release -p ocelotl-models --features cubecl-vulkan
//! --test packed_linear_gpu -- --ignored --nocapture`

#![cfg(feature = "_gpu")]

use ocelotl_kernels::cubecl_backend::{ExpertsWeight, GPU_F32_KIND, PackedFormat};
use ocelotl_kernels::{CubeClKernelBackend, DeviceLinear, KernelBackend, LinearWeight};
use ocelotl_loader::{GgmlTensorType, GgufQuantizedRows, LoadedGgufKQuantTensorBytes};

fn xorshift(seed: u32) -> impl FnMut() -> u32 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    }
}

/// Blocks of random bytes, so every bit field takes every value, with the f16
/// scales at `halves` replaced: finite, both signs, and one in eight subnormal.
fn blocks(count: usize, block_bytes: usize, halves: &[usize], seed: u32) -> Vec<u8> {
    let mut next = xorshift(seed);
    let mut data: Vec<u8> = (0..count * block_bytes)
        .map(|_| (next() >> 11) as u8)
        .collect();
    for (b, block) in data.chunks_exact_mut(block_bytes).enumerate() {
        for (h, &at) in halves.iter().enumerate() {
            let sign = ((next() >> 9) as u16 & 1) << 15;
            let fraction = (next() >> 7) as u16 & 0x3ff;
            let exponent = if (b + h) % 8 == 0 { 0 } else { 8 << 10 };
            block[at..at + 2].copy_from_slice(&(sign | exponent | fraction).to_le_bytes());
        }
    }
    data
}

/// An identity input makes the linear return the unpacked weights themselves.
fn check(format: PackedFormat, tensor_type: GgmlTensorType, data: Vec<u8>, n: usize, k: usize) {
    let f16 = CubeClKernelBackend::new_gpu(0);
    // Exact in f32: two or three roundings, or one fewer where the driver fuses
    // them. In f16, one more rounding of the weight to 11 bits.
    let limit = 4.0 * f32::EPSILON;
    run(
        &f16.clone().without_cmma(),
        format,
        tensor_type,
        &data,
        n,
        k,
        limit,
    );
    run(&f16, format, tensor_type, &data, n, k, 2.0_f32.powi(-11));
}

fn run(
    gpu: &CubeClKernelBackend,
    format: PackedFormat,
    tensor_type: GgmlTensorType,
    data: &[u8],
    n: usize,
    k: usize,
    limit: f32,
) {
    let placed = gpu.place_packed_linear(format, data, n, k).expect("place");
    assert_eq!(placed.kind(), format.kind());
    let rows = GgufQuantizedRows::new(LoadedGgufKQuantTensorBytes {
        name: "w".into(),
        shape: vec![k, n],
        tensor_type,
        data: data.to_vec(),
    })
    .expect("reference rows");
    let mut want = Vec::new();
    for row in 0..n {
        rows.dequantize_row_into(row, &mut want).unwrap();
    }

    let mut identity = vec![0.0_f32; k * k];
    for i in 0..k {
        identity[i * k + i] = 1.0;
    }
    let x = gpu.upload(&identity).unwrap();
    let out = gpu.alloc(k * n).unwrap();
    gpu.linear_placed_d(&x, k, &placed, None, &out).unwrap();
    let got = out.to_host_owned().unwrap();

    let peak = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let mut worst = 0.0_f32;
    for row in 0..n {
        for col in 0..k {
            worst = worst.max((got[col * n + row] - want[row * k + col]).abs());
        }
    }
    let few = in_pieces(gpu, &placed, &identity, k, n);
    for (col, few) in few.chunks_exact(n).enumerate() {
        for (row, few) in few.iter().enumerate() {
            let error = (few - want[row * k + col]).abs();
            assert!(
                error <= limit * peak,
                "{format:?} few rows: {error} of {peak}"
            );
        }
    }
    // Rows of the table itself, picked out of order.
    let picked = [n - 1, 0, 3, 3];
    let packed: Vec<u8> = picked
        .iter()
        .flat_map(|row| rows.row_bytes(*row).unwrap().to_vec())
        .collect();
    let scale = 1.5;
    let got = gpu
        .upload_packed(format, packed, picked.len() * k, scale)
        .unwrap();
    let got = got.to_host_owned().unwrap();
    assert_eq!(got.len(), picked.len() * k);
    for (got, row) in got.chunks_exact(k).zip(picked) {
        for (got, want) in got.iter().zip(&want[row * k..]) {
            let error = (got - want * scale).abs();
            // These are never f16.
            let limit = 4.0 * f32::EPSILON * peak * scale;
            assert!(error <= limit, "{format:?} rows: {error} of {peak}");
        }
    }
    println!("{format:?} {n}x{k}: worst error {worst:e}, largest weight {peak:e}");
    assert!(worst <= limit * peak, "{format:?}: {worst} of {peak}");
}

/// The same product, 1 to 8 rows at a time: as many as read the blocks directly.
fn in_pieces(
    gpu: &CubeClKernelBackend,
    placed: &DeviceLinear,
    x: &[f32],
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut got = Vec::new();
    let mut left = x;
    for rows in (1..=8).cycle() {
        let rows = rows.min(left.len() / k);
        if rows == 0 {
            break;
        }
        let (part, rest) = left.split_at(rows * k);
        left = rest;
        let out = gpu.alloc(rows * n).unwrap();
        gpu.linear_placed_d(&gpu.upload(part).unwrap(), rows, placed, None, &out)
            .unwrap();
        got.extend(out.to_host_owned().unwrap());
    }
    got
}

#[test]
#[ignore = "needs a GPU"]
fn packed_weights_unpack_as_the_loader_dequantizes_them() {
    // A cube computes four outputs of a few rows, or one where that leaves some over.
    for (n, k) in [(80, 1024), (82, 1024)] {
        let q4 = blocks(n * k / 256, 144, &[0, 2], 1);
        check(PackedFormat::Q4K, GgmlTensorType::Q4K, q4, n, k);
        let q5 = blocks(n * k / 256, 176, &[0, 2], 4);
        check(PackedFormat::Q5K, GgmlTensorType::Q5K, q5, n, k);
        let q6 = blocks(n * k / 256, 210, &[208], 2);
        check(PackedFormat::Q6K, GgmlTensorType::Q6K, q6, n, k);
        let q8 = blocks(n * k / 32, 34, &[0], 3);
        check(PackedFormat::Q8_0, GgmlTensorType::Q8_0, q8, n, k);
    }
}

/// One row, as a written token has: its threads take one, two or four outputs at a time,
/// by how long the row is. The limit is my own, set before the first run: a millionth of
/// the size of the products is ten f32 roundings or so.
#[test]
#[ignore = "needs a GPU"]
fn one_row_gives_the_products_of_the_weights() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    // Outputs that fill cubes, and some that do not.
    for (n, k) in [
        (80, 512),
        (80, 1024),
        (80, 2048),
        (24, 6144),
        (82, 2048),
        (40, 2560),
    ] {
        for (format, tensor_type, block, halves) in [
            (PackedFormat::Q4K, GgmlTensorType::Q4K, 144, &[0, 2][..]),
            (PackedFormat::Q5K, GgmlTensorType::Q5K, 176, &[0, 2]),
            (PackedFormat::Q6K, GgmlTensorType::Q6K, 210, &[208]),
        ] {
            let data = blocks(n * k / 256, block, halves, 9);
            let placed = gpu.place_packed_linear(format, &data, n, k).unwrap();
            let w = dequantized(tensor_type, data, n, k);
            let x = uneven(1, k);
            let out = gpu.alloc(n).unwrap();
            gpu.linear_placed_d(&gpu.upload(&x).unwrap(), 1, &placed, None, &out)
                .unwrap();
            let got = out.to_host_owned().unwrap();
            let (mut error, mut size) = (0.0, 0.0);
            for (got, w) in got.iter().zip(w.chunks_exact(k)) {
                let products = w.iter().zip(&x).map(|(w, x)| f64::from(*w) * f64::from(*x));
                let want: f64 = products.clone().sum();
                error += (f64::from(*got) - want).powi(2);
                size += products.map(|p| p * p).sum::<f64>();
            }
            let share = (error / size).sqrt();
            println!("{format:?} {k} -> {n}: {share:.1e} of the size of the products");
            assert!(share <= 1e-6, "{format:?} {k} -> {n}: {share:e}");
        }
    }
}

/// Several matrices in one weight, as the experts of a layer are, and for each row the
/// product with the few it chose. Held to the same limit as one row alone.
#[test]
#[ignore = "needs a GPU"]
fn chosen_matrices_give_their_own_products() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let (count, used) = (7, 3);
    // The shapes of Qwen3.6-35B-A3B's experts, there and back, and one that shares no
    // inputs among the outputs of a thread.
    for (rows, n, k) in [
        (1, 512, 2048),
        (13, 512, 2048),
        (13, 2048, 512),
        (5, 40, 2560),
    ] {
        for (format, tensor_type, block, elements, halves) in [
            (
                PackedFormat::Q4K,
                GgmlTensorType::Q4K,
                144,
                256,
                &[0, 2][..],
            ),
            (PackedFormat::Q5K, GgmlTensorType::Q5K, 176, 256, &[0, 2]),
            (PackedFormat::Q6K, GgmlTensorType::Q6K, 210, 256, &[208]),
            (PackedFormat::Q8_0, GgmlTensorType::Q8_0, 34, 32, &[0]),
        ] {
            let all = n * count;
            let data = blocks(all * k / elements, block, halves, 11);
            let placed = gpu.place_packed_linear(format, &data, all, k).unwrap();
            let w = dequantized(tensor_type, data, all, k);
            // Row `r` takes matrices r, r + 2 and r + 5, in turns first.
            let takes = |r: usize| [r % count, (r + 2) % count, (r + 5) % count];
            let mut logits = vec![0.0_f32; rows * count];
            for r in 0..rows {
                for (place, matrix) in takes(r).into_iter().enumerate() {
                    logits[r * count + matrix] = 9.0 - place as f32;
                }
            }
            let logits = gpu.upload(&logits).unwrap();
            let chosen = gpu.choose_experts_d(&logits, count, used).unwrap();
            // One row for all products of a token, then one for each.
            for own_rows in [false, true] {
                let x = uneven(if own_rows { rows * used } else { rows }, k);
                let xd = gpu.upload(&x).unwrap();
                let weight = ExpertsWeight::Packed(&placed);
                let got = gpu.experts_product_d(&xd, &chosen, own_rows, weight);
                let got = got.unwrap().to_host_owned().unwrap();
                let (mut error, mut size) = (0.0, 0.0);
                for (place, got) in got.chunks_exact(n).enumerate() {
                    let matrix = takes(place / used)[place % used];
                    let row = if own_rows { place } else { place / used };
                    let x = &x[row * k..][..k];
                    let own = w[matrix * n * k..][..n * k].chunks_exact(k);
                    for (got, w) in got.iter().zip(own) {
                        let products = w.iter().zip(x);
                        let products = products.map(|(w, x)| f64::from(*w) * f64::from(*x));
                        let want: f64 = products.clone().sum();
                        error += (f64::from(*got) - want).powi(2);
                        size += products.map(|p| p * p).sum::<f64>();
                    }
                }
                let share = (error / size).sqrt();
                println!("{format:?} {rows} rows, {k} -> {n}, {own_rows}: {share:.1e}");
                assert!(
                    share <= 1e-6,
                    "{format:?} {rows} rows, {k} -> {n}: {share:e}"
                );
            }
        }
    }
}

/// Inputs that share a scale.
const INPUT_GROUP: usize = if cfg!(feature = "cubecl-cuda") {
    64
} else {
    32
};

/// The scale of a group rounded to signed bytes.
fn byte_scale(group: &[f32]) -> f64 {
    let peak = group.iter().fold(0.0_f64, |m, v| m.max(f64::from(v.abs())));
    if peak > 0.0 { peak / 127.0 } else { 1.0 }
}

/// `values` to 8 bits and back, each `group` of them with one scale.
fn rounded(values: &[f32], group: usize) -> Vec<f64> {
    values
        .chunks_exact(group)
        .flat_map(|group| {
            let scale = byte_scale(group);
            group
                .iter()
                .map(move |v| (f64::from(*v) / scale).round() * scale)
        })
        .collect()
}

/// How many of `values` lie halfway between two bytes, as near as f32 can tell.
fn halfway(values: &[f32], group: usize) -> usize {
    let in_group = |group: &[f32]| {
        let scale = byte_scale(group);
        let past_half = |v: &f32| ((f64::from(*v) / scale).abs().fract() - 0.5).abs();
        group.iter().filter(|v| past_half(v) < 1e-4).count()
    };
    values.chunks_exact(group).map(in_group).sum()
}

fn dequantized(tensor_type: GgmlTensorType, data: Vec<u8>, n: usize, k: usize) -> Vec<f32> {
    let table = GgufQuantizedRows::new(LoadedGgufKQuantTensorBytes {
        name: "w".into(),
        shape: vec![k, n],
        tensor_type,
        data,
    })
    .unwrap();
    let mut w = Vec::new();
    for row in 0..n {
        table.dequantize_row_into(row, &mut w).unwrap();
    }
    w
}

/// `rows * k` inputs whose size changes from one group of 32 to the next, so a
/// scale taken from the wrong group shows, with one group all zero.
fn uneven(rows: usize, k: usize) -> Vec<f32> {
    let mut next = xorshift(9);
    (0..rows * k)
        .map(|i| {
            let value = next() as f32 / 2.0_f32.powi(31) - 1.0;
            value * [1.0, 40.0, 0.1, 0.0, 7.0][i / 32 % 5]
        })
        .collect()
}

/// Whether prompts are rounded here: on CUDA, and on Vulkan and ROCm cards
/// without tensor cores.
fn should_round(gpu: &CubeClKernelBackend) -> bool {
    let small = LinearWeight::F32(vec![0.0; 256]);
    let kind = gpu.place_linear(&small, 16, 16).unwrap().kind();
    cfg!(feature = "cubecl-cuda")
        || cfg!(any(feature = "cubecl-vulkan", feature = "cubecl-hip")) && kind == GPU_F32_KIND
}

/// The weight as placed for rounding; `None` where this device does not round.
fn place_rounded(
    gpu: &CubeClKernelBackend,
    format: PackedFormat,
    data: &[u8],
    n: usize,
    k: usize,
) -> Option<DeviceLinear> {
    let placed = gpu.place_rounded_linear(format, data, n, k).unwrap();
    let rounds = gpu.rounds_inputs(&placed);
    // Q5_K fails the logit gate on CUDA.
    let refused = cfg!(feature = "cubecl-cuda") && format == PackedFormat::Q5K;
    assert_eq!(rounds, should_round(gpu) && !refused, "{format:?}");
    if !rounds {
        println!("{format:?}: this device does not round");
    }
    rounds.then_some(placed)
}

/// Each weight comes back as the nearest of its block's 255 bytes. A value
/// halfway between two may go either way: Q6_K has one in some 700.
#[test]
#[ignore = "needs a GPU"]
fn rounded_weights_are_within_half_a_step() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let (n, k) = (272, 512);
    let mut identity = vec![0.0_f32; k * k];
    for i in 0..k {
        identity[i * k + i] = 1.0;
    }
    let identity = gpu.upload(&identity).unwrap();
    let count = n * k / 256;
    for (format, tensor_type, data) in [
        (
            PackedFormat::Q4K,
            GgmlTensorType::Q4K,
            blocks(count, 144, &[0, 2], 5),
        ),
        (
            PackedFormat::Q5K,
            GgmlTensorType::Q5K,
            blocks(count, 176, &[0, 2], 7),
        ),
        (
            PackedFormat::Q6K,
            GgmlTensorType::Q6K,
            blocks(count, 210, &[208], 6),
        ),
    ] {
        let Some(placed) = place_rounded(&gpu, format, &data, n, k) else {
            continue;
        };
        let w = dequantized(tensor_type, data, n, k);
        let got = &gpu.linear_placed_each_d(&identity, k, &[&placed]).unwrap()[0];
        let got = got.to_host_owned().unwrap();
        let mut worst = 0.0_f64;
        for (b, block) in w.chunks_exact(256).enumerate() {
            let (row, first) = (b * 256 / k, b * 256 % k);
            let scale = byte_scale(block);
            for (i, exact) in block.iter().enumerate() {
                let got = f64::from(got[(first + i) * n + row]);
                worst = worst.max((got - f64::from(*exact)).abs() / scale);
            }
        }
        println!("{format:?}: at most {worst:.6} of a step");
        assert!((0.4..=0.5001).contains(&worst), "{format:?}: {worst}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn rounded_products_are_those_of_the_same_rounding_in_f64() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    for (rows, k, n) in [
        (70, 512, 272),
        (9, 256, 16),
        (24, 512, 40),
        (33, 1024, 144),
        (64, 2560, 512),
    ] {
        let data = blocks(n * k / 256, 144, &[0, 2], 5);
        let Some(placed) = place_rounded(&gpu, PackedFormat::Q4K, &data, n, k) else {
            return;
        };
        let w = dequantized(GgmlTensorType::Q4K, data, n, k);
        let x = uneven(rows, k);
        let xd = gpu.upload(&x).unwrap();
        // Two weights at once: the second must read the same rounded inputs.
        let got = gpu
            .linear_placed_each_d(&xd, rows, &[&placed, &placed])
            .unwrap();
        let single = gpu.alloc(rows * n).unwrap();
        gpu.linear_placed_d(&xd, rows, &placed, None, &single)
            .unwrap();
        let single = single.to_host_owned().unwrap();
        for got in got {
            assert_eq!(got.to_host_owned().unwrap(), single);
        }

        let exact = |v: &[f32]| v.iter().map(|v| f64::from(*v)).collect::<Vec<_>>();
        let (xr, wr) = (rounded(&x, INPUT_GROUP), rounded(&w, 256));
        let ties = halfway(&x, INPUT_GROUP) as f64 / x.len() as f64
            + halfway(&w, 256) as f64 / w.len() as f64;
        let (x, w) = (exact(&x), exact(&w));
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let (mut error, mut cost) = (0.0, 0.0);
        for (r, row) in single.chunks_exact(n).enumerate() {
            for (c, got) in row.iter().enumerate() {
                let (xs, ws) = (r * k..(r + 1) * k, c * k..(c + 1) * k);
                let want = dot(&xr[xs.clone()], &wr[ws.clone()]);
                error += (f64::from(*got) - want).powi(2);
                cost += (dot(&x[xs], &w[ws]) - want).powi(2);
            }
        }
        // A value that goes the other way from halfway is one step off, and
        // rounding costs a value 1/12 of a squared step: 12 times as much. Twice
        // that, since scales differ. A wrong scale, row or column is above 1.
        let limit = 1e-6 + 24.0 * ties;
        let share = error / cost;
        println!("{rows}x{k}x{n}: {share:.1e} of the error of rounding, limit {limit:.1e}");
        assert!(limit < 0.1 && share < limit, "{rows}x{k}x{n}");
    }
}

/// Rounding must not turn a broken input into an ordinary number.
#[test]
#[ignore = "needs a GPU"]
fn a_broken_input_breaks_its_row_of_a_rounded_product() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let (rows, k, n) = (20, 512, 32);
    let data = blocks(n * k / 256, 144, &[0, 2], 7);
    let Some(placed) = place_rounded(&gpu, PackedFormat::Q4K, &data, n, k) else {
        return;
    };
    for broken in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut x = uneven(rows, k);
        x[3 * k + 77] = broken;
        let x = gpu.upload(&x).unwrap();
        let out = &gpu.linear_placed_each_d(&x, rows, &[&placed]).unwrap()[0];
        for (r, row) in out.to_host_owned().unwrap().chunks_exact(n).enumerate() {
            let finite = row.iter().filter(|v| v.is_finite()).count();
            assert_eq!(finite, if r == 3 { 0 } else { n }, "{broken} row {r}");
        }
    }
}
