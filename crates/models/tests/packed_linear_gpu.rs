//! GPU-packed GGUF linears against the loader's dequantizer.
//!
//! Needs a GPU, so ignored by default:
//! `cargo test --release -p ocelotl-models --features cubecl-vulkan
//! --test packed_linear_gpu -- --ignored --nocapture`

#![cfg(feature = "_gpu")]

use ocelotl_kernels::cubecl_backend::PackedFormat;
use ocelotl_kernels::{CubeClKernelBackend, DeviceLinear, KernelBackend};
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
        .upload_packed(format, &packed, picked.len() * k, scale)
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

/// The same product, 1, 2, 3 and 4 rows at a time.
fn in_pieces(
    gpu: &CubeClKernelBackend,
    placed: &DeviceLinear,
    x: &[f32],
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut got = Vec::new();
    let mut left = x;
    for rows in (1..=4).cycle() {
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
    let (n, k) = (80, 1024);
    let q4 = blocks(n * k / 256, 144, &[0, 2], 1);
    check(PackedFormat::Q4K, GgmlTensorType::Q4K, q4, n, k);
    let q5 = blocks(n * k / 256, 176, &[0, 2], 4);
    check(PackedFormat::Q5K, GgmlTensorType::Q5K, q5, n, k);
    let q6 = blocks(n * k / 256, 210, &[208], 2);
    check(PackedFormat::Q6K, GgmlTensorType::Q6K, q6, n, k);
    let q8 = blocks(n * k / 32, 34, &[0], 3);
    check(PackedFormat::Q8_0, GgmlTensorType::Q8_0, q8, n, k);
}
