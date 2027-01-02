//! Spike: a tensor-core (CMMA) GEMM at the Parakeet encoder's live-window shapes.
//!
//! The resident probe (`parakeet_resident_gemm_gpu.rs`) showed ocelotl's f32
//! register-blocked GEMM at 2-3.4 TFLOP/s on an RTX 4080 SUPER: 94 ms of linears
//! per 15 s window against a 100 ms budget for everything. Tensor cores need
//! f16 (or bf16) inputs and CMMA, which CubeCL exposes on CUDA and on wgpu's
//! SPIR-V compiler (`cubecl/vulkan`), not on WGSL.
//!
//! This is the smallest CMMA GEMM: one plane per 16x16 output tile, f16 inputs,
//! f32 accumulation, `Out = X · Wᵀ` with `W` in the `[out][in]` layout
//! `linear_out_by_in` already uses (loaded column-major). It answers one
//! question: is tensor-core throughput reachable from CubeCL on this card, and
//! by how much does it beat the f32 kernel?
//!
//! Run: `cargo test --release -p ocelotl-kernels --features cubecl-vulkan`
//! --test parakeet_cmma_gemm_gpu -- --ignored --nocapture`

#![cfg(feature = "cubecl-vulkan")]

use std::time::Instant;

use cubecl::Device;
use cubecl::ir::features::MmaConfig;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use half::f16;
use ocelotl_kernels::{CpuKernelBackend, CpuKernelMode};

const TILE: usize = 16;

#[cube(launch_unchecked)]
fn cast_f32_to_f16(input: &[f32], out: &mut [f16]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = f16::cast_from(input[ABSOLUTE_POS]);
    }
}

/// `out[rows][n] = x[rows][k] · w[n][k]ᵀ`. One plane computes one 16x16 tile.
#[cube(launch_unchecked)]
fn gemm_cmma_16(x: &[f16], w: &[f16], out: &mut [f32], k: usize, n: usize) {
    let col0 = CUBE_POS_X as usize * 16;
    let row0 = CUBE_POS_Y as usize * 16;
    let acc = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0,
    );
    for step in 0..k / 16 {
        let kk = step * 16;
        let a = cmma::Matrix::<f16>::from_slice(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::RowMajor,
            x.slice(row0 * k + kk, x.len()),
            k as u32,
        );
        let b = cmma::Matrix::<f16>::from_slice(
            cmma::MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::ColMajor,
            w.slice(col0 * k + kk, w.len()),
            k as u32,
        );
        cmma::execute::<f16, f16, f32, f32, _>(&a, &b, &acc, &acc);
    }
    cmma::store(
        out.slice_mut(row0 * n + col0, out.len()),
        &acc,
        n as u32,
        cmma::MatrixLayout::RowMajor,
    );
}

fn deterministic(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32) - 0.5
        })
        .collect()
}

#[test]
#[ignore = "GPU spike: needs cubecl-wgpu + cubecl/vulkan and an idle machine"]
fn cmma_gemm_at_parakeet_window_shapes() {
    const CALLS: usize = 50;
    let client = Device::Wgpu(Default::default()).client();
    let half = ElemType::Float(FloatKind::F16);
    let available = client.features().matmul.cmma.contains(&MmaConfig {
        a_type: half,
        b_type: half,
        cd_type: ElemType::Float(FloatKind::F32),
        m: 16,
        k: 16,
        n: 16,
    });
    if !available {
        assert!(
            std::env::var_os("OCELOTL_EXPECT_CMMA").is_none(),
            "OCELOTL_EXPECT_CMMA is set but the device has no f16 tensor cores"
        );
        eprintln!("skipped: the device has no f16 tensor cores");
        return;
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let cpu = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Avx2, threads).expect("cpu");

    // (label, rows, in, out, calls_per_block); rows are padded to a 16 multiple.
    let shapes: &[(&str, usize, usize, usize, usize)] = &[
        ("ffn up d->ffn", 188, 1024, 4096, 2),
        ("ffn down ffn->d", 188, 4096, 1024, 2),
        ("q,k,v,o,pw2 d->d", 188, 1024, 1024, 5),
        ("pw1 d->2d", 188, 1024, 2048, 1),
        ("pos (2r-1) d->d", 375, 1024, 1024, 1),
    ];
    eprintln!("PARAKEET_CMMA_SPIKE calls_per_shape={CALLS}");
    eprintln!(
        "{:<20} {:>5} {:>5} {:>5} {:>9} {:>9} {:>10}",
        "shape", "rows", "in", "out", "gpu_us", "TFLOP/s", "max_rel"
    );
    let mut block = 0.0_f64;
    for &(label, rows, k, n, per_block) in shapes {
        let rows_p = rows.div_ceil(TILE) * TILE;
        let mut x = deterministic(rows * k, 1);
        x.resize(rows_p * k, 0.0);
        let w = deterministic(n * k, 2);

        let to_f16 = |host: &[f32]| {
            let src = client.create_from_slice(f32::as_bytes(host));
            let dst = client.empty(host.len() * 2);
            unsafe {
                cast_f32_to_f16::launch_unchecked(
                    &client,
                    CubeCount::Static((host.len() as u32).div_ceil(256), 1, 1),
                    CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(src, host.len()),
                    BufferArg::from_raw_parts(dst.clone(), host.len()),
                );
            }
            dst
        };
        let (xh, wh) = (to_f16(&x), to_f16(&w));
        let out = client.empty(rows_p * n * 4);
        let launch = || unsafe {
            gemm_cmma_16::launch_unchecked(
                &client,
                CubeCount::Static((n / TILE) as u32, (rows_p / TILE) as u32, 1),
                CubeDim::new_1d(32),
                BufferArg::from_raw_parts(xh.clone(), rows_p * k),
                BufferArg::from_raw_parts(wh.clone(), n * k),
                BufferArg::from_raw_parts(out.clone(), rows_p * n),
                k,
                n,
            );
        };

        launch();
        let got = f32::from_bytes(&client.read_one(out.clone()).expect("read")).to_vec();
        let mut want = vec![0.0_f32; rows * n];
        cpu.linear_out_by_in(&x[..rows * k], rows, k, &w, n, None, &mut want)
            .expect("cpu");
        // f16 inputs: compare against f32 with a scale-aware bound.
        let scale = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let max_rel = want
            .iter()
            .zip(got.iter())
            .map(|(a, b)| (a - b).abs() / scale)
            .fold(0.0_f32, f32::max);

        let start = Instant::now();
        for _ in 0..CALLS {
            launch();
        }
        let _ = client.read_one(out.clone()).expect("sync");
        let s = start.elapsed().as_secs_f64() / CALLS as f64;
        let flop = 2.0 * (rows * k * n) as f64;
        eprintln!(
            "{label:<20} {rows:>5} {k:>5} {n:>5} {:>9.1} {:>9.2} {max_rel:>10.2e}",
            s * 1e6,
            flop / s / 1e12
        );
        assert!(
            max_rel < 5e-3,
            "{label}: CMMA result off by {max_rel:.3e} of the output scale"
        );
        block += s * per_block as f64;
    }
    eprintln!(
        "PARAKEET_CMMA_SPIKE per-block linears {:.3} ms; 24 blocks {:.1} ms",
        block * 1e3,
        block * 24e3
    );
}
