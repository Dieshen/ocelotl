//! `place_linear` + `linear_placed_d` on the GPU, against the CPU linear.
//!
//! Needs a GPU, so ignored by default. With `cubecl-vulkan` on a device with
//! f16 CMMA the weights run on tensor cores; set `OCELOTL_EXPECT_CMMA=1` to
//! make the test fail if they silently fell back to f32 instead.
//! `cargo test --release -p ocelotl-kernels --features cubecl-vulkan
//! --test linear_placed_gpu -- --ignored --nocapture`

#![cfg(feature = "_gpu")]

use half::f16;
use ocelotl_kernels::cubecl_backend::{CMMA_F16_KIND, GPU_F32_KIND};
use ocelotl_kernels::{CpuKernelBackend, CubeClKernelBackend, KernelBackend, LinearWeight};

/// Values spanning three decades with mixed signs, so a dropped tile, a
/// transposed operand or a wrong stride changes the result visibly.
fn data(len: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let unit = (s as f32 / u32::MAX as f32) * 2.0 - 1.0;
            unit * [0.05, 0.5, 4.0][i % 3]
        })
        .collect()
}

fn f16_round(v: &[f32]) -> Vec<f32> {
    v.iter().map(|x| f16::from_f32(*x).to_f32()).collect()
}

/// Run one linear on `gpu` and compare with the CPU linear on `reference_x/w`.
#[allow(clippy::too_many_arguments)]
fn check(
    gpu: &CubeClKernelBackend,
    rows: usize,
    k: usize,
    n: usize,
    with_bias: bool,
    expect_kind: &str,
    rel_tol: f32,
) {
    let cpu = CpuKernelBackend::scalar();
    let (x, w) = (data(rows * k, 7 + rows as u32), data(n * k, 11 + n as u32));
    let bias = data(n, 13);
    let placed = gpu
        .place_linear(&LinearWeight::F32(w.clone()), n, k)
        .expect("place");
    assert_eq!(placed.kind(), expect_kind, "rows={rows} k={k} n={n}");
    let (rx, rw) = if expect_kind == CMMA_F16_KIND {
        (f16_round(&x), f16_round(&w))
    } else {
        (x.clone(), w.clone())
    };
    let mut want = vec![0.0_f32; rows * n];
    cpu.linear_out_by_in(
        &rx,
        rows,
        k,
        &rw,
        n,
        with_bias.then_some(&bias[..]),
        &mut want,
    )
    .unwrap();

    let xd = gpu.upload(&x).unwrap();
    let bd = gpu.upload(&bias).unwrap();
    let out = gpu.alloc(rows * n).unwrap();
    gpu.linear_placed_d(&xd, rows, &placed, with_bias.then_some(&bd), &out)
        .expect("linear_placed_d");
    let got = out.to_host_owned().unwrap();

    let scale = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let (worst, at) = got
        .iter()
        .zip(&want)
        .enumerate()
        .map(|(i, (g, r))| ((g - r).abs(), i))
        .fold((0.0_f32, 0), |m, v| if v.0 > m.0 { v } else { m });
    eprintln!(
        "LINEAR_PLACED {expect_kind} rows={rows} k={k} n={n} bias={with_bias} max_abs={worst:.3e} scale={scale:.3e} at row {}",
        at / n
    );
    assert!(scale > 1.0, "reference too small to test anything: {scale}");
    assert!(
        worst <= rel_tol * scale,
        "{expect_kind} rows={rows} k={k} n={n}: max abs diff {worst} at {at} (row {}) > {rel_tol} x {scale}",
        at / n
    );
}

fn cmma_available() -> bool {
    let probe = CubeClKernelBackend::new_gpu(0)
        .place_linear(&LinearWeight::F32(vec![0.0; 16 * 16]), 16, 16)
        .unwrap();
    let on = probe.kind() == CMMA_F16_KIND;
    if std::env::var_os("OCELOTL_EXPECT_CMMA").is_some() {
        assert!(
            on,
            "OCELOTL_EXPECT_CMMA is set but weights were placed as {}",
            probe.kind()
        );
    }
    on
}

#[test]
#[ignore = "needs a GPU"]
fn placed_linear_matches_cpu_at_parakeet_shapes_and_odd_row_counts() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    // f16 inputs on both sides: only the summation order differs.
    let (kind, tol) = if cmma_available() {
        (CMMA_F16_KIND, 1e-4)
    } else {
        (GPU_F32_KIND, 1e-5)
    };
    for rows in [1, 25, 188, 375] {
        check(&gpu, rows, 1024, 4096, false, kind, tol);
        check(&gpu, rows, 4096, 1024, false, kind, tol);
        check(&gpu, rows, 1024, 1024, true, kind, tol);
    }
}

/// Row counts and widths around multiples of 16x16 tiles: rows ending inside
/// a tile, and tile counts that do not divide evenly into larger groups.
#[test]
#[ignore = "needs a GPU"]
fn placed_linear_matches_cpu_at_uneven_tile_counts() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let (kind, tol) = if cmma_available() {
        (CMMA_F16_KIND, 1e-4)
    } else {
        (GPU_F32_KIND, 1e-5)
    };
    for rows in [1, 17, 33, 64, 65] {
        for n in [16, 48, 64, 80] {
            check(&gpu, rows, 256, n, true, kind, tol);
        }
    }
}

/// Sizes around the blocks of the workgroup kernel, 64x128 and smaller, with 64
/// inner values at a time: each axis ends inside a block, on one and just past.
#[test]
#[ignore = "needs a GPU"]
fn placed_linear_matches_cpu_around_the_edges_of_large_blocks() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let (kind, tol) = if cmma_available() {
        (CMMA_F16_KIND, 1e-4)
    } else {
        (GPU_F32_KIND, 1e-5)
    };
    for rows in [63, 127, 128, 129, 255, 256, 257, 300] {
        for (k, n) in [(16, 128), (64, 144), (80, 112), (208, 272)] {
            for bias in [false, true] {
                check(&gpu, rows, k, n, bias, kind, tol);
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn without_cmma_or_off_tile_shapes_fall_back_to_f32() {
    let forced = CubeClKernelBackend::new_gpu(0).without_cmma();
    check(&forced, 188, 1024, 1024, true, GPU_F32_KIND, 1e-5);
    // 24 outputs do not tile into 16x16: f32 even where CMMA exists.
    let gpu = CubeClKernelBackend::new_gpu(0);
    check(&gpu, 25, 1024, 24, true, GPU_F32_KIND, 1e-5);
}

#[test]
#[ignore = "needs a GPU"]
fn cmma_linear_stays_within_f16_error_of_the_f32_linear() {
    if !cmma_available() {
        eprintln!("skipping: no f16 CMMA on this device");
        return;
    }
    // Against unrounded f32: the error f16 rounding itself introduces. The
    // CPU f16 simulation over 23 windows showed no change in transcript.
    let gpu = CubeClKernelBackend::new_gpu(0);
    let (rows, k, n) = (188, 4096, 1024);
    let (x, w) = (data(rows * k, 3), data(n * k, 5));
    let placed = gpu
        .place_linear(&LinearWeight::F32(w.clone()), n, k)
        .unwrap();
    let mut want = vec![0.0_f32; rows * n];
    CpuKernelBackend::scalar()
        .linear_out_by_in(&x, rows, k, &w, n, None, &mut want)
        .unwrap();
    let out = gpu.alloc(rows * n).unwrap();
    gpu.linear_placed_d(&gpu.upload(&x).unwrap(), rows, &placed, None, &out)
        .unwrap();
    let got = out.to_host_owned().unwrap();
    let scale = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(&want)
        .fold(0.0_f32, |m, (g, r)| m.max((g - r).abs()));
    eprintln!(
        "CMMA_VS_F32 max_abs={worst:.3e} scale={scale:.3e} ratio={:.2e}",
        worst / scale
    );
    assert!(
        worst <= 2e-3 * scale,
        "f16 error {worst} exceeds 2e-3 x {scale}"
    );
}
