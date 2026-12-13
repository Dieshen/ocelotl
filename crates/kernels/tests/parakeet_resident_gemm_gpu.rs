//! Does a device-resident Parakeet encoder have a chance on the GPU?
//!
//! The July probe (`parakeet_gemm_shapes_gpu.rs`) said no, but it measured a
//! different question: an RX 6600 over Vulkan, 138 rows, and the per-call
//! path that uploads the weights and the input and reads the output back on
//! every GEMM. A device-resident encoder pays none of that per call. This probe
//! keeps weights and activations on the device, issues the encoder's GEMMs at a
//! live 15 s window's size (188 rows), and syncs once per batch of calls.
//!
//! Go/no-go for the port: the projected 24-block GEMM time against the whole
//! per-window GPU budget (0.10 s, so the GEMMs need to fit well inside it).
//!
//! Requires a GPU feature: `--features cubecl-wgpu` (or `cubecl-hip`).

#![cfg(feature = "_gpu")]

use std::time::Instant;

use ocelotl_kernels::{CpuKernelBackend, CpuKernelMode, CubeClKernelBackend, KernelBackend};

/// The linears one Conformer block issues at 188 rows (a 15 s window).
/// `(label, rows, in_features, out_features, calls_per_block)`.
const SHAPES: &[(&str, usize, usize, usize, usize)] = &[
    ("ffn up d->ffn", 188, 1024, 4096, 2),
    ("ffn down ffn->d", 188, 4096, 1024, 2),
    ("q,k,v,o,pw2 d->d", 188, 1024, 1024, 5),
    ("pw1 d->2d", 188, 1024, 2048, 1),
    ("pos (2r-1) d->d", 375, 1024, 1024, 1),
];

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
#[ignore = "GPU probe: needs a GPU feature and an idle machine"]
fn parakeet_encoder_gemms_resident_on_gpu() {
    const CALLS: usize = 50;
    let gpu = CubeClKernelBackend::new_gpu(0);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let cpu = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Avx2, threads)
        .or_else(|_| CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Optimized, threads))
        .expect("cpu backend");

    eprintln!("PARAKEET_RESIDENT_GPU_PROBE calls_per_shape={CALLS} cpu_threads={threads}");
    eprintln!(
        "{:<20} {:>5} {:>5} {:>5} {:>9} {:>9} {:>9} {:>10}",
        "shape", "rows", "in", "out", "gpu_us", "cpu_us", "GFLOP/s", "max_rel"
    );
    let (mut gpu_block, mut cpu_block) = (0.0_f64, 0.0_f64);
    for &(label, rows, in_f, out_f, per_block) in SHAPES {
        let x = deterministic(rows * in_f, 1);
        let w = deterministic(out_f * in_f, 2);

        // Correctness first: a timing of the wrong function is worthless.
        let mut cpu_out = vec![0.0_f32; rows * out_f];
        cpu.linear_out_by_in(&x, rows, in_f, &w, out_f, None, &mut cpu_out)
            .expect("cpu gemm");
        let (xd, wd) = (
            gpu.upload(&x).expect("upload x"),
            gpu.upload(&w).expect("upload w"),
        );
        let yd = gpu.alloc(rows * out_f).expect("alloc y");
        gpu.linear_d(&xd, rows, in_f, &wd, out_f, None, &yd)
            .expect("gpu gemm");
        let gpu_out = yd.to_host_owned().expect("readback");
        let max_rel = cpu_out
            .iter()
            .zip(gpu_out.iter())
            .map(|(c, g)| (c - g).abs() / c.abs().max(1.0))
            .fold(0.0_f32, f32::max);
        assert!(
            max_rel < 1e-3,
            "{label}: GPU disagrees with CPU by {max_rel:.3e}"
        );

        // Resident timing: CALLS launches, one readback as the sync point.
        let start = Instant::now();
        for _ in 0..CALLS {
            gpu.linear_d(&xd, rows, in_f, &wd, out_f, None, &yd)
                .expect("gpu gemm");
        }
        let _ = yd.to_host_owned().expect("sync");
        let gpu_s = start.elapsed().as_secs_f64() / CALLS as f64;

        let start = Instant::now();
        for _ in 0..CALLS / 10 {
            cpu.linear_out_by_in(&x, rows, in_f, &w, out_f, None, &mut cpu_out)
                .expect("cpu gemm");
        }
        let cpu_s = start.elapsed().as_secs_f64() / (CALLS / 10) as f64;

        let flop = 2.0 * (rows * in_f * out_f) as f64;
        eprintln!(
            "{label:<20} {rows:>5} {in_f:>5} {out_f:>5} {:>9.1} {:>9.1} {:>9.0} {max_rel:>10.2e}",
            gpu_s * 1e6,
            cpu_s * 1e6,
            flop / gpu_s / 1e9
        );
        gpu_block += gpu_s * per_block as f64;
        cpu_block += cpu_s * per_block as f64;
    }
    eprintln!(
        "PARAKEET_RESIDENT_GPU_PROBE per-block linears: gpu={:.3} ms cpu={:.3} ms; 24 blocks: gpu={:.1} ms cpu={:.1} ms",
        gpu_block * 1e3,
        cpu_block * 1e3,
        gpu_block * 24e3,
        cpu_block * 24e3
    );
}
