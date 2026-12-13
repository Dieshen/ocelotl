//! Shared helpers for the opt-in Parakeet benchmark and profiling tests.
//!
//! One copy, so the benchmark and the profile cannot drift into measuring two
//! slightly different things (two backends, two warm-up rules).

#![allow(dead_code)] // each test binary uses a different subset

use std::path::{Path, PathBuf};
use std::time::Instant;

use ocelotl_kernels::{CpuKernelBackend, CpuKernelMode};

pub fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var(key).ok().map(PathBuf::from)
}

pub fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn read_i32(path: &Path) -> Vec<i32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Backend with a rayon pool of `threads` workers, AVX2 when the host has it.
///
/// `linear_out_by_in` dispatches to the pool on its own once one exists, so this
/// is the whole of "turn on multi-threading" for the Parakeet path.
pub fn threaded_backend(threads: usize) -> CpuKernelBackend {
    CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Avx2, threads)
        .or_else(|_| CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Optimized, threads))
        .expect("threaded cpu backend")
}

/// Which mode [`threaded_backend`] gets on this host. Every report prints it:
/// AVX2 and the portable path differ by ~100x on this encoder, so a run that
/// silently fell back would look like a regression, not a misconfiguration.
pub fn backend_mode_name() -> &'static str {
    if CpuKernelBackend::with_mode(CpuKernelMode::Avx2).is_ok() {
        "avx2"
    } else {
        "optimized(scalar)"
    }
}

/// Host parallelism, or `OCELOTL_PARAKEET_BENCH_THREADS` when set.
pub fn bench_threads() -> usize {
    std::env::var("OCELOTL_PARAKEET_BENCH_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// Minimum of `repeats` timings of `f`, in seconds, after one warm-up call.
///
/// The warm-up pays page faults on freshly loaded weights; the minimum is the
/// least noisy estimate of the underlying cost.
pub fn best_of<T>(repeats: usize, mut f: impl FnMut() -> T) -> (f64, T) {
    let mut out = f();
    let mut best = f64::INFINITY;
    for _ in 0..repeats.max(1) {
        let start = Instant::now();
        out = f();
        best = best.min(start.elapsed().as_secs_f64());
    }
    (best, out)
}

/// Deterministic pseudo-random values in [-0.5, 0.5): synthetic GEMM operands
/// whose timing does not depend on a model file. Not for correctness checks.
pub fn synthetic(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}
