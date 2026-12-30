//! Model-family implementations.
//!
//! Each family is its own submodule (`qwen`, `gemma`, `whisper`). Family
//! types are NOT re-exported at the crate root; call sites use the family
//! namespace explicitly:
//!
//! - `ocelotl_models::qwen::Qwen2_5Model`
//! - `ocelotl_models::gemma::Gemma4Config`
//! - `ocelotl_models::whisper::WhisperModel`

pub mod audio;
pub mod embedding;
pub mod eval;
pub mod gemma;
mod gguf;
pub mod parakeet;
pub mod qwen;
pub mod sortformer;
pub mod whisper;

use ocelotl_kernels::{CpuKernelBackend, CpuKernelMode};

/// One thread per physical core where Linux says how many there are, otherwise
/// one per logical CPU.
///
/// The microkernel keeps both FMA units busy, so a second thread on a core only
/// takes cache from the first. Measured on 8 cores with 16 threads, Harrier
/// 270m, one 128-token text: 48 ms on 8 threads and 58 ms on 16.
fn embedding_threads() -> usize {
    let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut cores = std::collections::HashSet::new();
    for cpu in std::fs::read_dir("/sys/devices/system/cpu")
        .into_iter()
        .flatten()
        .flatten()
    {
        let siblings = cpu.path().join("topology/thread_siblings_list");
        cores.extend(std::fs::read_to_string(siblings));
    }
    match cores.len() {
        0 => logical,
        n => n.min(logical),
    }
}

/// Build the CPU kernel backend the text embedders run on.
///
/// Picks the fastest mode the host supports — `Avx2` (with FMA) on capable
/// x86_64, else the autovectorizable `Optimized` scalar path — and gives it a
/// rayon pool sized by [`embedding_threads`]. One text is split across the pool
/// at every stage; small stages stay on one thread.
pub(crate) fn cpu_embedding_backend() -> CpuKernelBackend {
    let threads = embedding_threads();
    #[cfg(target_arch = "x86_64")]
    let mode = if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        CpuKernelMode::Avx2
    } else {
        CpuKernelMode::Optimized
    };
    #[cfg(not(target_arch = "x86_64"))]
    let mode = CpuKernelMode::Optimized;
    match CpuKernelBackend::with_mode_and_threads(mode, threads) {
        Ok(backend) => backend,
        Err(_) => CpuKernelBackend::optimized(),
    }
}
