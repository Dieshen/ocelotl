//! Transcribe a 16 kHz mono PCM16 WAV with Parakeet TDT on CPU, and time it.
//!
//! Two modes, both printing JSON:
//!
//! - **Whole file** (default): one warm-up run, then `repeats` timed runs of the
//!   full audio; reports the minimum, every run, RTF and the transcript.
//! - **Windows** (`window_s > 0`): splits the audio into consecutive, non-overlapping
//!   windows of `window_s` seconds (a trailing partial window is dropped) and
//!   transcribes them one at a time, the way a live transcriber is fed. Reports
//!   per-window latency (mean, p50, max) and the word count. This is the number
//!   that decides whether a live caption keeps up, and it is a different
//!   workload from the whole file: at ~188 encoder rows per 15 s window,
//!   per-call costs that vanish in a long file dominate.
//!
//! `OCELOTL_PARAKEET_ENCODER=gpu` runs the encoder stack device-resident on the GPU
//! (build with `--features cubecl-vulkan` for tensor cores, or `cubecl-wgpu`),
//! together with the subsampler and the TDT decode; only the mel frontend stays
//! on the CPU backend. In window mode the
//! first window is reported on its own (`first_window_s`): GPU pipeline compilation
//! lands there, and a live caption shows it.
//!
//! Model load is timed separately and excluded from both. Text comes from
//! `ocelotl-tokenizer`'s `JsonTokenizer`, the same path
//! `tests/parakeet_text_parity.rs` pins to the reference transcript.
//!
//! ```text
//! cargo run --release -p ocelotl-models --example parakeet_transcribe -- \
//!     <model.safetensors|model.gguf> <tokenizer.json> <audio.wav> [repeats=3] [threads=host] [window_s=0]
//! ```

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use ocelotl_kernels::{CpuKernelBackend, CpuKernelMode};
use ocelotl_models::parakeet::audio::PARAKEET_SAMPLE_RATE_HZ;
use ocelotl_models::parakeet::model::ParakeetModel;
use ocelotl_tokenizer::{JsonTokenizer, TokenId, Tokenizer};

const USAGE: &str = "usage: parakeet_transcribe <model.safetensors|model.gguf> <tokenizer.json> <audio.wav> \
                     [repeats=3] [threads=host] [window_s=0]";

/// Read a canonical RIFF/WAVE file holding 16 kHz mono 16-bit PCM.
fn read_wav_pcm16_mono_16k(path: &Path) -> Result<Vec<f32>, String> {
    let b = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err(format!("{} is not a RIFF/WAVE file", path.display()));
    }
    let mut i = 12;
    let mut format = None;
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let len = u32::from_le_bytes([b[i + 4], b[i + 5], b[i + 6], b[i + 7]]) as usize;
        let body = b
            .get(i + 8..i + 8 + len)
            .ok_or_else(|| format!("{}: chunk runs past end of file", path.display()))?;
        if id == b"fmt " {
            if body.len() < 16 {
                return Err("fmt chunk too short".into());
            }
            let tag = u16::from_le_bytes([body[0], body[1]]);
            let channels = u16::from_le_bytes([body[2], body[3]]);
            let rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            let bits = u16::from_le_bytes([body[14], body[15]]);
            format = Some((tag, channels, rate, bits));
        } else if id == b"data" {
            match format {
                Some((1, 1, rate, 16)) if rate == PARAKEET_SAMPLE_RATE_HZ => {}
                other => {
                    return Err(format!(
                        "need 16 kHz mono PCM16, got (tag, channels, rate, bits) = {other:?}"
                    ));
                }
            }
            return Ok(body
                .chunks_exact(2)
                .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
                .collect());
        }
        i += 8 + len + (len & 1);
    }
    Err(format!("{}: no data chunk", path.display()))
}

fn arg<T: std::str::FromStr>(args: &[String], i: usize, default: T) -> Result<T, String> {
    match args.get(i) {
        None => Ok(default),
        Some(s) => s
            .parse()
            .map_err(|_| format!("argument {i} `{s}` is not valid\n{USAGE}")),
    }
}

fn text(tokenizer: &JsonTokenizer, tokens: &[u32]) -> Result<String, String> {
    let ids: Vec<TokenId> = tokens.iter().copied().map(TokenId).collect();
    tokenizer
        .decode(&ids)
        .map_err(|e| format!("decode text: {e}"))
}

fn run(args: &[String]) -> Result<(), String> {
    let [_, weights, tokenizer, wav, ..] = args else {
        return Err(USAGE.into());
    };
    let repeats: usize = arg(args, 4, 3)?;
    let host = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads: usize = arg(args, 5, host)?;
    let window_s: f64 = arg(args, 6, 0.0)?;

    let audio = read_wav_pcm16_mono_16k(Path::new(wav))?;
    let rate = f64::from(PARAKEET_SAMPLE_RATE_HZ);
    let tokenizer = JsonTokenizer::from_json_path(tokenizer).map_err(|e| e.to_string())?;
    // AVX2 or nothing: the portable path is ~100x slower on this encoder, and a
    // silent fallback would read as a regression.
    let backend = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Avx2, threads)
        .map_err(|e| format!("AVX2 backend unavailable: {e}"))?;

    let t = Instant::now();
    let path = Path::new(weights);
    let model = if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        ParakeetModel::from_gguf(path)
    } else {
        ParakeetModel::from_safetensors(path)
    }
    .map_err(|e| e.to_string())?;
    let model = place_encoder(model)?;
    let encoder = model
        .device_encoder()
        .map_or("cpu", |d| d.linear_kind())
        .to_string();
    let load_s = t.elapsed().as_secs_f64();

    if window_s > 0.0 {
        let n = (window_s * rate) as usize;
        let windows: Vec<&[f32]> = audio.chunks(n).filter(|w| w.len() == n).collect();
        let first = windows
            .first()
            .ok_or_else(|| format!("audio is shorter than one {window_s} s window"))?;
        let t = Instant::now();
        model
            .decode_audio(first, &backend)
            .map_err(|e| e.to_string())?; // warm-up, reported on its own
        let first_window_s = t.elapsed().as_secs_f64();
        let mut lat = Vec::with_capacity(windows.len());
        let mut words = 0usize;
        let mut transcript = Vec::with_capacity(windows.len());
        for w in &windows {
            let t = Instant::now();
            let d = model.decode_audio(w, &backend).map_err(|e| e.to_string())?;
            lat.push(t.elapsed().as_secs_f64());
            let t = text(&tokenizer, &d.tokens)?;
            words += t.split_whitespace().count();
            transcript.push(t);
        }
        let mut sorted = lat.clone();
        sorted.sort_by(f64::total_cmp);
        // A second, separate pass timing frontend + subsampler + encoder only,
        // so the end-to-end numbers above are not perturbed by it. Decode is
        // the difference.
        let mut enc = Vec::with_capacity(windows.len());
        for w in &windows {
            let t = Instant::now();
            model.encode_audio(w, &backend).map_err(|e| e.to_string())?;
            enc.push(t.elapsed().as_secs_f64());
        }
        enc.sort_by(f64::total_cmp);
        let out = serde_json::json!({
            "mode": "windows", "model": weights, "backend": "avx2", "threads": threads,
            "encoder": encoder, "window_s": window_s, "windows": windows.len(),
            "load_s": load_s, "first_window_s": first_window_s,
            "lat_mean_s": lat.iter().sum::<f64>() / lat.len() as f64,
            "lat_p50_s": sorted[sorted.len() / 2],
            "lat_max_s": sorted[sorted.len() - 1],
            "encode_p50_s": enc[enc.len() / 2],
            "words": words,
            "text": transcript.join(" "),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    let mut runs = Vec::with_capacity(repeats);
    let mut tokens = Vec::new();
    for i in 0..=repeats.max(1) {
        let t = Instant::now();
        let d = model
            .decode_audio(&audio, &backend)
            .map_err(|e| e.to_string())?;
        if i > 0 {
            runs.push(t.elapsed().as_secs_f64()); // run 0 is the warm-up
        }
        tokens = d.tokens;
    }
    let best = runs.iter().copied().fold(f64::INFINITY, f64::min);
    let duration_s = audio.len() as f64 / rate;
    let transcript = text(&tokenizer, &tokens)?;
    let out = serde_json::json!({
        "mode": "whole", "model": weights, "backend": "avx2", "threads": threads,
        "encoder": encoder, "duration_s": duration_s, "load_s": load_s, "runs_s": runs, "best_s": best,
        "rtf_best": best / duration_s, "tokens": tokens.len(),
        "words": transcript.split_whitespace().count(), "text": transcript,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
    );
    Ok(())
}

/// Move the encoder stack to the GPU when `OCELOTL_PARAKEET_ENCODER=gpu`.
fn place_encoder(model: ParakeetModel) -> Result<ParakeetModel, String> {
    match std::env::var("OCELOTL_PARAKEET_ENCODER").as_deref() {
        Err(_) | Ok("cpu") => Ok(model),
        Ok("gpu") => gpu_encoder(model),
        Ok(other) => Err(format!(
            "OCELOTL_PARAKEET_ENCODER must be cpu or gpu, got {other}"
        )),
    }
}

#[cfg(feature = "cubecl-wgpu")]
fn gpu_encoder(model: ParakeetModel) -> Result<ParakeetModel, String> {
    let gpu = ocelotl_kernels::CubeClKernelBackend::new_gpu(0);
    model
        .with_device_encoder(std::sync::Arc::new(gpu))
        .map_err(|e| e.to_string())
}

#[cfg(not(feature = "cubecl-wgpu"))]
fn gpu_encoder(_: ParakeetModel) -> Result<ParakeetModel, String> {
    Err(
        "OCELOTL_PARAKEET_ENCODER=gpu needs a build with --features cubecl-wgpu or cubecl-vulkan"
            .into(),
    )
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
