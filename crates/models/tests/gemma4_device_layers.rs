//! Every layer of the GPU Gemma4 model against the CPU model, on the real
//! weights.
//!
//! The llama.cpp gate scores whole-model outputs, and a layer whose attention
//! was 10% too large passed it. This check sees one layer at a time: each GPU
//! layer is fed the CPU's own input (and the CPU's keys and values where it
//! shares them), so an error can neither accumulate nor hide behind another.
//!
//! The CPU side runs the packed weights dequantized to f32. Its usual kernels
//! copy llama.cpp and round the activations to 8 bits too. The GPU does not, so
//! here neither side does: that would hide the errors looked for. The exception
//! is Q4_K and Q6_K on CUDA and on cards without tensor cores, which round weights and inputs by a rule of their
//! own; there the CPU side does the same rounding, written separately.
//!
//! Limits are llama.cpp's for a backend against its CPU
//! (`tests/test-backend-ops.cpp`, b11606): NMSE `5e-4` after a matrix product.
//!
//! Needs a GPU, a pinned GGUF and about 15 GB of memory:
//! `OCELOTL_GEMMA4_GGUF_PATH=... cargo test --release -p ocelotl-models
//! --features cubecl-vulkan --test gemma4_device_layers -- --ignored --nocapture`

#![cfg(feature = "_gpu")]

#[path = "common/exact.rs"]
mod exact;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use exact::ExactLinears;
use ocelotl_core::TokenId;
use ocelotl_kernels::cubecl_backend::GPU_F32_KIND;
use ocelotl_kernels::{
    CpuKernelBackend, CpuKernelMode, CubeClKernelBackend, DeviceTensor, KernelBackend, LinearWeight,
};
use ocelotl_loader::inspect_gguf;
use ocelotl_models::gemma::gemma4::device::{DeviceKv, Gemma4DeviceModel};
use ocelotl_models::gemma::{Gemma4Config, load_gemma4_text_model_from_gguf};

const NMSE_LIMIT: f64 = 5e-4;
/// Past the 512-token sliding window, so its edge is exercised.
const ROWS: usize = 576;
const FAULT_LAYER: usize = 20;

/// Whether prompts are rounded here: on CUDA, and on Vulkan and ROCm cards
/// without tensor cores.
fn should_round() -> bool {
    let small = LinearWeight::F32(vec![0.0; 256]);
    let gpu = CubeClKernelBackend::new_gpu(0);
    let kind = gpu.place_linear(&small, 16, 16).unwrap().kind();
    cfg!(feature = "cubecl-cuda")
        || cfg!(any(feature = "cubecl-vulkan", feature = "cubecl-hip")) && kind == GPU_F32_KIND
}

/// NMSE over the whole tensor, and the largest over any one row.
///
/// The row figure is printed, not judged. Where the per-layer gate is shut
/// (every input below about -4.8) the branch is some 1e-6 against 1e2 on other
/// rows, and what is left of GELU there is rounding on either side: 6e-3 on
/// such a row of Q4_K_M's layer 21, where the CPU's own GELU is further from
/// the exact value (NMSE 8e-2) than from the GPU's (7e-3).
fn nmse(got: &[f32], want: &[f32], rows: usize) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let width = got.len() / rows;
    let (mut error, mut power, mut worst_row) = (0.0, 0.0, 0.0_f64);
    for (g, w) in got.chunks(width).zip(want.chunks(width)) {
        let e: f64 = g.iter().zip(w).map(|(g, w)| f64::from(g - w).powi(2)).sum();
        let p: f64 = w.iter().map(|w| f64::from(*w).powi(2)).sum();
        error += e;
        power += p;
        worst_row = worst_row.max(if e.is_nan() { f64::INFINITY } else { e / p });
    }
    (error / power, worst_row)
}

fn difference(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

struct Reference {
    tensors: BTreeMap<String, Vec<f32>>,
    logits: Vec<f32>,
}

impl Reference {
    fn at(&self, name: &str, layer: usize) -> &[f32] {
        &self.tensors[&format!("{name}-{layer}")]
    }
    fn layer_input(&self, layer: usize) -> &[f32] {
        match layer {
            0 => &self.tensors["inp_scaled"],
            _ => self.at("l_out", layer - 1),
        }
    }
}

/// `(stage, whole-tensor NMSE, worst single row's)` for every stage of one
/// layer, plus each residual branch as it was actually added. `fault` scales
/// the attention branch as it was added.
fn check_layer(
    model: &Gemma4DeviceModel,
    tokens: &[TokenId],
    reference: &Reference,
    layer: usize,
    fault: Option<f32>,
) -> Vec<(String, f64, f64)> {
    let gpu = model.backend();
    let (_, prompt) = model.start(tokens).unwrap();
    let input = reference.layer_input(layer);
    let hidden = gpu.upload(input).unwrap();
    let shared = model.kv_source(layer).map(|source| DeviceKv {
        k: gpu.upload(reference.at("Kcur_pos", source)).unwrap(),
        v: gpu.upload(reference.at("Vcur_normed", source)).unwrap(),
    });
    let mut seen: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut order = Vec::new();
    model
        .layer(
            layer,
            &hidden,
            &prompt,
            shared.as_ref(),
            &mut |name, t: &DeviceTensor| {
                let mut values = t.to_host_owned()?;
                if let ("attn_out", Some(factor)) = (name, fault) {
                    for (sum, input) in values.iter_mut().zip(input) {
                        *sum = input + factor * (*sum - input);
                    }
                    gpu.copy_into_d(&gpu.upload(&values)?, t, 0)?;
                }
                seen.insert(name.to_string(), values);
                order.push(name.to_string());
                Ok(())
            },
        )
        .unwrap();

    let rows = tokens.len();
    let mut out: Vec<(String, f64, f64)> = order
        .iter()
        .map(|name| {
            let (whole, row) = nmse(&seen[name], reference.at(name, layer), rows);
            (name.clone(), whole, row)
        })
        .collect();
    // The residual stream dwarfs a branch, so a wrong branch barely moves the
    // sum's NMSE. Compare what was added, not the sum.
    for (branch, after, before) in [
        ("attention branch", "attn_out", None),
        ("feed-forward branch", "pe_in", Some("attn_out")),
    ] {
        let (got_before, want_before) = match before {
            None => (input, input),
            Some(b) => (seen[b].as_slice(), reference.at(b, layer)),
        };
        let got = difference(&seen[after], got_before);
        let want = difference(reference.at(after, layer), want_before);
        let (whole, row) = nmse(&got, &want, rows);
        out.push((branch.to_string(), whole, row));
    }
    out
}

fn failures(stages: &[(String, f64, f64)]) -> Vec<String> {
    stages
        .iter()
        // Written so that NaN fails.
        .filter(|(_, whole, _)| !matches!(whole.partial_cmp(&NMSE_LIMIT), Some(o) if o.is_le()))
        .map(|(name, whole, _)| format!("{name} NMSE {whole:.2e}"))
        .collect()
}

fn lock_tokens(model: &Path) -> Vec<TokenId> {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/gemma4");
    ["q4_k_m", "q8_0"]
        .iter()
        .map(|quant| {
            let path = fixtures.join(format!("regression_lock_{quant}.json"));
            let text = std::fs::read_to_string(path).unwrap();
            serde_json::from_str::<serde_json::Value>(&text).unwrap()
        })
        .find(|lock| {
            lock["artifact"].as_str() == model.file_name().unwrap().to_str()
                && lock["artifact_bytes"].as_u64() == Some(std::fs::metadata(model).unwrap().len())
        })
        .expect("OCELOTL_GEMMA4_GGUF_PATH must name a pinned artifact")["tokens"]
        .as_array()
        .unwrap()[..ROWS]
        .iter()
        .map(|t| TokenId(t.as_u64().unwrap() as u32))
        .collect()
}

#[test]
#[ignore = "needs a GPU and a pinned Gemma4 GGUF"]
fn every_gpu_layer_matches_the_cpu_layer() {
    let path = PathBuf::from(std::env::var("OCELOTL_GEMMA4_GGUF_PATH").expect("GGUF path"));
    let tokens = lock_tokens(&path);
    let mut config = Gemma4Config::try_from(&inspect_gguf(&path).unwrap()).unwrap();
    config.multimodal = false;
    let scalar = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Scalar, 16).unwrap();
    let cpu = Arc::new(ExactLinears::new(scalar, should_round()));
    let model = load_gemma4_text_model_from_gguf(&path, config, cpu.clone()).unwrap();
    let started = std::time::Instant::now();
    let trace = model.prefill_with_trace(&tokens).unwrap();
    println!("CPU reference: {:.1}s", started.elapsed().as_secs_f64());
    cpu.print_peaks();
    let reference = Reference {
        tensors: trace.named_tensors,
        logits: trace.logits,
    };

    let model = Gemma4DeviceModel::place(model, CubeClKernelBackend::new_gpu(0)).unwrap();
    // `rounds` above is a guess at this, made before there was a GPU model.
    let packed = path.to_str().unwrap().contains("Q4_K");
    assert_eq!(model.rounds_prompts(), packed && should_round());
    let layers = model.config().block_count;
    let mut failed = Vec::new();
    let mut worst: BTreeMap<String, (f64, usize, f64, usize)> = BTreeMap::new();
    let (inputs, prompt) = model.start(&tokens).unwrap();
    for (name, got) in [
        ("inp_scaled", &inputs),
        ("inp_per_layer", prompt.per_layer_inputs()),
    ] {
        let (whole, row) = nmse(
            &got.to_host_owned().unwrap(),
            &reference.tensors[name],
            ROWS,
        );
        println!("{name}: NMSE {whole:.2e}, worst row {row:.2e}");
        failed.extend(failures(&[(name.to_string(), whole, row)]));
    }
    for layer in 0..layers {
        let stages = check_layer(&model, &tokens, &reference, layer, None);
        for (name, whole, row) in &stages {
            let entry = worst.entry(name.clone()).or_insert((0.0, 0, 0.0, 0));
            if *whole >= entry.0 {
                (entry.0, entry.1) = (*whole, layer);
            }
            if *row >= entry.2 {
                (entry.2, entry.3) = (*row, layer);
            }
        }
        failed.extend(
            failures(&stages)
                .iter()
                .map(|f| format!("layer {layer}: {f}")),
        );
    }
    println!("worst of {layers} layers (limit {NMSE_LIMIT:.0e} on the whole tensor):");
    for (name, (whole, at, row, row_at)) in &worst {
        println!("  {name:20} {whole:.2e} (layer {at:2})  worst row {row:.2e} (layer {row_at:2})");
    }
    let last = model
        .backend()
        .upload(reference.at("l_out", layers - 1))
        .unwrap();
    let logits = model.logits(&last, ROWS, ROWS - 1).unwrap();
    let (whole, _) = nmse(&logits, &reference.logits, 1);
    println!("logits from the CPU's last layer: NMSE {whole:.2e}");
    failed.extend(failures(&[("logits".into(), whole, whole)]));

    // The check must be able to fail: the error the whole-model gate let
    // through, 10% on one layer's attention.
    for factor in [1.10, 1.02] {
        let stages = check_layer(&model, &tokens, &reference, FAULT_LAYER, Some(factor));
        let caught = failures(&stages);
        println!("layer {FAULT_LAYER} attention x{factor}: {caught:?}");
        if factor == 1.10 {
            assert!(
                caught.iter().any(|f| f.starts_with("attention branch")),
                "a 10% attention error in layer {FAULT_LAYER} went unseen"
            );
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}
