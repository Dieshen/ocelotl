//! The TDT greedy loop on the GPU, held to `greedy_decode` step for step.
//!
//! Needs a GPU and (for the first two tests) local artifacts, so ignored by
//! default:
//!
//! `OCELOTL_PARAKEET_GGUF=... OCELOTL_PARAKEET_REF_DIR=... cargo test --release
//! -p ocelotl-models --features cubecl-vulkan --test parakeet_device_decoder_gpu
//! -- --ignored --nocapture`

#![cfg(feature = "cubecl-wgpu")]

mod common;

use std::sync::Arc;

use ocelotl_kernels::{
    CpuKernelBackend, CpuKernelMode, CubeClKernelBackend, KernelBackend, LinearWeight, transpose_2d,
};
use ocelotl_models::parakeet::decoder::{
    BLANK, ENC_HIDDEN, JOINT_HIDDEN, JOINT_WIDTH, JointWeights, LstmLayerWeights, PRED_HIDDEN,
    PredNetWeights, TdtConfig, TdtDecode, VOCAB_SIZE, greedy_decode,
};
use ocelotl_models::parakeet::device_decoder::DeviceDecoder;
use ocelotl_models::parakeet::model::ParakeetModel;

const REF_FRAMES: usize = 138;

fn fixtures() -> (std::path::PathBuf, std::path::PathBuf) {
    match (
        common::env_path("OCELOTL_PARAKEET_GGUF"),
        common::env_path("OCELOTL_PARAKEET_REF_DIR"),
    ) {
        (Some(g), Some(r)) => (g, r),
        _ => panic!("set OCELOTL_PARAKEET_GGUF and OCELOTL_PARAKEET_REF_DIR"),
    }
}

fn cpu() -> CpuKernelBackend {
    CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Avx2, 8).expect("avx2")
}

fn gpu() -> Arc<dyn KernelBackend> {
    Arc::new(CubeClKernelBackend::new_gpu(0))
}

fn device_decode(
    prednet: &PredNetWeights,
    joint: &JointWeights,
    config: TdtConfig,
    hidden: &[f32],
    frames: usize,
) -> TdtDecode {
    let backend = gpu();
    let dec = DeviceDecoder::place(prednet, joint, config, backend.clone())
        .expect("place")
        .expect("the GPU backend places a device decoder");
    let h = backend.upload(hidden).expect("upload");
    dec.decode(&h, frames).expect("device decode")
}

fn assert_same_steps(name: &str, got: &TdtDecode, want: &TdtDecode) {
    let first = got.steps.iter().zip(&want.steps).position(|(g, w)| g != w);
    assert!(
        first.is_none() && got.steps.len() == want.steps.len(),
        "{name}: device loop diverges at step {first:?} (device {} steps, host {}): device {:?} host {:?}",
        got.steps.len(),
        want.steps.len(),
        first.map(|i| got.steps[i]),
        first.and_then(|i| want.steps.get(i)),
    );
    assert_eq!(got.tokens, want.tokens, "{name}: tokens");
    assert_eq!(got.frames, want.frames, "{name}: frames");
    assert_eq!(
        got.prednet_evals, want.prednet_evals,
        "{name}: prednet evals"
    );
    eprintln!(
        "PARAKEET_DEVICE_DECODE {name}: {} steps, {} tokens, {} prednet evals, identical",
        got.steps.len(),
        got.tokens.len(),
        got.prednet_evals
    );
}

#[test]
#[ignore = "needs a GPU and local artifacts"]
fn device_decode_of_the_reference_encoder_output_is_token_and_frame_exact() {
    let (gguf, ref_dir) = fixtures();
    let model = ParakeetModel::from_gguf(&gguf).expect("gguf");
    let w = model.weights();
    let channel_major = common::read_f32(&ref_dir.join("enc").join("outputs.f32"));
    let hidden = transpose_2d(&channel_major, ENC_HIDDEN, REF_FRAMES);

    let host = greedy_decode(
        &hidden,
        REF_FRAMES,
        &w.prednet,
        &w.joint,
        TdtConfig::default(),
        &cpu(),
    )
    .expect("host decode");
    let device = device_decode(
        &w.prednet,
        &w.joint,
        TdtConfig::default(),
        &hidden,
        REF_FRAMES,
    );
    assert_same_steps("reference encoder", &device, &host);

    let decode = ref_dir.join("decode");
    let want_tokens: Vec<u32> = common::read_i32(&decode.join("tokens.i32"))
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let want_frames: Vec<usize> = common::read_i32(&decode.join("frames.i32"))
        .into_iter()
        .map(|v| v as usize)
        .collect();
    assert_eq!(device.tokens, want_tokens, "tokens vs reference");
    assert_eq!(device.frames, want_frames, "frames vs reference");
    let step_frames: Vec<usize> = common::read_i32(&decode.join("step_frames.i32"))
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let got_step_frames: Vec<usize> = device.steps.iter().map(|s| s.frame).collect();
    assert_eq!(
        got_step_frames, step_frames,
        "every step's frame vs reference"
    );
}

#[test]
#[ignore = "needs a GPU and local artifacts"]
fn the_whole_gpu_pipeline_transcribes_the_reference_clip_exactly() {
    let (gguf, ref_dir) = fixtures();
    let audio = common::read_f32(&ref_dir.join("parity_jfk_audio.f32"));
    let model = ParakeetModel::from_gguf(&gguf)
        .expect("gguf")
        .with_device_encoder(gpu())
        .expect("place");
    assert!(model.device_decoder().is_some(), "decoder was not placed");
    let got = model.decode_audio(&audio, &cpu()).expect("decode");
    let decode = ref_dir.join("decode");
    let want_tokens: Vec<u32> = common::read_i32(&decode.join("tokens.i32"))
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let want_frames: Vec<usize> = common::read_i32(&decode.join("frames.i32"))
        .into_iter()
        .map(|v| v as usize)
        .collect();
    assert_eq!(got.tokens, want_tokens, "tokens vs reference");
    assert_eq!(got.frames, want_frames, "frames vs reference");
    eprintln!(
        "PARAKEET_DEVICE_PIPELINE tokens={} frames match the reference",
        got.tokens.len()
    );
}

/// A prediction network that outputs zero for every token, and a joint whose
/// projections are zero, so the logits are `head_b` at every step: each test
/// below pins one branch of the loop with it.
fn pinned(head_b: Vec<f32>) -> (PredNetWeights, JointWeights) {
    let h = PRED_HIDDEN;
    let prednet = PredNetWeights {
        embedding: vec![0.0; VOCAB_SIZE * h],
        layers: (0..2)
            .map(|_| LstmLayerWeights {
                weight_ih: LinearWeight::from(vec![0.0; 4 * h * h]),
                weight_hh: LinearWeight::from(vec![0.0; 4 * h * h]),
                bias_ih: vec![0.0; 4 * h],
                bias_hh: vec![0.0; 4 * h],
            })
            .collect(),
    };
    let joint = JointWeights {
        enc_proj_w: LinearWeight::from(vec![0.0; JOINT_HIDDEN * ENC_HIDDEN]),
        enc_proj_b: vec![0.0; JOINT_HIDDEN],
        pred_proj_w: LinearWeight::from(vec![0.0; JOINT_HIDDEN * h]),
        pred_proj_b: vec![0.0; JOINT_HIDDEN],
        head_w: LinearWeight::from(vec![0.0; JOINT_WIDTH * JOINT_HIDDEN]),
        head_b,
    };
    (prednet, joint)
}

fn head(token: usize, duration_index: usize) -> Vec<f32> {
    let mut b = vec![0.0; JOINT_WIDTH];
    b[token] = 5.0;
    b[VOCAB_SIZE + duration_index] = 5.0;
    b
}

#[test]
#[ignore = "needs a GPU"]
fn each_loop_rule_matches_the_host_loop() {
    let frames = 7;
    let hidden = vec![0.0; frames * ENC_HIDDEN];
    let cases = [
        // A non-blank at duration 0 emits max_tokens_per_step times, then time
        // is forced forward.
        ("non-blank, duration 0", head(17, 0)),
        // A blank at duration 0 advances one frame.
        ("blank, duration 0", head(BLANK as usize, 0)),
        // Duration 3 jumps three frames whatever the token.
        ("non-blank, duration 3", head(42, 3)),
        ("blank, duration 2", head(BLANK as usize, 2)),
    ];
    for (name, b) in cases {
        let (prednet, joint) = pinned(b);
        let host = greedy_decode(
            &hidden,
            frames,
            &prednet,
            &joint,
            TdtConfig::default(),
            &cpu(),
        )
        .expect("host");
        let device = device_decode(&prednet, &joint, TdtConfig::default(), &hidden, frames);
        assert_same_steps(name, &device, &host);
    }
    // Ties: every token logit equal, so the first maximum (token 0) must win,
    // as the host's strict `>` scan picks it.
    let (prednet, joint) = pinned({
        let mut b = vec![1.0; JOINT_WIDTH];
        b[VOCAB_SIZE + 1] = 2.0;
        b
    });
    let host = greedy_decode(
        &hidden,
        frames,
        &prednet,
        &joint,
        TdtConfig::default(),
        &cpu(),
    )
    .expect("host");
    let device = device_decode(&prednet, &joint, TdtConfig::default(), &hidden, frames);
    assert_eq!(host.tokens.first(), Some(&0));
    assert_same_steps("all logits tied", &device, &host);
}

#[test]
#[ignore = "needs a GPU"]
fn the_step_limit_is_an_error_on_both_loops() {
    let frames = 3;
    let hidden = vec![0.0; frames * ENC_HIDDEN];
    let (prednet, joint) = pinned(head(17, 0));
    let config = TdtConfig {
        max_steps: 5,
        ..TdtConfig::default()
    };
    assert!(greedy_decode(&hidden, frames, &prednet, &joint, config, &cpu()).is_err());
    let backend = gpu();
    let dec = DeviceDecoder::place(&prednet, &joint, config, backend.clone())
        .unwrap()
        .unwrap();
    let h = backend.upload(&hidden).unwrap();
    assert!(
        dec.decode(&h, frames).is_err(),
        "device loop ignored max_steps"
    );
}
