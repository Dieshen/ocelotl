//! End-to-end Parakeet TDT: audio samples in, transcript out.
//!
//! Assembles the four stages that were built and gated independently — mel
//! frontend, 8x depthwise-striding subsampler, 24-block FastConformer encoder,
//! TDT prediction/joint/greedy decode — behind one call. Each stage keeps its
//! own parity test against the reference graph; this type only wires them.
//!
//! # Long-form audio
//!
//! The encoder uses full self-attention (`att_context_size = [-1, -1]`) with no
//! KV-cache shortcut, so its cost is quadratic in the subsampled frame count
//! (~12.5 frames per second of audio).
//!
//! **The binding constraint is memory, not time** — though it took fixing a
//! kernel to make that true. With attention vectorized and running on the thread
//! pool, the measured quadratic share is 0.3% at 11 s, 3% at 121 s and 14% at
//! 600 s, so RTF stays roughly flat (0.095 at 11 s and 0.09 at 121 s on 12
//! threads). What eventually bites is the `[T, 2T-1]` score transient: ~0.7 GB at
//! 600 s and ~2.7 GB at 20 minutes.
//!
//! [`ParakeetModel::encode_audio`] therefore guards on [`MAX_AUDIO_SECONDS`] for
//! allocation size, and [`ParakeetModel::encode_audio_chunked`] has no limit.
//! Note that chunking is **slower** than a single window below roughly 40
//! minutes of audio — see [`super::chunk`] for why, and for what that says about
//! benchmarking a workaround against a broken baseline.

use std::path::Path;
use std::sync::Arc;

use ocelotl_core::{OcelotlError, Result, RuntimeError};
use ocelotl_kernels::{KernelBackend, LinearWeight};
use ocelotl_loader::{
    GgmlTensorType, GgufManifest, GgufMetadataValue, inspect_gguf, load_gguf_k_quant_tensors_bytes,
    load_gguf_tensors_dequantized_f32, load_safetensors_tensors_f32,
};

use super::audio::{
    PARAKEET_MEL_BINS, PARAKEET_SAMPLE_RATE_HZ, ParakeetFeatures, parakeet_log_mel_on,
};
use super::chunk::plan_chunks;
use super::decoder::{
    JointWeights, LstmLayerWeights, PRED_LAYERS, PredNetWeights, TdtConfig, TdtDecode,
    greedy_decode,
};
use super::device_decoder::DeviceDecoder;
use super::device_encoder::DeviceEncoder;
use super::device_subsample::DeviceSubsampler;
use super::encoder::{BlockWeights, EncoderShape, encode};
use super::subsample::{SubsampleWeights, subsample, subsampled_frames};

/// Conformer blocks in `parakeet-tdt-0.6b-v3`.
pub const NUM_BLOCKS: usize = 24;

/// Longest audio the **single-window** path will attempt, in seconds.
///
/// A **memory** guard, and only that. Attention materializes a `[T, 2T-1]` score
/// transient per block: ~0.7 GB at 600 s, ~2.7 GB at 20 minutes, quadratic
/// thereafter.
///
/// This was 60 s, sized when the encoder's quadratic term was ~94% of runtime at
/// that length. It is not any more: with attention vectorized and threaded the
/// quadratic share at 600 s is 14%, and single-window beats chunking out to
/// roughly 40 minutes of audio. A 60 s ceiling would now push callers onto the
/// slower, lossier path for no reason.
///
/// [`ParakeetModel::encode_audio_chunked`] is not bounded by this and is the
/// right choice past it — for memory, not for speed.
pub const MAX_AUDIO_SECONDS: usize = 600;

fn rt<S: Into<String>>(m: S) -> OcelotlError {
    OcelotlError::Runtime(RuntimeError { message: m.into() })
}

/// Every weight the model needs, already in the layouts the kernels consume.
#[derive(Debug, Clone)]
pub struct ParakeetWeights {
    pub subsample: SubsampleWeights,
    pub blocks: Vec<BlockWeights>,
    pub prednet: PredNetWeights,
    pub joint: JointWeights,
}

const SUBSAMPLE_TENSORS: [&str; 12] = [
    "encoder.subsampling.layers.0.weight",
    "encoder.subsampling.layers.0.bias",
    "encoder.subsampling.layers.2.weight",
    "encoder.subsampling.layers.2.bias",
    "encoder.subsampling.layers.3.weight",
    "encoder.subsampling.layers.3.bias",
    "encoder.subsampling.layers.5.weight",
    "encoder.subsampling.layers.5.bias",
    "encoder.subsampling.layers.6.weight",
    "encoder.subsampling.layers.6.bias",
    "encoder.subsampling.linear.weight",
    "encoder.subsampling.linear.bias",
];

const BLOCK_TENSORS: [&str; 28] = [
    "norm_feed_forward1.weight",
    "norm_feed_forward1.bias",
    "feed_forward1.linear1.weight",
    "feed_forward1.linear2.weight",
    "norm_self_att.weight",
    "norm_self_att.bias",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.relative_k_proj.weight",
    "self_attn.bias_u",
    "self_attn.bias_v",
    "norm_conv.weight",
    "norm_conv.bias",
    "conv.pointwise_conv1.weight",
    "conv.depthwise_conv.weight",
    "conv.norm.running_mean",
    "conv.norm.running_var",
    "conv.norm.weight",
    "conv.norm.bias",
    "conv.pointwise_conv2.weight",
    "norm_feed_forward2.weight",
    "norm_feed_forward2.bias",
    "feed_forward2.linear1.weight",
    "feed_forward2.linear2.weight",
    "norm_out.weight",
    "norm_out.bias",
];

const JOINT_TENSORS: [&str; 6] = [
    "encoder_projector.weight",
    "encoder_projector.bias",
    "decoder.decoder_projector.weight",
    "decoder.decoder_projector.bias",
    "joint.head.weight",
    "joint.head.bias",
];

impl ParakeetWeights {
    /// Load every tensor from a `model.safetensors` in **one** pass.
    ///
    /// One call rather than one per module is not a micro-optimization: the
    /// loader reads and parses the whole 2.5 GB archive per invocation, so
    /// loading 26 modules separately would read 65 GB.
    pub fn from_safetensors(path: &Path) -> Result<Self> {
        let mut names: Vec<String> = SUBSAMPLE_TENSORS.iter().map(|s| s.to_string()).collect();
        for i in 0..NUM_BLOCKS {
            names.extend(
                BLOCK_TENSORS
                    .iter()
                    .map(|s| format!("encoder.layers.{i}.{s}")),
            );
        }
        names.push("decoder.embedding.weight".to_string());
        for l in 0..PRED_LAYERS {
            for t in ["weight_ih", "weight_hh", "bias_ih", "bias_hh"] {
                names.push(format!("decoder.lstm.{t}_l{l}"));
            }
        }
        names.extend(JOINT_TENSORS.iter().map(|s| s.to_string()));

        let loaded = load_safetensors_tensors_f32(path, &names)?;
        if loaded.len() != names.len() {
            return Err(rt(format!(
                "loaded {} tensors, expected {}",
                loaded.len(),
                names.len()
            )));
        }
        let mut it = loaded.into_iter().map(|t| t.values);
        let mut n = || it.next().expect("tensor count already checked");

        let subsample = SubsampleWeights {
            conv0_w: n(),
            conv0_b: n(),
            dw1_w: n(),
            dw1_b: n(),
            pw1_w: n(),
            pw1_b: n(),
            dw2_w: n(),
            dw2_b: n(),
            pw2_w: n(),
            pw2_b: n(),
            linear_w: n().into(),
            linear_b: n(),
        };
        let blocks = (0..NUM_BLOCKS)
            .map(|_| BlockWeights {
                norm_ff1_w: n(),
                norm_ff1_b: n(),
                ff1_l1: n().into(),
                ff1_l2: n().into(),
                norm_attn_w: n(),
                norm_attn_b: n(),
                q_proj: n().into(),
                k_proj: n().into(),
                v_proj: n().into(),
                o_proj: n().into(),
                pos_proj: n().into(),
                bias_u: n(),
                bias_v: n(),
                norm_conv_w: n(),
                norm_conv_b: n(),
                pw1: n().into(),
                dw: n(),
                bn_mean: n(),
                bn_var: n(),
                bn_w: n(),
                bn_b: n(),
                pw2: n().into(),
                norm_ff2_w: n(),
                norm_ff2_b: n(),
                ff2_l1: n().into(),
                ff2_l2: n().into(),
                norm_out_w: n(),
                norm_out_b: n(),
            })
            .collect();
        let embedding = n();
        let layers = (0..PRED_LAYERS)
            .map(|_| LstmLayerWeights {
                weight_ih: n().into(),
                weight_hh: n().into(),
                bias_ih: n(),
                bias_hh: n(),
            })
            .collect();
        let joint = JointWeights {
            enc_proj_w: n().into(),
            enc_proj_b: n(),
            pred_proj_w: n().into(),
            pred_proj_b: n(),
            head_w: n().into(),
            head_b: n(),
        };
        Ok(Self {
            subsample,
            blocks,
            prednet: PredNetWeights { embedding, layers },
            joint,
        })
    }
}

/// NeMo tensor names in a Parakeet GGUF (`general.architecture = asr`), in the
/// same order as [`SUBSAMPLE_TENSORS`], so both loaders fill the struct alike.
const GGUF_SUBSAMPLE_TENSORS: [&str; 12] = [
    "encoder.pre_encode.conv.0.weight",
    "encoder.pre_encode.conv.0.bias",
    "encoder.pre_encode.conv.2.weight",
    "encoder.pre_encode.conv.2.bias",
    "encoder.pre_encode.conv.3.weight",
    "encoder.pre_encode.conv.3.bias",
    "encoder.pre_encode.conv.5.weight",
    "encoder.pre_encode.conv.5.bias",
    "encoder.pre_encode.conv.6.weight",
    "encoder.pre_encode.conv.6.bias",
    "encoder.pre_encode.out.weight",
    "encoder.pre_encode.out.bias",
];

/// GGUF names for one Conformer block, in [`BLOCK_TENSORS`] order.
const GGUF_BLOCK_TENSORS: [&str; 28] = [
    "norm_feed_forward1.weight",
    "norm_feed_forward1.bias",
    "feed_forward1.linear1.weight",
    "feed_forward1.linear2.weight",
    "norm_self_att.weight",
    "norm_self_att.bias",
    "self_attn.linear_q.weight",
    "self_attn.linear_k.weight",
    "self_attn.linear_v.weight",
    "self_attn.linear_out.weight",
    "self_attn.linear_pos.weight",
    "self_attn.pos_bias_u",
    "self_attn.pos_bias_v",
    "norm_conv.weight",
    "norm_conv.bias",
    "conv.pointwise_conv1.weight",
    "conv.depthwise_conv.weight",
    "conv.batch_norm.running_mean",
    "conv.batch_norm.running_var",
    "conv.batch_norm.weight",
    "conv.batch_norm.bias",
    "conv.pointwise_conv2.weight",
    "norm_feed_forward2.weight",
    "norm_feed_forward2.bias",
    "feed_forward2.linear1.weight",
    "feed_forward2.linear2.weight",
    "norm_out.weight",
    "norm_out.bias",
];

/// GGUF names for the joint, in [`JOINT_TENSORS`] order.
const GGUF_JOINT_TENSORS: [&str; 6] = [
    "joint.enc.weight",
    "joint.enc.bias",
    "joint.pred.weight",
    "joint.pred.bias",
    "joint.joint_net.2.weight",
    "joint.joint_net.2.bias",
];

/// Refuse a GGUF this loader would misread: another architecture, or a Q8_0
/// layout other than ggml's standard `block_q8_0`, which the kernels assume.
fn check_parakeet_gguf(manifest: &GgufManifest) -> Result<()> {
    let text = |key: &str| match manifest.metadata_value(key) {
        Some(GgufMetadataValue::String(v)) => Some(v.as_str()),
        _ => None,
    };
    match text("general.architecture") {
        Some("asr") => {}
        other => {
            return Err(rt(format!(
                "not a Parakeet GGUF: general.architecture is {other:?}, expected \"asr\""
            )));
        }
    }
    match text("asr.encoder.q8_layout") {
        None | Some("block_q8_0") => Ok(()),
        Some(layout) => Err(rt(format!(
            "Parakeet GGUF uses Q8_0 layout `{layout}`; only `block_q8_0` is supported"
        ))),
    }
}

/// Tensors read from a GGUF, keyed by name: Q8_0 linears stay as raw blocks,
/// everything else (F16, F32) is f32.
struct GgufTensors {
    dense: std::collections::HashMap<String, Vec<f32>>,
    q8_0: std::collections::HashMap<String, Vec<u8>>,
}

impl GgufTensors {
    fn read(path: &Path, names: &[String]) -> Result<Self> {
        let manifest = inspect_gguf(path)?;
        check_parakeet_gguf(&manifest)?;
        let (mut raw, mut dense) = (Vec::new(), Vec::new());
        for name in names {
            let entry = manifest
                .tensors
                .iter()
                .find(|t| &t.name == name)
                .ok_or_else(|| rt(format!("Parakeet GGUF has no tensor `{name}`")))?;
            if entry.tensor_type == GgmlTensorType::Q8_0 {
                raw.push(name.clone());
            } else {
                dense.push(name.clone());
            }
        }
        Ok(Self {
            dense: load_gguf_tensors_dequantized_f32(path, &dense)?
                .into_iter()
                .map(|t| (t.name, t.values))
                .collect(),
            q8_0: load_gguf_k_quant_tensors_bytes(path, &raw)?
                .into_iter()
                .map(|t| (t.name, t.data))
                .collect(),
        })
    }

    /// A dense tensor as f32. A Q8_0 tensor here is an error: only linears
    /// are kept quantized, so a quantized norm or bias means a mapping bug.
    fn f32(&mut self, name: &str) -> Result<Vec<f32>> {
        self.dense.remove(name).ok_or_else(|| {
            rt(format!(
                "Parakeet GGUF tensor `{name}` is not a dense f32/f16 tensor"
            ))
        })
    }

    /// A linear weight, kept in the storage the file has.
    fn linear(&mut self, name: &str) -> Result<LinearWeight> {
        if let Some(raw) = self.q8_0.remove(name) {
            return Ok(LinearWeight::Q8_0(raw));
        }
        self.f32(name).map(LinearWeight::F32)
    }

    /// Every tensor must be consumed exactly once: a leftover means the
    /// mapping skipped something.
    fn finish(self) -> Result<()> {
        let left: Vec<_> = self.dense.keys().chain(self.q8_0.keys()).collect();
        if left.is_empty() {
            Ok(())
        } else {
            Err(rt(format!(
                "Parakeet GGUF tensors read but not used: {left:?}"
            )))
        }
    }
}

impl ParakeetWeights {
    /// Load a NeMo Parakeet TDT GGUF (`general.architecture = asr`), keeping
    /// Q8_0 linears quantized in memory. Norms, biases, convolutions and the
    /// embedding are loaded as f32. Every tensor is consumed exactly once.
    pub fn from_gguf(path: &Path) -> Result<Self> {
        let block = |i: usize, s: &str| format!("encoder.layers.{i}.{s}");
        let lstm = |l: usize, s: &str| format!("decoder.prediction.dec_rnn.lstm.{s}_l{l}");
        let mut names: Vec<String> = GGUF_SUBSAMPLE_TENSORS
            .iter()
            .map(|s| s.to_string())
            .collect();
        for i in 0..NUM_BLOCKS {
            names.extend(GGUF_BLOCK_TENSORS.iter().map(|s| block(i, s)));
        }
        names.push("decoder.prediction.embed.weight".to_string());
        for l in 0..PRED_LAYERS {
            for (kind, part) in [
                ("ih", "weight"),
                ("hh", "weight"),
                ("ih", "bias"),
                ("hh", "bias"),
            ] {
                names.push(format!("{}.{part}", lstm(l, kind)));
            }
        }
        names.extend(GGUF_JOINT_TENSORS.iter().map(|s| s.to_string()));
        let mut t = GgufTensors::read(path, &names)?;

        let g = GGUF_SUBSAMPLE_TENSORS;
        let subsample = SubsampleWeights {
            conv0_w: t.f32(g[0])?,
            conv0_b: t.f32(g[1])?,
            dw1_w: t.f32(g[2])?,
            dw1_b: t.f32(g[3])?,
            pw1_w: t.f32(g[4])?,
            pw1_b: t.f32(g[5])?,
            dw2_w: t.f32(g[6])?,
            dw2_b: t.f32(g[7])?,
            pw2_w: t.f32(g[8])?,
            pw2_b: t.f32(g[9])?,
            linear_w: t.linear(g[10])?,
            linear_b: t.f32(g[11])?,
        };
        let mut blocks = Vec::with_capacity(NUM_BLOCKS);
        for i in 0..NUM_BLOCKS {
            let b = |k: usize| block(i, GGUF_BLOCK_TENSORS[k]);
            blocks.push(BlockWeights {
                norm_ff1_w: t.f32(&b(0))?,
                norm_ff1_b: t.f32(&b(1))?,
                ff1_l1: t.linear(&b(2))?,
                ff1_l2: t.linear(&b(3))?,
                norm_attn_w: t.f32(&b(4))?,
                norm_attn_b: t.f32(&b(5))?,
                q_proj: t.linear(&b(6))?,
                k_proj: t.linear(&b(7))?,
                v_proj: t.linear(&b(8))?,
                o_proj: t.linear(&b(9))?,
                pos_proj: t.linear(&b(10))?,
                bias_u: t.f32(&b(11))?,
                bias_v: t.f32(&b(12))?,
                norm_conv_w: t.f32(&b(13))?,
                norm_conv_b: t.f32(&b(14))?,
                pw1: t.linear(&b(15))?,
                dw: t.f32(&b(16))?,
                bn_mean: t.f32(&b(17))?,
                bn_var: t.f32(&b(18))?,
                bn_w: t.f32(&b(19))?,
                bn_b: t.f32(&b(20))?,
                pw2: t.linear(&b(21))?,
                norm_ff2_w: t.f32(&b(22))?,
                norm_ff2_b: t.f32(&b(23))?,
                ff2_l1: t.linear(&b(24))?,
                ff2_l2: t.linear(&b(25))?,
                norm_out_w: t.f32(&b(26))?,
                norm_out_b: t.f32(&b(27))?,
            });
        }
        let embedding = t.f32("decoder.prediction.embed.weight")?;
        let mut layers = Vec::with_capacity(PRED_LAYERS);
        for l in 0..PRED_LAYERS {
            layers.push(LstmLayerWeights {
                weight_ih: t.linear(&format!("{}.weight", lstm(l, "ih")))?,
                weight_hh: t.linear(&format!("{}.weight", lstm(l, "hh")))?,
                bias_ih: t.f32(&format!("{}.bias", lstm(l, "ih")))?,
                bias_hh: t.f32(&format!("{}.bias", lstm(l, "hh")))?,
            });
        }
        let j = GGUF_JOINT_TENSORS;
        let joint = JointWeights {
            enc_proj_w: t.linear(j[0])?,
            enc_proj_b: t.f32(j[1])?,
            pred_proj_w: t.linear(j[2])?,
            pred_proj_b: t.f32(j[3])?,
            head_w: t.linear(j[4])?,
            head_b: t.f32(j[5])?,
        };
        t.finish()?;
        Ok(Self {
            subsample,
            blocks,
            prednet: PredNetWeights { embedding, layers },
            joint,
        })
    }
}
/// A loaded Parakeet TDT model.
#[derive(Debug, Clone)]
pub struct ParakeetModel {
    weights: ParakeetWeights,
    shape: EncoderShape,
    config: TdtConfig,
    /// When set, the subsampler and the Conformer stack run here (for example
    /// on a GPU), handing activations over on the device, while the frontend
    /// and decoder keep the caller's backend.
    device_encoder: Option<Arc<DeviceEncoder>>,
    device_subsampler: Option<Arc<DeviceSubsampler>>,
    /// When set as well, the TDT decode runs on the same device, so a window's
    /// encoder output is never read back.
    device_decoder: Option<Arc<DeviceDecoder>>,
}

impl ParakeetModel {
    pub fn new(weights: ParakeetWeights) -> Self {
        Self {
            weights,
            shape: EncoderShape::default(),
            config: TdtConfig::default(),
            device_encoder: None,
            device_subsampler: None,
            device_decoder: None,
        }
    }

    /// Run the subsampler and the encoder stack on `backend`, with their
    /// weights placed there once; the subsampler's output goes to the encoder
    /// without leaving the device. The frontend and decoder still run on the
    /// backend passed to each call.
    pub fn with_device_encoder(mut self, backend: Arc<dyn KernelBackend>) -> Result<Self> {
        self.device_subsampler = Some(Arc::new(DeviceSubsampler::place(
            &self.weights.subsample,
            PARAKEET_MEL_BINS,
            self.shape.d_model,
            backend.clone(),
        )?));
        self.device_encoder = Some(Arc::new(DeviceEncoder::place(
            &self.weights.blocks,
            self.shape,
            backend.clone(),
        )?));
        self.device_decoder = DeviceDecoder::place(
            &self.weights.prednet,
            &self.weights.joint,
            self.config,
            backend,
        )?
        .map(Arc::new);
        Ok(self)
    }

    /// Keep decoding on the host even when the device could run it, to compare
    /// the two loops.
    pub fn without_device_decoder(mut self) -> Self {
        self.device_decoder = None;
        self
    }

    /// The placed decoder, if the device encoder's backend could take one.
    pub fn device_decoder(&self) -> Option<&DeviceDecoder> {
        self.device_decoder.as_deref()
    }

    /// The placed encoder, if [`Self::with_device_encoder`] was used.
    pub fn device_encoder(&self) -> Option<&DeviceEncoder> {
        self.device_encoder.as_deref()
    }

    pub fn from_safetensors(path: &Path) -> Result<Self> {
        Ok(Self::new(ParakeetWeights::from_safetensors(path)?))
    }

    /// Load a NeMo Parakeet TDT GGUF, Q8_0 linears kept quantized; see
    /// [`ParakeetWeights::from_gguf`].
    pub fn from_gguf(path: &Path) -> Result<Self> {
        Ok(Self::new(ParakeetWeights::from_gguf(path)?))
    }

    pub fn weights(&self) -> &ParakeetWeights {
        &self.weights
    }

    /// Encoder hidden states for `audio` (16 kHz mono f32), `[frames][d_model]`.
    ///
    /// **Single-window**: encodes the whole input under full attention. Cost is
    /// quadratic in length, so prefer [`Self::encode_audio_chunked`] for
    /// anything long. Kept public because parity tests need the unchunked path
    /// as the thing chunking is checked against.
    ///
    /// Exposed separately from [`Self::decode_audio`] so the encoder can be
    /// benchmarked and diffed without the decode, and so a caller doing its own
    /// decoding does not pay for the greedy loop.
    pub fn encode_audio(
        &self,
        audio: &[f32],
        kernels: &dyn KernelBackend,
    ) -> Result<(Vec<f32>, usize)> {
        check_single_window(audio)?;
        self.encode_window(audio, kernels)
    }

    /// Encode one window with no length check. The chunked path drives this.
    fn encode_window(
        &self,
        audio: &[f32],
        kernels: &dyn KernelBackend,
    ) -> Result<(Vec<f32>, usize)> {
        let features = parakeet_log_mel_on(audio, kernels)?;
        self.encode_features(&features, kernels)
    }

    /// Subsample and encode already-computed mel features.
    ///
    /// Split out from [`Self::encode_window`] so the chunked path can normalize
    /// once and slice, rather than re-running the frontend per window.
    fn encode_features(
        &self,
        features: &ParakeetFeatures,
        kernels: &dyn KernelBackend,
    ) -> Result<(Vec<f32>, usize)> {
        if let (Some(sub), Some(enc)) = (&self.device_subsampler, &self.device_encoder) {
            let (x, frames) = sub.run(features)?;
            return Ok((enc.encode_device(x, frames)?, frames));
        }
        let subsampled = subsample(
            features,
            &self.weights.subsample,
            self.shape.d_model,
            kernels,
        )?;
        let mut hidden = subsampled.values;
        let frames = subsampled.frames;
        encode(
            &mut hidden,
            frames,
            self.shape,
            &self.weights.blocks,
            kernels,
        )?;
        Ok((hidden, frames))
    }

    /// Encoder hidden states via overlap-and-trim chunking, with **no length
    /// limit**.
    ///
    /// The mel frontend runs **once** over the whole utterance and chunking
    /// slices its normalized output — not the waveform. Per-feature
    /// normalization reduces over every frame of its input, so waveform-level
    /// chunking would give each window its own statistics and perturb every
    /// frame inside it, which no amount of context trimming can undo. See
    /// [`super::chunk`] for the measurement that established this.
    ///
    /// Each window is then encoded with `context_frames` of extra frames on both
    /// sides, which are discarded; the surviving bodies tile the utterance
    /// exactly.
    ///
    /// Returns the same `(hidden, frames)` shape as [`Self::encode_audio`], so
    /// the two are directly diffable — which is exactly how the chunking gate is
    /// written.
    pub fn encode_audio_chunked(
        &self,
        audio: &[f32],
        chunk_frames: usize,
        context_frames: usize,
        kernels: &dyn KernelBackend,
    ) -> Result<(Vec<f32>, usize)> {
        let features = parakeet_log_mel_on(audio, kernels)?;
        let total = subsampled_frames(features.frames);
        let plan = plan_chunks(total, chunk_frames, context_frames)?;
        let d = self.shape.d_model;
        let mut out: Vec<f32> = Vec::with_capacity(total * d);

        for window in &plan {
            let range = window.mel_range(features.frames);
            let slice = features.slice_frames(range.clone());
            let (hidden, produced) = self.encode_features(&slice, kernels)?;
            let keep = window.keep_range();
            // The closed-form frame count and what the encoder actually emits
            // for a slice must agree. If they ever do not, stitching would
            // silently shift the time axis from here on — so fail loudly.
            if keep.end > produced {
                return Err(rt(format!(
                    "chunk [{}, {}) needed local frames {keep:?} but the encoder \
                     produced only {produced} from {} mel frames — the frame \
                     arithmetic and the encoder disagree",
                    window.ctx_start,
                    window.ctx_end,
                    range.len()
                )));
            }
            out.extend_from_slice(&hidden[keep.start * d..keep.end * d]);
        }

        let frames = out.len() / d;
        if frames != total {
            return Err(rt(format!("stitched {frames} frames but planned {total}")));
        }
        Ok((out, frames))
    }

    /// Greedy TDT decode of `audio`, returning token ids and frame indices.
    ///
    /// Single-window; see [`Self::encode_audio`] for the length limit.
    pub fn decode_audio(&self, audio: &[f32], kernels: &dyn KernelBackend) -> Result<TdtDecode> {
        if let (Some(sub), Some(enc), Some(dec)) = (
            &self.device_subsampler,
            &self.device_encoder,
            &self.device_decoder,
        ) {
            check_single_window(audio)?;
            let features = parakeet_log_mel_on(audio, kernels)?;
            let (x, frames) = sub.run(&features)?;
            let hidden = enc.encode_resident(x, frames)?;
            return dec.decode(&hidden, frames);
        }
        let (hidden, frames) = self.encode_audio(audio, kernels)?;
        self.decode_hidden(&hidden, frames, kernels)
    }

    /// Chunked encode followed by **one** greedy decode over the stitched
    /// output, with no length limit.
    ///
    /// The decode deliberately is not chunked. Running it per window would reset
    /// the prediction network's recurrent state at every seam; a single pass
    /// over the stitched encoder output keeps that state continuous, which is
    /// why this can be token-identical to the unchunked path.
    pub fn decode_audio_chunked(
        &self,
        audio: &[f32],
        chunk_frames: usize,
        context_frames: usize,
        kernels: &dyn KernelBackend,
    ) -> Result<TdtDecode> {
        let (hidden, frames) =
            self.encode_audio_chunked(audio, chunk_frames, context_frames, kernels)?;
        self.decode_hidden(&hidden, frames, kernels)
    }

    /// Greedy decode over encoder hidden states the caller already has.
    pub fn decode_hidden(
        &self,
        hidden: &[f32],
        frames: usize,
        kernels: &dyn KernelBackend,
    ) -> Result<TdtDecode> {
        greedy_decode(
            hidden,
            frames,
            &self.weights.prednet,
            &self.weights.joint,
            self.config,
            kernels,
        )
    }
}

/// The single-window paths use full attention with no KV cache, so their cost
/// grows quadratically; past the limit, callers must chunk.
fn check_single_window(audio: &[f32]) -> Result<()> {
    let max_samples = MAX_AUDIO_SECONDS * PARAKEET_SAMPLE_RATE_HZ as usize;
    if audio.len() > max_samples {
        return Err(rt(format!(
            "audio is {:.1}s, over the {MAX_AUDIO_SECONDS}s single-window \
             limit. This encoder uses full self-attention with no KV cache, \
             so cost grows quadratically; use encode_audio_chunked or \
             decode_audio_chunked instead.",
            audio.len() as f32 / PARAKEET_SAMPLE_RATE_HZ as f32
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ocelotl_loader::{GgufManifest, GgufMetadataEntry, GgufMetadataValue};

    fn manifest(pairs: &[(&str, &str)]) -> GgufManifest {
        GgufManifest {
            version: 3,
            metadata: pairs
                .iter()
                .map(|(k, v)| GgufMetadataEntry {
                    key: (*k).to_string(),
                    value: GgufMetadataValue::String((*v).to_string()),
                })
                .collect(),
            tensors: Vec::new(),
            alignment: 32,
            data_start: 0,
            file_len: 0,
        }
    }

    #[test]
    fn accepts_an_asr_gguf_with_the_standard_q8_0_layout() {
        let m = manifest(&[
            ("general.architecture", "asr"),
            ("asr.encoder.q8_layout", "block_q8_0"),
        ]);
        assert!(check_parakeet_gguf(&m).is_ok());
        assert!(check_parakeet_gguf(&manifest(&[("general.architecture", "asr")])).is_ok());
    }

    #[test]
    fn rejects_another_architecture_or_a_missing_one() {
        assert!(check_parakeet_gguf(&manifest(&[("general.architecture", "llama")])).is_err());
        assert!(check_parakeet_gguf(&manifest(&[])).is_err());
    }

    #[test]
    fn rejects_a_q8_layout_the_kernels_do_not_read() {
        let m = manifest(&[
            ("general.architecture", "asr"),
            ("asr.encoder.q8_layout", "interleaved"),
        ]);
        let err = check_parakeet_gguf(&m).unwrap_err().to_string();
        assert!(err.contains("interleaved"), "{err}");
    }
}
