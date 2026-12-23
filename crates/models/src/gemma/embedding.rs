//! Gemma-3 text embedders: one pass over the sequence, one L2-normalized vector.
//!
//! | | EmbeddingGemma-300M | Harrier-OSS-v1-270m |
//! |---|---|---|
//! | GGUF architecture | `gemma-embedding` | `gemma3` |
//! | attention | bidirectional | **causal** |
//! | pooled from | every token, averaged | **the last token (EOS)** |
//! | sliding-window layers | 5 of every 6 | **none**: every layer is global |
//! | layers, width, FFN | 24, 768, 1152 | 18, 640, 2048 |
//! | query prefix | `task: search result \| query: ` | `Instruct: ...\nQuery: ` |
//!
//! **The trap in the third row.** Harrier's GGUF still carries
//! `rope.freq_base_swa = 10000`, left over from Gemma 3, with no
//! `sliding_window` key. Its layers are all global, so all of them rotate at
//! `rope.freq_base`; picking the base by layer index alone runs cleanly and
//! returns wrong vectors.
//!
//! The rest of this page describes EmbeddingGemma, the first of the two. It reuses ocelotl's Gemma kernels (RMSNorm, RoPE, gated-tanh-GELU MLP) with
//! **bidirectional** (non-causal) attention plus a mean-pool tail. Unlike the
//! generative [`super::gemma4`] path there is no KV cache, no incremental
//! decode, no sampling — a single forward pass over the whole sequence.
//!
//! Spec (from `llama.cpp` `src/models/gemma-embedding.cpp` + the target GGUF):
//! - 24 layers, n_embd 768, FFN 1152, 3 Q heads / 1 KV head (GQA), head_dim 256.
//! - Per layer: `attn_norm → q/k/v proj → QK-norm (per-head, no V-norm) →
//!   RoPE(NEOX) → bidirectional attention (Q pre-scaled 1/√256) → O-proj →
//!   post_attention_norm → +residual → ffn_norm → gated-tanh-GELU →
//!   post_ffw_norm → +residual`. Then `output_norm → mean-pool → L2`.
//! - **Dual RoPE base**: global layers (il % 6 == 5) use `rope.freq_base` (1e6);
//!   the sliding-window layers fall back to the hardcoded `10000.0`.
//! - Mean pooling includes BOS and EOS. L2 normalization is applied here
//!   (llama.cpp does it as a post-graph CLI convention).
//!
//! NOTE (first cut): attention is fully bidirectional for every layer. This is
//! exact for sequences up to `sliding_window` tokens (≈256); windowed
//! bidirectional attention for longer inputs is a follow-up (see `is_global_layer`).

use std::collections::BTreeMap;
use std::sync::Arc;

use ocelotl_core::{OcelotlError, Result, RuntimeError, TokenId};
use ocelotl_kernels::KernelBackend;
use ocelotl_kernels::attention::{
    scaled_dot_product_attention_bidirectional_with_scale, scaled_dot_product_attention_with_scale,
};
use ocelotl_kernels::mlp::gelu_tanh_inplace;
use ocelotl_kernels::rmsnorm::rmsnorm;
use ocelotl_kernels::rope::rope_apply_inplace;
use ocelotl_loader::{
    GgufManifest, GgufMetadataValue, LoadedTensor, inspect_gguf, load_gguf_tensors_f32,
};

use crate::cpu_embedding_backend;
use crate::embedding::{Pooling, is_causal};

fn rt<S: Into<String>>(message: S) -> OcelotlError {
    OcelotlError::Runtime(RuntimeError {
        message: message.into(),
    })
}

/// The architectures this module runs, by `general.architecture`.
const ARCHITECTURES: [&str; 2] = ["gemma-embedding", "gemma3"];

/// Config of a Gemma-3 embedder, parsed from the GGUF.
#[derive(Debug, Clone)]
pub struct EmbeddingGemmaConfig {
    pub context_length: usize,
    pub block_count: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    /// `None` when every layer attends to the whole sequence.
    pub sliding_window: Option<usize>,
    pub causal: bool,
    pub pooling: Pooling,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32,
    /// SWA layers use this; the GGUF omits a `_swa` key so it defaults to 10000.
    pub rope_freq_base_swa: f32,
}

impl EmbeddingGemmaConfig {
    /// With a sliding window, every 6th layer is global (il % 6 == 5 →
    /// {5,11,17,23}) and the rest are windowed. Without one, all are global.
    fn is_global_layer(&self, il: usize) -> bool {
        self.sliding_window.is_none() || il % 6 == 5
    }

    fn rope_base(&self, il: usize) -> f32 {
        if self.is_global_layer(il) {
            self.rope_freq_base
        } else {
            self.rope_freq_base_swa
        }
    }

    /// The window is not applied, so a causal model that has one is exact only
    /// while the sequence fits inside it. No such model exists yet; refuse it
    /// rather than return a vector that is quietly wrong.
    fn check_sequence(&self, tokens: &[TokenId]) -> Result<()> {
        self.pooling.check(tokens)?;
        let seq = tokens.len();
        match self.sliding_window {
            Some(w) if self.causal && seq > w => Err(rt(format!(
                "causal sliding-window attention is not implemented: {seq} tokens, window {w}"
            ))),
            _ => Ok(()),
        }
    }
}

fn md_u32(m: &GgufManifest, key: &str) -> Result<usize> {
    match m.metadata_value(key) {
        Some(GgufMetadataValue::U32(v)) => Ok(*v as usize),
        Some(GgufMetadataValue::U64(v)) => Ok(*v as usize),
        Some(GgufMetadataValue::I32(v)) if *v >= 0 => Ok(*v as usize),
        _ => Err(rt(format!("EmbeddingGemma GGUF missing u32 key `{key}`"))),
    }
}

fn md_f32(m: &GgufManifest, key: &str) -> Result<f32> {
    match m.metadata_value(key) {
        Some(GgufMetadataValue::F32(v)) => Ok(*v),
        _ => Err(rt(format!("EmbeddingGemma GGUF missing f32 key `{key}`"))),
    }
}

impl EmbeddingGemmaConfig {
    pub fn from_manifest(m: &GgufManifest) -> Result<Self> {
        let arch = match m.metadata_value("general.architecture") {
            Some(GgufMetadataValue::String(a)) if ARCHITECTURES.contains(&a.as_str()) => a.clone(),
            other => {
                return Err(rt(format!(
                    "Gemma-3 embedder GGUF architecture must be one of {ARCHITECTURES:?}, not {other:?}"
                )));
            }
        };
        let u = |key: &str| md_u32(m, &format!("{arch}.{key}"));
        let f = |key: &str| md_f32(m, &format!("{arch}.{key}"));
        let window_key = format!("{arch}.attention.sliding_window");
        Ok(Self {
            context_length: u("context_length")?,
            block_count: u("block_count")?,
            embedding_length: u("embedding_length")?,
            feed_forward_length: u("feed_forward_length")?,
            head_count: u("attention.head_count")?,
            head_count_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            sliding_window: match m.metadata_value(&window_key) {
                None => None,
                Some(_) => Some(md_u32(m, &window_key)?).filter(|w| *w > 0),
            },
            // The `gemma-embedding` architecture IS the bidirectional one, and
            // its files carry no `causal` key to say so.
            causal: arch != "gemma-embedding" && is_causal(m, &arch)?,
            pooling: Pooling::from_manifest(m, &arch)?,
            rms_norm_eps: f("attention.layer_norm_rms_epsilon")?,
            rope_freq_base: f("rope.freq_base")?,
            rope_freq_base_swa: 10_000.0,
        })
    }
}

struct Layer {
    attn_norm: Vec<f32>,
    attn_q: Vec<f32>,
    attn_k: Vec<f32>,
    attn_v: Vec<f32>,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    attn_output: Vec<f32>,
    post_attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_down: Vec<f32>,
    post_ffw_norm: Vec<f32>,
}

/// Harrier-OSS-v1-270m: the same Gemma-3 block, run causally and pooled from the
/// last token. The GGUF says which; see the module docs.
pub type Harrier270mModel = EmbeddingGemmaModel;

/// A loaded Gemma-3 embedder. `embed` runs the model, pools and L2-normalizes.
pub struct EmbeddingGemmaModel {
    config: EmbeddingGemmaConfig,
    token_embd: Vec<f32>,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
    kernels: Arc<dyn KernelBackend>,
}

fn take(map: &mut BTreeMap<String, LoadedTensor>, name: &str) -> Result<Vec<f32>> {
    map.remove(name)
        .map(|t| t.values)
        .ok_or_else(|| rt(format!("EmbeddingGemma GGUF missing tensor `{name}`")))
}

/// Take a 2D linear weight in the raw GGUF `[out_features][in_features]` layout,
/// validating its length. This is exactly the layout `linear_out_by_in` (and
/// its AVX2 microkernel) consume — `out[o] = Σ_i x[i]·W[o,i]` — so no transpose
/// is needed (unlike the `matmul` path, which wants `[in][out]`).
fn take_linear(
    map: &mut BTreeMap<String, LoadedTensor>,
    name: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<f32>> {
    let raw = take(map, name)?;
    if raw.len() != out_dim * in_dim {
        return Err(rt(format!(
            "EmbeddingGemma tensor `{name}` len {} != out*in = {out_dim}*{in_dim}",
            raw.len()
        )));
    }
    Ok(raw)
}

impl EmbeddingGemmaModel {
    /// Load a dense GGUF (F32, F16 or BF16).
    pub fn load_from_gguf(path: &std::path::Path) -> Result<Self> {
        let manifest = inspect_gguf(path)?;
        let config = EmbeddingGemmaConfig::from_manifest(&manifest)?;

        // Collect every tensor name we need, load them all as F32.
        let mut names: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
        for il in 0..config.block_count {
            for suffix in [
                "attn_norm",
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_q_norm",
                "attn_k_norm",
                "attn_output",
                "post_attention_norm",
                "ffn_norm",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
                "post_ffw_norm",
            ] {
                names.push(format!("blk.{il}.{suffix}.weight"));
            }
        }
        let loaded = load_gguf_tensors_f32(path, &names)?;
        let mut map: BTreeMap<String, LoadedTensor> =
            loaded.into_iter().map(|t| (t.name.clone(), t)).collect();

        let token_embd = take(&mut map, "token_embd.weight")?;
        let output_norm = take(&mut map, "output_norm.weight")?;
        // Dimensions for the raw [out][in] linear layouts.
        let h = config.embedding_length;
        let hd = config.head_dim;
        let q_dim = config.head_count * hd;
        let kv_dim = config.head_count_kv * hd;
        let f = config.feed_forward_length;
        let mut layers = Vec::with_capacity(config.block_count);
        for il in 0..config.block_count {
            let g = |s: &str| format!("blk.{il}.{s}.weight");
            // 1D norms load raw; 2D linears transpose GGUF [out][in] → [in][out].
            layers.push(Layer {
                attn_norm: take(&mut map, &g("attn_norm"))?,
                attn_q: take_linear(&mut map, &g("attn_q"), q_dim, h)?,
                attn_k: take_linear(&mut map, &g("attn_k"), kv_dim, h)?,
                attn_v: take_linear(&mut map, &g("attn_v"), kv_dim, h)?,
                attn_q_norm: take(&mut map, &g("attn_q_norm"))?,
                attn_k_norm: take(&mut map, &g("attn_k_norm"))?,
                attn_output: take_linear(&mut map, &g("attn_output"), h, q_dim)?,
                post_attention_norm: take(&mut map, &g("post_attention_norm"))?,
                ffn_norm: take(&mut map, &g("ffn_norm"))?,
                ffn_gate: take_linear(&mut map, &g("ffn_gate"), f, h)?,
                ffn_up: take_linear(&mut map, &g("ffn_up"), f, h)?,
                ffn_down: take_linear(&mut map, &g("ffn_down"), h, f)?,
                post_ffw_norm: take(&mut map, &g("post_ffw_norm"))?,
            });
        }

        Ok(Self {
            config,
            token_embd,
            output_norm,
            layers,
            kernels: cpu_embedding_backend(),
        })
    }

    pub fn config(&self) -> &EmbeddingGemmaConfig {
        &self.config
    }

    /// Run the model over `tokens` and return the pooled, L2-normalized embedding.
    ///
    /// `tokens` must already include BOS/EOS and any task prefix. With last-token
    /// pooling the EOS is not a detail: it is the token the vector is read from.
    pub fn embed(&self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let seq = tokens.len();
        cfg.check_sequence(tokens)?;
        let h = cfg.embedding_length;
        let hd = cfg.head_dim;
        let nq = cfg.head_count;
        let nkv = cfg.head_count_kv;
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let f = cfg.feed_forward_length;
        let eps = cfg.rms_norm_eps;
        let attn_scale = 1.0_f32 / (hd as f32).sqrt();

        // Token embedding + Gemma sqrt(n_embd) scaling.
        let mut hidden = vec![0.0_f32; seq * h];
        for (pos, tok) in tokens.iter().enumerate() {
            let src = (tok.0 as usize) * h;
            if src + h > self.token_embd.len() {
                return Err(rt(format!("token id {} out of vocab range", tok.0)));
            }
            hidden[pos * h..pos * h + h].copy_from_slice(&self.token_embd[src..src + h]);
        }
        let embed_scale = (h as f32).sqrt();
        for x in &mut hidden {
            *x *= embed_scale;
        }

        // Reused scratch buffers.
        let mut norm = vec![0.0_f32; seq * h];
        let mut q = vec![0.0_f32; seq * q_dim];
        let mut k = vec![0.0_f32; seq * kv_dim];
        let mut v = vec![0.0_f32; seq * kv_dim];
        let mut qn = vec![0.0_f32; seq * q_dim];
        let mut kn = vec![0.0_f32; seq * kv_dim];
        let mut attn = vec![0.0_f32; seq * q_dim];
        let mut o = vec![0.0_f32; seq * h];
        let mut post = vec![0.0_f32; seq * h];
        let mut ffn_in = vec![0.0_f32; seq * h];
        let mut gate_buf = vec![0.0_f32; seq * f];
        let mut up_buf = vec![0.0_f32; seq * f];
        let mut mlp_out = vec![0.0_f32; seq * h];

        for (il, layer) in self.layers.iter().enumerate() {
            let theta = cfg.rope_base(il);

            // --- attention sublayer ---
            // Projections use `linear_out_by_in` on the raw GGUF [out][in]
            // weights so the AVX2 microkernel (contiguous dot products) applies.
            rmsnorm(&hidden, seq, h, &layer.attn_norm, eps, &mut norm)?;
            let kern = self.kernels.as_ref();
            kern.linear_out_by_in(&norm, seq, h, &layer.attn_q, q_dim, None, &mut q)?;
            kern.linear_out_by_in(&norm, seq, h, &layer.attn_k, kv_dim, None, &mut k)?;
            kern.linear_out_by_in(&norm, seq, h, &layer.attn_v, kv_dim, None, &mut v)?;
            // QK-norm: per-head RMSNorm over head_dim, weight shared across heads.
            rmsnorm(&q, seq * nq, hd, &layer.attn_q_norm, eps, &mut qn)?;
            rmsnorm(&k, seq * nkv, hd, &layer.attn_k_norm, eps, &mut kn)?;
            // RoPE (NEOX) per (position, head).
            for pos in 0..seq {
                for head in 0..nq {
                    let base = pos * q_dim + head * hd;
                    rope_apply_inplace(&mut qn[base..base + hd], hd, pos, theta)?;
                }
                for head in 0..nkv {
                    let base = pos * kv_dim + head * hd;
                    rope_apply_inplace(&mut kn[base..base + hd], hd, pos, theta)?;
                }
            }
            // Q pre-scaled via explicit scale.
            let attend = if cfg.causal {
                scaled_dot_product_attention_with_scale
            } else {
                scaled_dot_product_attention_bidirectional_with_scale
            };
            attend(&qn, &kn, &v, seq, nq, nkv, hd, attn_scale, &mut attn)?;
            kern.linear_out_by_in(&attn, seq, q_dim, &layer.attn_output, h, None, &mut o)?;
            rmsnorm(&o, seq, h, &layer.post_attention_norm, eps, &mut post)?;
            for i in 0..seq * h {
                hidden[i] += post[i];
            }

            // --- FFN sublayer (gated-tanh-GELU, [out][in] projections) ---
            rmsnorm(&hidden, seq, h, &layer.ffn_norm, eps, &mut ffn_in)?;
            kern.linear_out_by_in(&ffn_in, seq, h, &layer.ffn_gate, f, None, &mut gate_buf)?;
            kern.linear_out_by_in(&ffn_in, seq, h, &layer.ffn_up, f, None, &mut up_buf)?;
            gelu_tanh_inplace(&mut gate_buf);
            for (g, u) in gate_buf.iter_mut().zip(up_buf.iter()) {
                *g *= *u;
            }
            kern.linear_out_by_in(&gate_buf, seq, f, &layer.ffn_down, h, None, &mut mlp_out)?;
            rmsnorm(&mlp_out, seq, h, &layer.post_ffw_norm, eps, &mut post)?;
            for i in 0..seq * h {
                hidden[i] += post[i];
            }
        }

        // Final norm over the rows the pooling reads → pool → L2.
        let from = cfg.pooling.first_row(seq);
        let (rows, out) = (seq - from, &mut norm[from * h..]);
        rmsnorm(&hidden[from * h..], rows, h, &self.output_norm, eps, out)?;
        cfg.pooling.finish(out, h)
    }
}

// ---------------------------------------------------------------------------
// Device-resident (GPU) forward. Uploads all weights once, chains every layer
// on-device via the `_d` kernels (rmsnorm/linear/rope/GQA-expand/encoder-attn/
// gelu/mul/add), and only reads back the final pre-pool hidden state. Mean-pool
// and L2 stay on host (a single small vector). This is the batched-friendly
// path the design note argued for: the encoder is a stack of GEMMs.
// ---------------------------------------------------------------------------
#[cfg(feature = "_gpu")]
mod gpu {
    use super::*;
    use crate::embedding::rope_tables;
    use ocelotl_kernels::cubecl_backend::CausalAttentionShape;
    use ocelotl_kernels::{CubeClKernelBackend, DeviceTensor, KernelBackend};

    struct GpuLayer {
        attn_norm: DeviceTensor,
        attn_q: DeviceTensor,
        attn_k: DeviceTensor,
        attn_v: DeviceTensor,
        attn_q_norm: DeviceTensor,
        attn_k_norm: DeviceTensor,
        attn_output: DeviceTensor,
        post_attention_norm: DeviceTensor,
        ffn_norm: DeviceTensor,
        ffn_gate: DeviceTensor,
        ffn_up: DeviceTensor,
        ffn_down: DeviceTensor,
        post_ffw_norm: DeviceTensor,
    }

    /// EmbeddingGemma with all weights resident on the GPU.
    pub struct EmbeddingGemmaGpu {
        config: EmbeddingGemmaConfig,
        backend: CubeClKernelBackend,
        token_embd: Vec<f32>,
        output_norm: DeviceTensor,
        layers: Vec<GpuLayer>,
    }

    impl EmbeddingGemmaGpu {
        /// Load the GGUF on CPU, then upload every weight to GPU ordinal 0.
        pub fn load_from_gguf(path: &std::path::Path) -> Result<Self> {
            let cpu = EmbeddingGemmaModel::load_from_gguf(path)?;
            let backend = CubeClKernelBackend::new_gpu(0);
            let up = |v: &[f32]| backend.upload(v);
            let output_norm = up(&cpu.output_norm)?;
            let mut layers = Vec::with_capacity(cpu.layers.len());
            for l in &cpu.layers {
                layers.push(GpuLayer {
                    attn_norm: up(&l.attn_norm)?,
                    attn_q: up(&l.attn_q)?,
                    attn_k: up(&l.attn_k)?,
                    attn_v: up(&l.attn_v)?,
                    attn_q_norm: up(&l.attn_q_norm)?,
                    attn_k_norm: up(&l.attn_k_norm)?,
                    attn_output: up(&l.attn_output)?,
                    post_attention_norm: up(&l.post_attention_norm)?,
                    ffn_norm: up(&l.ffn_norm)?,
                    ffn_gate: up(&l.ffn_gate)?,
                    ffn_up: up(&l.ffn_up)?,
                    ffn_down: up(&l.ffn_down)?,
                    post_ffw_norm: up(&l.post_ffw_norm)?,
                });
            }
            Ok(Self {
                config: cpu.config,
                backend,
                token_embd: cpu.token_embd,
                output_norm,
                layers,
            })
        }

        pub fn config(&self) -> &EmbeddingGemmaConfig {
            &self.config
        }

        /// Device-resident encoder forward → mean-pooled, L2-normalized vector.
        pub fn embed(&self, tokens: &[TokenId]) -> Result<Vec<f32>> {
            let cfg = &self.config;
            let seq = tokens.len();
            cfg.check_sequence(tokens)?;
            let h = cfg.embedding_length;
            let hd = cfg.head_dim;
            let nq = cfg.head_count;
            let nkv = cfg.head_count_kv;
            let q_dim = nq * hd;
            let kv_dim = nkv * hd;
            let f = cfg.feed_forward_length;
            let eps = cfg.rms_norm_eps;
            let scale = 1.0_f32 / (hd as f32).sqrt();
            let b = &self.backend;

            // Token gather + Gemma √h scale on host, then upload.
            let mut hidden_host = vec![0.0_f32; seq * h];
            for (pos, tok) in tokens.iter().enumerate() {
                let src = (tok.0 as usize) * h;
                if src + h > self.token_embd.len() {
                    return Err(rt(format!("token id {} out of vocab range", tok.0)));
                }
                hidden_host[pos * h..pos * h + h].copy_from_slice(&self.token_embd[src..src + h]);
            }
            let embed_scale = (h as f32).sqrt();
            for x in &mut hidden_host {
                *x *= embed_scale;
            }
            let hidden = b.upload(&hidden_host)?;

            // Dual-base RoPE tables (global vs sliding-window layers).
            let (cg, sg) = rope_tables(hd, seq, cfg.rope_freq_base);
            let (cs, ss) = rope_tables(hd, seq, cfg.rope_freq_base_swa);
            let (cg, sg) = (b.upload(&cg)?, b.upload(&sg)?);
            let (cs, ss) = (b.upload(&cs)?, b.upload(&ss)?);

            // Reusable device scratch.
            let norm = b.alloc(seq * h)?;
            let q = b.alloc(seq * q_dim)?;
            let k = b.alloc(seq * kv_dim)?;
            let v = b.alloc(seq * kv_dim)?;
            let qn = b.alloc(seq * q_dim)?;
            let kn = b.alloc(seq * kv_dim)?;
            let kn_exp = b.alloc(seq * q_dim)?;
            let v_exp = b.alloc(seq * q_dim)?;
            let attn = b.alloc(seq * q_dim)?;
            let o = b.alloc(seq * h)?;
            let post = b.alloc(seq * h)?;
            let ffn_in = b.alloc(seq * h)?;
            let gate = b.alloc(seq * f)?;
            let up = b.alloc(seq * f)?;
            let mlp_out = b.alloc(seq * h)?;

            for (il, layer) in self.layers.iter().enumerate() {
                let (cos_d, sin_d) = if cfg.is_global_layer(il) {
                    (&cg, &sg)
                } else {
                    (&cs, &ss)
                };
                // Attention.
                b.rmsnorm_d(&hidden, seq, h, &layer.attn_norm, eps, &norm)?;
                b.linear_d(&norm, seq, h, &layer.attn_q, q_dim, None, &q)?;
                b.linear_d(&norm, seq, h, &layer.attn_k, kv_dim, None, &k)?;
                b.linear_d(&norm, seq, h, &layer.attn_v, kv_dim, None, &v)?;
                b.rmsnorm_d(&q, seq * nq, hd, &layer.attn_q_norm, eps, &qn)?;
                b.rmsnorm_d(&k, seq * nkv, hd, &layer.attn_k_norm, eps, &kn)?;
                b.rope_tables_d(&qn, cos_d, sin_d, hd, nq)?;
                b.rope_tables_d(&kn, cos_d, sin_d, hd, nkv)?;
                if cfg.causal {
                    let shape = CausalAttentionShape {
                        rows: seq,
                        q_heads: nq,
                        kv_heads: nkv,
                        head_dim: hd,
                        window: None,
                        scale,
                    };
                    b.attention_causal_d(&qn, &kn, &v, shape, &attn)?;
                } else {
                    b.expand_kv_heads_d(&kn, &kn_exp, hd, nq, nkv)?;
                    b.expand_kv_heads_d(&v, &v_exp, hd, nq, nkv)?;
                    b.attention_encoder_d(&qn, &kn_exp, &v_exp, seq, nq, hd, scale, &attn)?;
                }
                b.linear_d(&attn, seq, q_dim, &layer.attn_output, h, None, &o)?;
                b.rmsnorm_d(&o, seq, h, &layer.post_attention_norm, eps, &post)?;
                b.add_inplace_d(&hidden, &post)?;
                // FFN (gated-tanh-GELU).
                b.rmsnorm_d(&hidden, seq, h, &layer.ffn_norm, eps, &ffn_in)?;
                b.linear_d(&ffn_in, seq, h, &layer.ffn_gate, f, None, &gate)?;
                b.linear_d(&ffn_in, seq, h, &layer.ffn_up, f, None, &up)?;
                b.gelu_inplace_d(&gate)?;
                b.mul_inplace_d(&gate, &up)?;
                b.linear_d(&gate, seq, f, &layer.ffn_down, h, None, &mlp_out)?;
                b.rmsnorm_d(&mlp_out, seq, h, &layer.post_ffw_norm, eps, &post)?;
                b.add_inplace_d(&hidden, &post)?;
            }

            b.rmsnorm_d(&hidden, seq, h, &self.output_norm, eps, &norm)?;
            let normed = norm.to_host_owned()?;
            cfg.pooling
                .finish(&normed[cfg.pooling.first_row(seq) * h..], h)
        }

        /// Batched device-resident forward over `batch` **equal-length**
        /// sequences (bucket by length at the caller). The linears, norms,
        /// RoPE, and activations run over all `batch*seq_len` rows in one launch
        /// each; attention is block-diagonal (`attention_encoder_batched_d`).
        /// This amortizes the ~14-launches-per-layer fixed cost over the whole
        /// batch — the point of GPU batching. Returns one embedding per input.
        pub fn embed_batch(&self, batch: &[&[TokenId]]) -> Result<Vec<Vec<f32>>> {
            let cfg = &self.config;
            let bs = batch.len();
            if bs == 0 {
                return Ok(Vec::new());
            }
            let seq = batch[0].len();
            if seq == 0 || batch.iter().any(|s| s.len() != seq) {
                return Err(rt("embed_batch requires non-empty equal-length sequences"));
            }
            // The batched attention kernel is bidirectional. Until there is a causal
            // one, a causal model runs its sequences one at a time.
            if cfg.causal {
                return batch.iter().map(|s| self.embed(s)).collect();
            }
            let h = cfg.embedding_length;
            let hd = cfg.head_dim;
            let nq = cfg.head_count;
            let nkv = cfg.head_count_kv;
            let q_dim = nq * hd;
            let kv_dim = nkv * hd;
            let f = cfg.feed_forward_length;
            let eps = cfg.rms_norm_eps;
            let scale = 1.0_f32 / (hd as f32).sqrt();
            let rows = bs * seq;
            let b = &self.backend;

            // Gather + Gemma √h scale for every sequence, concatenated.
            let mut hidden_host = vec![0.0_f32; rows * h];
            for (bi, toks) in batch.iter().enumerate() {
                for (pos, tok) in toks.iter().enumerate() {
                    let src = (tok.0 as usize) * h;
                    if src + h > self.token_embd.len() {
                        return Err(rt(format!("token id {} out of vocab range", tok.0)));
                    }
                    let dst = (bi * seq + pos) * h;
                    hidden_host[dst..dst + h].copy_from_slice(&self.token_embd[src..src + h]);
                }
            }
            let embed_scale = (h as f32).sqrt();
            for x in &mut hidden_host {
                *x *= embed_scale;
            }
            let hidden = b.upload(&hidden_host)?;

            // Periodic RoPE tables: position for global token g is g % seq.
            let (cg, sg) = rope_tables_periodic(hd, seq, bs, cfg.rope_freq_base);
            let (cs, ss) = rope_tables_periodic(hd, seq, bs, cfg.rope_freq_base_swa);
            let (cg, sg) = (b.upload(&cg)?, b.upload(&sg)?);
            let (cs, ss) = (b.upload(&cs)?, b.upload(&ss)?);

            let norm = b.alloc(rows * h)?;
            let q = b.alloc(rows * q_dim)?;
            let k = b.alloc(rows * kv_dim)?;
            let v = b.alloc(rows * kv_dim)?;
            let qn = b.alloc(rows * q_dim)?;
            let kn = b.alloc(rows * kv_dim)?;
            let kn_exp = b.alloc(rows * q_dim)?;
            let v_exp = b.alloc(rows * q_dim)?;
            let attn = b.alloc(rows * q_dim)?;
            let o = b.alloc(rows * h)?;
            let post = b.alloc(rows * h)?;
            let ffn_in = b.alloc(rows * h)?;
            let gate = b.alloc(rows * f)?;
            let up = b.alloc(rows * f)?;
            let mlp_out = b.alloc(rows * h)?;

            for (il, layer) in self.layers.iter().enumerate() {
                let (cos_d, sin_d) = if cfg.is_global_layer(il) {
                    (&cg, &sg)
                } else {
                    (&cs, &ss)
                };
                b.rmsnorm_d(&hidden, rows, h, &layer.attn_norm, eps, &norm)?;
                b.linear_d(&norm, rows, h, &layer.attn_q, q_dim, None, &q)?;
                b.linear_d(&norm, rows, h, &layer.attn_k, kv_dim, None, &k)?;
                b.linear_d(&norm, rows, h, &layer.attn_v, kv_dim, None, &v)?;
                b.rmsnorm_d(&q, rows * nq, hd, &layer.attn_q_norm, eps, &qn)?;
                b.rmsnorm_d(&k, rows * nkv, hd, &layer.attn_k_norm, eps, &kn)?;
                b.rope_tables_d(&qn, cos_d, sin_d, hd, nq)?;
                b.rope_tables_d(&kn, cos_d, sin_d, hd, nkv)?;
                b.expand_kv_heads_d(&kn, &kn_exp, hd, nq, nkv)?;
                b.expand_kv_heads_d(&v, &v_exp, hd, nq, nkv)?;
                b.attention_encoder_batched_d(&qn, &kn_exp, &v_exp, bs, seq, nq, hd, scale, &attn)?;
                b.linear_d(&attn, rows, q_dim, &layer.attn_output, h, None, &o)?;
                b.rmsnorm_d(&o, rows, h, &layer.post_attention_norm, eps, &post)?;
                b.add_inplace_d(&hidden, &post)?;
                b.rmsnorm_d(&hidden, rows, h, &layer.ffn_norm, eps, &ffn_in)?;
                b.linear_d(&ffn_in, rows, h, &layer.ffn_gate, f, None, &gate)?;
                b.linear_d(&ffn_in, rows, h, &layer.ffn_up, f, None, &up)?;
                b.gelu_inplace_d(&gate)?;
                b.mul_inplace_d(&gate, &up)?;
                b.linear_d(&gate, rows, f, &layer.ffn_down, h, None, &mlp_out)?;
                b.rmsnorm_d(&mlp_out, rows, h, &layer.post_ffw_norm, eps, &post)?;
                b.add_inplace_d(&hidden, &post)?;
            }

            b.rmsnorm_d(&hidden, rows, h, &self.output_norm, eps, &norm)?;
            let normed = norm.to_host_owned()?;
            // Per-sequence mean-pool + L2.
            let mut out = Vec::with_capacity(bs);
            for bi in 0..bs {
                let block = &normed[bi * seq * h..(bi + 1) * seq * h];
                out.push(
                    cfg.pooling
                        .finish(&block[cfg.pooling.first_row(seq) * h..], h)?,
                );
            }
            Ok(out)
        }
    }

    /// Periodic NEOX cos/sin tables `[batch*seq_len * head_dim/2]` where the
    /// per-position angle for global token `g` uses position `g % seq_len` —
    /// so `rope_tables_d` (which indexes by global token row) applies the right
    /// per-sequence rotation across a stacked batch with no kernel change.
    fn rope_tables_periodic(
        head_dim: usize,
        seq_len: usize,
        batch: usize,
        theta: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let half = head_dim / 2;
        let mut cos = Vec::with_capacity(batch * seq_len * half);
        let mut sin = Vec::with_capacity(batch * seq_len * half);
        for g in 0..batch * seq_len {
            let pos = (g % seq_len) as f32;
            for i in 0..half {
                let inv_freq = theta.powf(-2.0 * (i as f32) / head_dim as f32);
                let angle = pos * inv_freq;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        (cos, sin)
    }
}

#[cfg(feature = "_gpu")]
pub use gpu::EmbeddingGemmaGpu;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_frequency_applies_only_to_a_model_that_has_a_window() {
        let config = |sliding_window| EmbeddingGemmaConfig {
            context_length: 2048,
            block_count: 18,
            embedding_length: 640,
            feed_forward_length: 2048,
            head_count: 4,
            head_count_kv: 1,
            head_dim: 256,
            sliding_window,
            causal: sliding_window.is_none(),
            pooling: Pooling::Mean,
            rms_norm_eps: 1e-6,
            rope_freq_base: 1e6,
            rope_freq_base_swa: 1e4,
        };
        // Harrier-270m: the 1e4 is in the file and belongs to no layer.
        let harrier = config(None);
        assert!((0..18).all(|il| harrier.rope_base(il) == 1e6));
        // EmbeddingGemma: every 6th layer is global.
        let gemma = config(Some(512));
        let global: Vec<usize> = (0..18).filter(|il| gemma.rope_base(*il) == 1e6).collect();
        assert_eq!(global, [5, 11, 17]);
    }

    #[test]
    #[ignore = "requires OCELOTL_EMBGEMMA_GGUF; dumps the q1 embedding for external cosine vs llama-embedding"]
    fn embeddinggemma_dump_q1_embedding() {
        let gguf = std::env::var("OCELOTL_EMBGEMMA_GGUF")
            .expect("set OCELOTL_EMBGEMMA_GGUF to the EmbeddingGemma F32 GGUF");
        let model = EmbeddingGemmaModel::load_from_gguf(std::path::Path::new(&gguf))
            .expect("EmbeddingGemma must load");
        // Token IDs come from `llama-tokenize` on a full_prompt ([BOS ... EOS]),
        // isolating the embedding math from tokenization. Default = q1
        // ("task: search result | query: How do I reset my forgotten password?");
        // override with OCELOTL_EMBGEMMA_TOKENS="2 8071 ..." to drive any prompt.
        let default_q1 =
            "2 8071 236787 3927 1354 1109 7609 236787 2088 776 564 14724 1041 27971 8918 236881 1";
        let tok_str =
            std::env::var("OCELOTL_EMBGEMMA_TOKENS").unwrap_or_else(|_| default_q1.into());
        let toks: Vec<TokenId> = tok_str
            .split_whitespace()
            .map(|x| TokenId(x.parse().expect("token id must be u32")))
            .collect();
        let emb = model.embed(&toks).expect("embed must run");
        assert_eq!(emb.len(), model.config().embedding_length);
        eprintln!(
            "EMBGEMMA_Q1 {}",
            emb.iter()
                .map(|x| format!("{x:.6}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }

    /// One embedding per line of `OCELOTL_BENCH_TOKENS`, for
    /// `tools/embedding-parity.py` to compare with llama.cpp.
    /// `OCELOTL_EMBED_GPU=1` runs the device path.
    #[test]
    #[ignore = "requires OCELOTL_EMBGEMMA_GGUF + OCELOTL_BENCH_TOKENS + OCELOTL_EMBED_OUT"]
    fn dump_embeddings_for_parity() {
        let gguf = std::env::var("OCELOTL_EMBGEMMA_GGUF").expect("set OCELOTL_EMBGEMMA_GGUF");
        let path = std::path::Path::new(&gguf);
        #[cfg(feature = "_gpu")]
        if std::env::var("OCELOTL_EMBED_GPU").is_ok() {
            let model = EmbeddingGemmaGpu::load_from_gguf(path).expect("GPU load");
            return crate::embedding::dump_for_parity(|t| model.embed(t));
        }
        let model = EmbeddingGemmaModel::load_from_gguf(path).expect("load");
        crate::embedding::dump_for_parity(|t| model.embed(t));
    }

    /// Load-once, time-many CPU throughput bench. `OCELOTL_BENCH_TOKENS` points
    /// at a file with one space-separated token-id line per prompt; the corpus
    /// is repeated to `OCELOTL_BENCH_ITERS` (default 200) embeds.
    #[test]
    #[ignore = "requires OCELOTL_EMBGEMMA_GGUF + OCELOTL_BENCH_TOKENS; CPU throughput bench"]
    fn embeddinggemma_bench() {
        let gguf = std::env::var("OCELOTL_EMBGEMMA_GGUF").expect("set OCELOTL_EMBGEMMA_GGUF");
        let tokens_path = std::env::var("OCELOTL_BENCH_TOKENS").expect("set OCELOTL_BENCH_TOKENS");
        let iters: usize = std::env::var("OCELOTL_BENCH_ITERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(200);
        let prompts: Vec<Vec<TokenId>> = std::fs::read_to_string(&tokens_path)
            .expect("read tokens file")
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                l.split_whitespace()
                    .map(|x| TokenId(x.parse().unwrap()))
                    .collect()
            })
            .collect();
        let parallel = std::env::var("OCELOTL_BENCH_PARALLEL").is_ok();
        let model = EmbeddingGemmaModel::load_from_gguf(std::path::Path::new(&gguf))
            .expect("model must load");
        // Warm up.
        let _ = model.embed(&prompts[0]).unwrap();
        let total_tokens: usize = (0..iters).map(|i| prompts[i % prompts.len()].len()).sum();
        let start = std::time::Instant::now();
        if parallel {
            use rayon::prelude::*;
            (0..iters).into_par_iter().for_each(|i| {
                let _ = model.embed(&prompts[i % prompts.len()]).expect("embed");
            });
        } else {
            for i in 0..iters {
                let _ = model.embed(&prompts[i % prompts.len()]).expect("embed");
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        eprintln!(
            "EMBGEMMA_BENCH parallel={parallel} embeds={iters} elapsed_s={elapsed:.3} ms_per_embed={:.3} embeds_per_s={:.1} tokens_per_s={:.1}",
            elapsed / iters as f64 * 1000.0,
            iters as f64 / elapsed,
            total_tokens as f64 / elapsed,
        );
    }

    /// GPU device-resident embedding dump, for external cosine vs the reference.
    #[cfg(feature = "_gpu")]
    #[test]
    #[ignore = "requires OCELOTL_EMBGEMMA_GGUF + a WGPU GPU; dumps the GPU embedding"]
    fn embeddinggemma_gpu_dump_embedding() {
        let gguf = std::env::var("OCELOTL_EMBGEMMA_GGUF").expect("set OCELOTL_EMBGEMMA_GGUF");
        let model = EmbeddingGemmaGpu::load_from_gguf(std::path::Path::new(&gguf))
            .expect("GPU EmbeddingGemma must load");
        let default_q1 =
            "2 8071 236787 3927 1354 1109 7609 236787 2088 776 564 14724 1041 27971 8918 236881 1";
        let tok_str =
            std::env::var("OCELOTL_EMBGEMMA_TOKENS").unwrap_or_else(|_| default_q1.into());
        let toks: Vec<TokenId> = tok_str
            .split_whitespace()
            .map(|x| TokenId(x.parse().expect("token id must be u32")))
            .collect();
        let emb = model.embed(&toks).expect("gpu embed must run");
        assert_eq!(emb.len(), model.config().embedding_length);
        eprintln!(
            "EMBGEMMA_GPU {}",
            emb.iter()
                .map(|x| format!("{x:.6}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }

    /// GPU throughput bench (load-once, time-many). Weights resident on device.
    #[cfg(feature = "_gpu")]
    #[test]
    #[ignore = "requires OCELOTL_EMBGEMMA_GGUF + OCELOTL_BENCH_TOKENS + a WGPU GPU"]
    fn embeddinggemma_gpu_bench() {
        let gguf = std::env::var("OCELOTL_EMBGEMMA_GGUF").expect("set OCELOTL_EMBGEMMA_GGUF");
        let tokens_path = std::env::var("OCELOTL_BENCH_TOKENS").expect("set OCELOTL_BENCH_TOKENS");
        let iters: usize = std::env::var("OCELOTL_BENCH_ITERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        let prompts: Vec<Vec<TokenId>> = std::fs::read_to_string(&tokens_path)
            .expect("read tokens file")
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                l.split_whitespace()
                    .map(|x| TokenId(x.parse().unwrap()))
                    .collect()
            })
            .collect();
        let model = EmbeddingGemmaGpu::load_from_gguf(std::path::Path::new(&gguf))
            .expect("model must load");
        let _ = model.embed(&prompts[0]).unwrap();
        let total_tokens: usize = (0..iters).map(|i| prompts[i % prompts.len()].len()).sum();
        let start = std::time::Instant::now();
        for i in 0..iters {
            let _ = model.embed(&prompts[i % prompts.len()]).expect("embed");
        }
        let elapsed = start.elapsed().as_secs_f64();
        eprintln!(
            "EMBGEMMA_GPU_BENCH embeds={iters} elapsed_s={elapsed:.3} ms_per_embed={:.3} embeds_per_s={:.1} tokens_per_s={:.1}",
            elapsed / iters as f64 * 1000.0,
            iters as f64 / elapsed,
            total_tokens as f64 / elapsed,
        );
    }

    /// Batched GPU throughput bench. Builds a batch of `OCELOTL_BENCH_ITERS`
    /// equal-length sequences (the first bench prompt, replicated so the batch
    /// is uniform-length) and runs one `embed_batch`. Also asserts batch parity:
    /// every batched embedding must match the single-embed path (cosine ~1).
    #[cfg(feature = "_gpu")]
    #[test]
    #[ignore = "requires OCELOTL_EMBGEMMA_GGUF + OCELOTL_BENCH_TOKENS + a WGPU GPU"]
    fn embeddinggemma_gpu_bench_batched() {
        let gguf = std::env::var("OCELOTL_EMBGEMMA_GGUF").expect("set OCELOTL_EMBGEMMA_GGUF");
        let tokens_path = std::env::var("OCELOTL_BENCH_TOKENS").expect("set OCELOTL_BENCH_TOKENS");
        let batch_n: usize = std::env::var("OCELOTL_BENCH_ITERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        let first: Vec<TokenId> = std::fs::read_to_string(&tokens_path)
            .expect("read tokens file")
            .lines()
            .find(|l| !l.trim().is_empty())
            .expect("at least one prompt")
            .split_whitespace()
            .map(|x| TokenId(x.parse().unwrap()))
            .collect();
        let seq = first.len();
        let model = EmbeddingGemmaGpu::load_from_gguf(std::path::Path::new(&gguf))
            .expect("model must load");
        let batch: Vec<Vec<TokenId>> = (0..batch_n).map(|_| first.clone()).collect();
        let refs: Vec<&[TokenId]> = batch.iter().map(|v| v.as_slice()).collect();
        // Warm up + parity: batched[0] must match the single-embed path.
        let single = model.embed(&first).expect("single embed");
        let warm = model.embed_batch(&refs).expect("batch embed");
        let cos: f32 = single.iter().zip(warm[0].iter()).map(|(a, b)| a * b).sum();
        assert!(
            cos > 0.9999,
            "batched vs single cosine {cos} (should be ~1)"
        );

        let start = std::time::Instant::now();
        let _ = model.embed_batch(&refs).expect("batch embed");
        let elapsed = start.elapsed().as_secs_f64();
        eprintln!(
            "EMBGEMMA_GPU_BATCHED batch={batch_n} seq={seq} batch_cos={cos:.6} elapsed_s={elapsed:.3} ms_per_embed={:.3} embeds_per_s={:.1} tokens_per_s={:.1}",
            elapsed / batch_n as f64 * 1000.0,
            batch_n as f64 / elapsed,
            (batch_n * seq) as f64 / elapsed,
        );
    }
}
