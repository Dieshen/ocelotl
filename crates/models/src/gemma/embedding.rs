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

use ocelotl_core::{OcelotlError, Result, RuntimeError, TokenId};
use ocelotl_kernels::CpuKernelBackend;
use ocelotl_kernels::encoder::{FullAttentionShape, PackedLinear, RopeTables};
use ocelotl_loader::{GgufManifest, GgufMetadataValue, inspect_gguf};

use crate::cpu_embedding_backend;
use crate::embedding::{
    Pooling, Weights, embed_on_cpu, gather_rows, is_causal, load_weights, pool_texts,
};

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
    attn_q: PackedLinear,
    attn_k: PackedLinear,
    attn_v: PackedLinear,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    attn_output: PackedLinear,
    post_attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: PackedLinear,
    ffn_up: PackedLinear,
    ffn_down: PackedLinear,
    post_ffw_norm: Vec<f32>,
}

/// Harrier-OSS-v1-270m: the same Gemma-3 block, run causally and pooled from the
/// last token. The GGUF says which; see the module docs.
pub type Harrier270mModel = EmbeddingGemmaModel;

/// A loaded Gemma-3 embedder. `embed` runs the model, pools and L2-normalizes.
pub struct EmbeddingGemmaModel {
    config: EmbeddingGemmaConfig,
    token_embd: Weights,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
    kernels: CpuKernelBackend,
}

fn take(map: &mut BTreeMap<String, Weights>, name: &str) -> Result<Weights> {
    map.remove(name)
        .ok_or_else(|| rt(format!("EmbeddingGemma GGUF missing tensor `{name}`")))
}

/// Take a `[out_features][in_features]` weight, check its length and pack it.
fn take_linear(
    map: &mut BTreeMap<String, Weights>,
    name: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<PackedLinear> {
    take(map, name)?
        .into_linear(in_dim, out_dim)
        .map_err(|e| rt(format!("tensor `{name}`: {e}")))
}

impl EmbeddingGemmaModel {
    /// Load a GGUF in F32, F16, BF16 or Q8_0. Q8_0 tensors stay in 8 bits.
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
        let mut map = load_weights(path, &manifest, &names)?;

        let token_embd = take(&mut map, "token_embd.weight")?;
        let output_norm = take(&mut map, "output_norm.weight")?.into_f32();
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
                attn_norm: take(&mut map, &g("attn_norm"))?.into_f32(),
                attn_q: take_linear(&mut map, &g("attn_q"), q_dim, h)?,
                attn_k: take_linear(&mut map, &g("attn_k"), kv_dim, h)?,
                attn_v: take_linear(&mut map, &g("attn_v"), kv_dim, h)?,
                attn_q_norm: take(&mut map, &g("attn_q_norm"))?.into_f32(),
                attn_k_norm: take(&mut map, &g("attn_k_norm"))?.into_f32(),
                attn_output: take_linear(&mut map, &g("attn_output"), h, q_dim)?,
                post_attention_norm: take(&mut map, &g("post_attention_norm"))?.into_f32(),
                ffn_norm: take(&mut map, &g("ffn_norm"))?.into_f32(),
                ffn_gate: take_linear(&mut map, &g("ffn_gate"), f, h)?,
                ffn_up: take_linear(&mut map, &g("ffn_up"), f, h)?,
                ffn_down: take_linear(&mut map, &g("ffn_down"), h, f)?,
                post_ffw_norm: take(&mut map, &g("post_ffw_norm"))?.into_f32(),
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
        Ok(self.embed_batch(&[tokens])?.remove(0))
    }

    /// Embed texts of any lengths, returned in the order given. Short ones run
    /// together, so the weights are read from memory once for all of them.
    pub fn embed_batch(&self, texts: &[&[TokenId]]) -> Result<Vec<Vec<f32>>> {
        for text in texts {
            self.config.check_sequence(text)?;
        }
        embed_on_cpu(&self.kernels, texts, |kern, batch| {
            self.forward(kern, batch)
        })
    }

    fn forward(&self, kern: &CpuKernelBackend, texts: &[&[TokenId]]) -> Result<Vec<Vec<f32>>> {
        let cfg = &self.config;
        let lengths: Vec<usize> = texts.iter().map(|t| t.len()).collect();
        let rows: usize = lengths.iter().sum();
        let h = cfg.embedding_length;
        let hd = cfg.head_dim;
        let nq = cfg.head_count;
        let nkv = cfg.head_count_kv;
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let f = cfg.feed_forward_length;
        let eps = cfg.rms_norm_eps;
        let shape = FullAttentionShape {
            rows,
            past: 0,
            q_heads: nq,
            kv_heads: nkv,
            head_dim: hd,
            causal: cfg.causal,
            window: None,
            scale: 1.0 / (hd as f32).sqrt(),
        };

        let scale = (h as f32).sqrt(); // Gemma scales its embeddings
        let mut hidden = gather_rows(&self.token_embd, h, scale, texts)?;

        // One table per RoPE base; a model without windowed layers needs only one.
        let global = RopeTables::new(hd, &lengths, cfg.rope_freq_base)?;
        let windowed = match cfg.sliding_window {
            Some(_) => Some(RopeTables::new(hd, &lengths, cfg.rope_freq_base_swa)?),
            None => None,
        };

        // Reused scratch buffers.
        let mut norm = vec![0.0_f32; rows * h];
        let mut q = vec![0.0_f32; rows * q_dim];
        let mut k = vec![0.0_f32; rows * kv_dim];
        let mut v = vec![0.0_f32; rows * kv_dim];
        let mut qn = vec![0.0_f32; rows * q_dim];
        let mut kn = vec![0.0_f32; rows * kv_dim];
        let mut attn = vec![0.0_f32; rows * q_dim];
        let mut o = vec![0.0_f32; rows * h];
        let mut post = vec![0.0_f32; rows * h];
        let mut ffn_in = vec![0.0_f32; rows * h];
        let mut gate_buf = vec![0.0_f32; rows * f];
        let mut up_buf = vec![0.0_f32; rows * f];
        let mut mlp_out = vec![0.0_f32; rows * h];

        for (il, layer) in self.layers.iter().enumerate() {
            let rope = match &windowed {
                Some(windowed) if !cfg.is_global_layer(il) => windowed,
                _ => &global,
            };

            // --- attention sublayer ---
            // Projections use `linear_out_by_in` on the raw GGUF [out][in]
            // weights so the AVX2 microkernel (contiguous dot products) applies.
            kern.rmsnorm_rows(&hidden, h, &layer.attn_norm, eps, &mut norm)?;
            kern.linear_packed(&norm, &layer.attn_q, &mut q)?;
            kern.linear_packed(&norm, &layer.attn_k, &mut k)?;
            kern.linear_packed(&norm, &layer.attn_v, &mut v)?;
            // QK-norm: per-head RMSNorm over head_dim, weight shared across heads.
            kern.rmsnorm_rows(&q, hd, &layer.attn_q_norm, eps, &mut qn)?;
            kern.rmsnorm_rows(&k, hd, &layer.attn_k_norm, eps, &mut kn)?;
            // RoPE (NEOX) per (position, head).
            kern.rope_rows(&mut qn, nq, rope)?;
            kern.rope_rows(&mut kn, nkv, rope)?;
            kern.attention_texts(&qn, &kn, &v, &lengths, shape, &mut attn)?;
            kern.linear_packed(&attn, &layer.attn_output, &mut o)?;
            kern.rmsnorm_rows(&o, h, &layer.post_attention_norm, eps, &mut post)?;
            for i in 0..rows * h {
                hidden[i] += post[i];
            }

            // --- FFN sublayer (gated-tanh-GELU, [out][in] projections) ---
            kern.rmsnorm_rows(&hidden, h, &layer.ffn_norm, eps, &mut ffn_in)?;
            kern.linear_packed(&ffn_in, &layer.ffn_gate, &mut gate_buf)?;
            kern.linear_packed(&ffn_in, &layer.ffn_up, &mut up_buf)?;
            kern.gelu_gate(&mut gate_buf, &up_buf)?;
            kern.linear_packed(&gate_buf, &layer.ffn_down, &mut mlp_out)?;
            kern.rmsnorm_rows(&mlp_out, h, &layer.post_ffw_norm, eps, &mut post)?;
            for i in 0..rows * h {
                hidden[i] += post[i];
            }
        }

        kern.rmsnorm_rows(&hidden, h, &self.output_norm, eps, &mut norm)?;
        pool_texts(cfg.pooling, &norm, h, &lengths)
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
    use crate::embedding::{embed_in_batches, rope_tables};
    use ocelotl_kernels::cubecl_backend::{Precision, RowsWeight};
    use ocelotl_kernels::{CubeClKernelBackend, DeviceTensor, KernelBackend};

    struct GpuLayer {
        attn_norm: DeviceTensor,
        attn_q: RowsWeight,
        attn_k: RowsWeight,
        attn_v: RowsWeight,
        attn_q_norm: DeviceTensor,
        attn_k_norm: DeviceTensor,
        attn_output: RowsWeight,
        post_attention_norm: DeviceTensor,
        ffn_norm: DeviceTensor,
        ffn_gate: RowsWeight,
        ffn_up: RowsWeight,
        ffn_down: RowsWeight,
        post_ffw_norm: DeviceTensor,
    }

    /// EmbeddingGemma with all weights resident on the GPU.
    pub struct EmbeddingGemmaGpu {
        config: EmbeddingGemmaConfig,
        backend: CubeClKernelBackend,
        token_embd: Weights,
        output_norm: DeviceTensor,
        layers: Vec<GpuLayer>,
    }

    impl EmbeddingGemmaGpu {
        /// Load the GGUF on CPU, then upload every weight to GPU ordinal 0.
        pub fn load_from_gguf(path: &std::path::Path) -> Result<Self> {
            Self::load_with_precision(path, Precision::F32)
        }

        /// [`Self::load_from_gguf`] with the linears in `precision`, unless the
        /// file has them in Q8_0. Those stay in 8 bits.
        pub fn load_with_precision(path: &std::path::Path, precision: Precision) -> Result<Self> {
            let cpu = EmbeddingGemmaModel::load_from_gguf(path)?;
            let backend = CubeClKernelBackend::new_gpu(0);
            let up = |v: &[f32]| backend.upload(v);
            let place = |w: &PackedLinear| {
                let (inputs, outputs) = (w.in_features(), w.out_features());
                match w.to_q8_0() {
                    Some(rows) => backend.place_rows_q8_0(&rows, inputs, outputs),
                    None => {
                        let weights = w.to_out_by_in();
                        backend.place_rows_weight(&weights, inputs, outputs, precision)
                    }
                }
            };
            let output_norm = up(&cpu.output_norm)?;
            let mut layers = Vec::with_capacity(cpu.layers.len());
            for l in &cpu.layers {
                layers.push(GpuLayer {
                    attn_norm: up(&l.attn_norm)?,
                    attn_q: place(&l.attn_q)?,
                    attn_k: place(&l.attn_k)?,
                    attn_v: place(&l.attn_v)?,
                    attn_q_norm: up(&l.attn_q_norm)?,
                    attn_k_norm: up(&l.attn_k_norm)?,
                    attn_output: place(&l.attn_output)?,
                    post_attention_norm: up(&l.post_attention_norm)?,
                    ffn_norm: up(&l.ffn_norm)?,
                    ffn_gate: place(&l.ffn_gate)?,
                    ffn_up: place(&l.ffn_up)?,
                    ffn_down: place(&l.ffn_down)?,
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

        /// Device-resident forward of one text.
        pub fn embed(&self, tokens: &[TokenId]) -> Result<Vec<f32>> {
            Ok(self.embed_batch(&[tokens])?.remove(0))
        }

        /// Embed texts of any lengths, returned in the order given. They run in
        /// batches laid end to end without padding, which spreads the cost of
        /// launching each kernel: measured in `docs/benchmarks/embeddings.md`.
        pub fn embed_batch(&self, texts: &[&[TokenId]]) -> Result<Vec<Vec<f32>>> {
            for text in texts {
                self.config.check_sequence(text)?;
            }
            embed_in_batches(texts, |batch| self.forward(batch))
        }

        fn forward(&self, texts: &[&[TokenId]]) -> Result<Vec<Vec<f32>>> {
            let cfg = &self.config;
            let lengths: Vec<usize> = texts.iter().map(|t| t.len()).collect();
            let rows: usize = lengths.iter().sum();
            let h = cfg.embedding_length;
            let hd = cfg.head_dim;
            let nq = cfg.head_count;
            let nkv = cfg.head_count_kv;
            let q_dim = nq * hd;
            let kv_dim = nkv * hd;
            let f = cfg.feed_forward_length;
            let eps = cfg.rms_norm_eps;
            let shape = FullAttentionShape {
                rows,
                past: 0,
                q_heads: nq,
                kv_heads: nkv,
                head_dim: hd,
                causal: cfg.causal,
                window: None,
                scale: 1.0 / (hd as f32).sqrt(),
            };
            let b = &self.backend;

            let spans = b.text_spans(&lengths)?;
            let hidden = b.upload(&gather_rows(&self.token_embd, h, (h as f32).sqrt(), texts)?)?;
            let rope = |theta: f32| -> Result<_> {
                let (cos, sin) = rope_tables(hd, &lengths, theta);
                Ok((b.upload(&cos)?, b.upload(&sin)?))
            };
            let global = rope(cfg.rope_freq_base)?;
            let windowed = match cfg.sliding_window {
                Some(_) => Some(rope(cfg.rope_freq_base_swa)?),
                None => None,
            };

            let norm = b.alloc(rows * h)?;
            let q = b.alloc(rows * q_dim)?;
            let k = b.alloc(rows * kv_dim)?;
            let v = b.alloc(rows * kv_dim)?;
            let qn = b.alloc(rows * q_dim)?;
            let kn = b.alloc(rows * kv_dim)?;
            let attn = b.alloc(rows * q_dim)?;
            let o = b.alloc(rows * h)?;
            let post = b.alloc(rows * h)?;
            let ffn_in = b.alloc(rows * h)?;
            let gate = b.alloc(rows * f)?;
            let up = b.alloc(rows * f)?;
            let mlp_out = b.alloc(rows * h)?;

            for (il, layer) in self.layers.iter().enumerate() {
                let (cos_d, sin_d) = match &windowed {
                    Some(windowed) if !cfg.is_global_layer(il) => windowed,
                    _ => &global,
                };
                b.rmsnorm_rows_d(&hidden, h, &layer.attn_norm, eps, &norm)?;
                b.linear_rows_d(&norm, &layer.attn_q, &q)?;
                b.linear_rows_d(&norm, &layer.attn_k, &k)?;
                b.linear_rows_d(&norm, &layer.attn_v, &v)?;
                b.rmsnorm_rows_d(&q, hd, &layer.attn_q_norm, eps, &qn)?;
                b.rmsnorm_rows_d(&k, hd, &layer.attn_k_norm, eps, &kn)?;
                b.rope_tables_d(&qn, cos_d, sin_d, hd, nq)?;
                b.rope_tables_d(&kn, cos_d, sin_d, hd, nkv)?;
                b.attention_full_d(&qn, &kn, &v, &spans, shape, &attn)?;
                b.linear_rows_d(&attn, &layer.attn_output, &o)?;
                b.rmsnorm_rows_d(&o, h, &layer.post_attention_norm, eps, &post)?;
                b.add_inplace_d(&hidden, &post)?;
                // FFN (gated-tanh-GELU).
                b.rmsnorm_rows_d(&hidden, h, &layer.ffn_norm, eps, &ffn_in)?;
                b.linear_rows_d(&ffn_in, &layer.ffn_gate, &gate)?;
                b.linear_rows_d(&ffn_in, &layer.ffn_up, &up)?;
                b.gelu_gate_d(&gate, &up)?;
                b.linear_rows_d(&gate, &layer.ffn_down, &mlp_out)?;
                b.rmsnorm_rows_d(&mlp_out, h, &layer.post_ffw_norm, eps, &post)?;
                b.add_inplace_d(&hidden, &post)?;
            }

            b.rmsnorm_rows_d(&hidden, h, &self.output_norm, eps, &norm)?;
            pool_texts(cfg.pooling, &norm.to_host_owned()?, h, &lengths)
        }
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
        assert!((0..18).all(|il| harrier.is_global_layer(il)));
        // EmbeddingGemma: every 6th layer is global.
        let gemma = config(Some(512));
        let global: Vec<usize> = (0..18).filter(|il| gemma.is_global_layer(*il)).collect();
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
            let model =
                EmbeddingGemmaGpu::load_with_precision(path, crate::embedding::bench_precision())
                    .expect("GPU load");
            return crate::embedding::dump_for_parity(|t| model.embed_batch(t));
        }
        let model = EmbeddingGemmaModel::load_from_gguf(path).expect("load");
        crate::embedding::dump_for_parity(|t| model.embed_batch(t));
    }

    /// Every text of the file as one call.
    #[test]
    #[ignore = "requires OCELOTL_EMBGEMMA_GGUF + OCELOTL_BENCH_TOKENS"]
    fn embeddinggemma_bench() {
        let gguf = std::env::var("OCELOTL_EMBGEMMA_GGUF").expect("set OCELOTL_EMBGEMMA_GGUF");
        let model = EmbeddingGemmaModel::load_from_gguf(std::path::Path::new(&gguf)).expect("load");
        crate::embedding::time_embeds("EMBGEMMA_BENCH", |t| model.embed_batch(t));
    }

    /// GPU device-resident embedding dump, for external cosine vs the reference.
    #[cfg(feature = "_gpu")]
    #[test]
    #[ignore = "requires OCELOTL_EMBGEMMA_GGUF + a WGPU GPU; dumps the GPU embedding"]
    fn embeddinggemma_gpu_dump_embedding() {
        let gguf = std::env::var("OCELOTL_EMBGEMMA_GGUF").expect("set OCELOTL_EMBGEMMA_GGUF");
        let model = EmbeddingGemmaGpu::load_with_precision(
            std::path::Path::new(&gguf),
            crate::embedding::bench_precision(),
        )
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

    /// Every text of the file as one call.
    #[cfg(feature = "_gpu")]
    #[test]
    #[ignore = "requires OCELOTL_EMBGEMMA_GGUF + OCELOTL_BENCH_TOKENS + a GPU"]
    fn embeddinggemma_gpu_bench() {
        let gguf = std::env::var("OCELOTL_EMBGEMMA_GGUF").expect("set OCELOTL_EMBGEMMA_GGUF");
        let model = EmbeddingGemmaGpu::load_with_precision(
            std::path::Path::new(&gguf),
            crate::embedding::bench_precision(),
        )
        .expect("load");
        crate::embedding::time_embeds("EMBGEMMA_GPU_BENCH", |t| model.embed_batch(t));
    }
}
