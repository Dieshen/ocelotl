//! Qwen3 text embedders: one pass over the sequence, one L2-normalized vector.
//!
//! | | pplx-embed-v1-0.6b | Harrier-OSS-v1-0.6b |
//! |---|---|---|
//! | attention | bidirectional (`causal = false` in the GGUF) | **causal** (no key, the default) |
//! | pooled from | every token, averaged | **the last token (EOS)** |
//! | query prefix | none | `Instruct: ...\nQuery: ` |
//!
//! Nothing else differs: same `qwen3` architecture, same shapes, same weights
//! layout. A GGUF that loads therefore says nothing about which one it is, so
//! both settings are read from the file and never assumed.
//!
//! # pplx-embed-v1, the first of the two
//!
//! A Qwen3 backbone (the GGUF carries `general.architecture = qwen3`) run
//! *non-causally* (`qwen3.attention.causal = false`) as an embedding model:
//! one bidirectional forward pass, mean-pool over all tokens, L2-normalize.
//! There is no KV cache, no decode loop, no sampling.
//!
//! It reuses the same kernels as [`crate::gemma::embedding`] — RMSNorm, NEOX
//! RoPE, per-head QK-norm, the bidirectional attention kernel, mean-pool, L2 —
//! but the Qwen3 block is *structurally simpler* than EmbeddingGemma's Gemma-3
//! block:
//! - **No sliding window** — every layer is global attention with a single RoPE
//!   base (`qwen3.rope.freq_base`, 1e6).
//! - **No Gemma "sandwich" norms** — a Qwen3 block is a plain pre-norm
//!   transformer: `h += attn(norm(h))` then `h += mlp(norm(h))`, with no
//!   post-attention / post-FFN normalization on the residual branch.
//! - **SwiGLU MLP** (`silu(gate)·up`) rather than gated-tanh-GELU.
//! - **No embedding scale** — Qwen does not multiply token embeddings by
//!   √n_embd (Gemma does).
//! - **Decoupled head_dim** — `key_length = value_length = 128` while
//!   `embedding_length = 1024`, so `q_dim = 16·128 = 2048 ≠ n_embd`.
//! - Per-head **QK-norm** (RMSNorm over head_dim, weight shared across heads);
//!   no QKV bias (Qwen3 dropped the Qwen2 biases).
//!
//! Parity is validated against `llama.cpp` `llama-embedding` on the same GGUF
//! (which honors `causal = false`), cosine/ranking rather than bit-exact.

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

/// Config of a Qwen3 embedder, parsed from the GGUF `qwen3.*` keys.
#[derive(Debug, Clone)]
pub struct PplxEmbedConfig {
    pub context_length: usize,
    pub block_count: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub causal: bool,
    pub pooling: Pooling,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32,
}

fn md_u32(m: &GgufManifest, key: &str) -> Result<usize> {
    match m.metadata_value(key) {
        Some(GgufMetadataValue::U32(v)) => Ok(*v as usize),
        Some(GgufMetadataValue::U64(v)) => Ok(*v as usize),
        Some(GgufMetadataValue::I32(v)) if *v >= 0 => Ok(*v as usize),
        _ => Err(rt(format!("pplx-embed GGUF missing u32 key `{key}`"))),
    }
}

fn md_f32(m: &GgufManifest, key: &str) -> Result<f32> {
    match m.metadata_value(key) {
        Some(GgufMetadataValue::F32(v)) => Ok(*v),
        _ => Err(rt(format!("pplx-embed GGUF missing f32 key `{key}`"))),
    }
}

impl PplxEmbedConfig {
    pub fn from_manifest(m: &GgufManifest) -> Result<Self> {
        Ok(Self {
            context_length: md_u32(m, "qwen3.context_length")?,
            block_count: md_u32(m, "qwen3.block_count")?,
            embedding_length: md_u32(m, "qwen3.embedding_length")?,
            feed_forward_length: md_u32(m, "qwen3.feed_forward_length")?,
            head_count: md_u32(m, "qwen3.attention.head_count")?,
            head_count_kv: md_u32(m, "qwen3.attention.head_count_kv")?,
            head_dim: md_u32(m, "qwen3.attention.key_length")?,
            causal: is_causal(m, "qwen3")?,
            pooling: Pooling::from_manifest(m, "qwen3")?,
            rms_norm_eps: md_f32(m, "qwen3.attention.layer_norm_rms_epsilon")?,
            rope_freq_base: md_f32(m, "qwen3.rope.freq_base")?,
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
    ffn_norm: Vec<f32>,
    ffn_gate: PackedLinear,
    ffn_up: PackedLinear,
    ffn_down: PackedLinear,
}

/// Harrier-OSS-v1-0.6b: the same Qwen3 block, run causally and pooled from the
/// last token. The GGUF says which; see the module docs.
pub type Harrier06bModel = PplxEmbedModel;

/// A loaded Qwen3 embedder. `embed` runs the model, pools and L2-normalizes.
pub struct PplxEmbedModel {
    config: PplxEmbedConfig,
    token_embd: Weights,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
    kernels: CpuKernelBackend,
}

fn take(map: &mut BTreeMap<String, Weights>, name: &str) -> Result<Weights> {
    map.remove(name)
        .ok_or_else(|| rt(format!("pplx-embed GGUF missing tensor `{name}`")))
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

impl PplxEmbedModel {
    /// Load a GGUF in F32, F16, BF16 or Q8_0. Q8_0 tensors stay in 8 bits.
    pub fn load_from_gguf(path: &std::path::Path) -> Result<Self> {
        let manifest = inspect_gguf(path)?;
        let config = PplxEmbedConfig::from_manifest(&manifest)?;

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
                "ffn_norm",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
            ] {
                names.push(format!("blk.{il}.{suffix}.weight"));
            }
        }
        let mut map = load_weights(path, &manifest, &names)?;

        let token_embd = take(&mut map, "token_embd.weight")?;
        let output_norm = take(&mut map, "output_norm.weight")?.into_f32();
        let h = config.embedding_length;
        let hd = config.head_dim;
        let q_dim = config.head_count * hd;
        let kv_dim = config.head_count_kv * hd;
        let f = config.feed_forward_length;
        let mut layers = Vec::with_capacity(config.block_count);
        for il in 0..config.block_count {
            let g = |s: &str| format!("blk.{il}.{s}.weight");
            layers.push(Layer {
                attn_norm: take(&mut map, &g("attn_norm"))?.into_f32(),
                attn_q: take_linear(&mut map, &g("attn_q"), q_dim, h)?,
                attn_k: take_linear(&mut map, &g("attn_k"), kv_dim, h)?,
                attn_v: take_linear(&mut map, &g("attn_v"), kv_dim, h)?,
                attn_q_norm: take(&mut map, &g("attn_q_norm"))?.into_f32(),
                attn_k_norm: take(&mut map, &g("attn_k_norm"))?.into_f32(),
                attn_output: take_linear(&mut map, &g("attn_output"), h, q_dim)?,
                ffn_norm: take(&mut map, &g("ffn_norm"))?.into_f32(),
                ffn_gate: take_linear(&mut map, &g("ffn_gate"), f, h)?,
                ffn_up: take_linear(&mut map, &g("ffn_up"), f, h)?,
                ffn_down: take_linear(&mut map, &g("ffn_down"), h, f)?,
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

    pub fn config(&self) -> &PplxEmbedConfig {
        &self.config
    }

    /// Run the model over `tokens` and return the pooled, L2-normalized embedding.
    ///
    /// `tokens` must already carry whatever BOS/EOS the reference tokenizer emits
    /// (Qwen3: `add_bos = false`). With last-token pooling the EOS is not a
    /// detail: it is the token the vector is read from.
    pub fn embed(&self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        Ok(self.embed_batch(&[tokens])?.remove(0))
    }

    /// Embed texts of any lengths, returned in the order given. Short ones run
    /// together, so the weights are read from memory once for all of them.
    pub fn embed_batch(&self, texts: &[&[TokenId]]) -> Result<Vec<Vec<f32>>> {
        for text in texts {
            self.config.pooling.check(text)?;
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

        let mut hidden = gather_rows(&self.token_embd, h, 1.0, texts)?;

        let rope = RopeTables::new(hd, &lengths, cfg.rope_freq_base)?;

        // Reused scratch buffers.
        let mut norm = vec![0.0_f32; rows * h];
        let mut q = vec![0.0_f32; rows * q_dim];
        let mut k = vec![0.0_f32; rows * kv_dim];
        let mut v = vec![0.0_f32; rows * kv_dim];
        let mut qn = vec![0.0_f32; rows * q_dim];
        let mut kn = vec![0.0_f32; rows * kv_dim];
        let mut attn = vec![0.0_f32; rows * q_dim];
        let mut o = vec![0.0_f32; rows * h];
        let mut ffn_in = vec![0.0_f32; rows * h];
        let mut gate_buf = vec![0.0_f32; rows * f];
        let mut up_buf = vec![0.0_f32; rows * f];
        let mut mlp_out = vec![0.0_f32; rows * h];

        for layer in &self.layers {
            // --- attention sublayer (pre-norm, no post-norm) ---
            // Projections use `linear_out_by_in` on the raw GGUF [out][in]
            // weights so the AVX2 microkernel applies.
            kern.rmsnorm_rows(&hidden, h, &layer.attn_norm, eps, &mut norm)?;
            kern.linear_packed(&norm, &layer.attn_q, &mut q)?;
            kern.linear_packed(&norm, &layer.attn_k, &mut k)?;
            kern.linear_packed(&norm, &layer.attn_v, &mut v)?;
            // QK-norm: per-head RMSNorm over head_dim, weight shared across heads.
            kern.rmsnorm_rows(&q, hd, &layer.attn_q_norm, eps, &mut qn)?;
            kern.rmsnorm_rows(&k, hd, &layer.attn_k_norm, eps, &mut kn)?;
            // RoPE (NEOX) per (position, head); single global base.
            kern.rope_rows(&mut qn, nq, &rope)?;
            kern.rope_rows(&mut kn, nkv, &rope)?;
            kern.attention_texts(&qn, &kn, &v, &lengths, shape, &mut attn)?;
            kern.linear_packed(&attn, &layer.attn_output, &mut o)?;
            for i in 0..rows * h {
                hidden[i] += o[i];
            }

            // --- FFN sublayer (SwiGLU, pre-norm, no post-norm, [out][in]) ---
            kern.rmsnorm_rows(&hidden, h, &layer.ffn_norm, eps, &mut ffn_in)?;
            kern.linear_packed(&ffn_in, &layer.ffn_gate, &mut gate_buf)?;
            kern.linear_packed(&ffn_in, &layer.ffn_up, &mut up_buf)?;
            kern.silu_gate(&mut gate_buf, &up_buf)?;
            kern.linear_packed(&gate_buf, &layer.ffn_down, &mut mlp_out)?;
            for i in 0..rows * h {
                hidden[i] += mlp_out[i];
            }
        }

        kern.rmsnorm_rows(&hidden, h, &self.output_norm, eps, &mut norm)?;
        pool_texts(cfg.pooling, &norm, h, &lengths)
    }
}

// ---------------------------------------------------------------------------
// Device-resident (GPU) forward: weights uploaded once, every layer on-device,
// one read back at the end. Same shape as `gemma::embedding`'s.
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
        ffn_norm: DeviceTensor,
        ffn_gate: RowsWeight,
        ffn_up: RowsWeight,
        ffn_down: RowsWeight,
    }

    /// A Qwen3 embedder with all weights resident on the GPU.
    pub struct PplxEmbedGpu {
        config: PplxEmbedConfig,
        backend: CubeClKernelBackend,
        token_embd: Weights,
        output_norm: DeviceTensor,
        layers: Vec<GpuLayer>,
    }

    impl PplxEmbedGpu {
        /// Load the GGUF on CPU, then upload every weight to GPU ordinal 0.
        pub fn load_from_gguf(path: &std::path::Path) -> Result<Self> {
            Self::load_with_precision(path, Precision::F32)
        }

        /// [`Self::load_from_gguf`] with the linears in `precision`, unless the
        /// file has them in Q8_0. Those stay in 8 bits.
        pub fn load_with_precision(path: &std::path::Path, precision: Precision) -> Result<Self> {
            let cpu = PplxEmbedModel::load_from_gguf(path)?;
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
                    ffn_norm: up(&l.ffn_norm)?,
                    ffn_gate: place(&l.ffn_gate)?,
                    ffn_up: place(&l.ffn_up)?,
                    ffn_down: place(&l.ffn_down)?,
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

        pub fn config(&self) -> &PplxEmbedConfig {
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
                self.config.pooling.check(text)?;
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
            let hidden = b.upload(&gather_rows(&self.token_embd, h, 1.0, texts)?)?;
            let (cos, sin) = rope_tables(hd, &lengths, cfg.rope_freq_base);
            let (cos, sin) = (b.upload(&cos)?, b.upload(&sin)?);

            let norm = b.alloc(rows * h)?;
            let q = b.alloc(rows * q_dim)?;
            let k = b.alloc(rows * kv_dim)?;
            let v = b.alloc(rows * kv_dim)?;
            let qn = b.alloc(rows * q_dim)?;
            let kn = b.alloc(rows * kv_dim)?;
            let attn = b.alloc(rows * q_dim)?;
            let o = b.alloc(rows * h)?;
            let gate = b.alloc(rows * f)?;
            let up = b.alloc(rows * f)?;

            for layer in &self.layers {
                // Attention.
                b.rmsnorm_rows_d(&hidden, h, &layer.attn_norm, eps, &norm)?;
                b.linear_rows_d(&norm, &layer.attn_q, &q)?;
                b.linear_rows_d(&norm, &layer.attn_k, &k)?;
                b.linear_rows_d(&norm, &layer.attn_v, &v)?;
                b.rmsnorm_rows_d(&q, hd, &layer.attn_q_norm, eps, &qn)?;
                b.rmsnorm_rows_d(&k, hd, &layer.attn_k_norm, eps, &kn)?;
                b.rope_tables_d(&qn, &cos, &sin, hd, nq)?;
                b.rope_tables_d(&kn, &cos, &sin, hd, nkv)?;
                b.attention_full_d(&qn, &kn, &v, &spans, shape, &attn)?;
                b.linear_rows_d(&attn, &layer.attn_output, &o)?;
                b.add_inplace_d(&hidden, &o)?;
                // SwiGLU.
                b.rmsnorm_rows_d(&hidden, h, &layer.ffn_norm, eps, &norm)?;
                b.linear_rows_d(&norm, &layer.ffn_gate, &gate)?;
                b.linear_rows_d(&norm, &layer.ffn_up, &up)?;
                b.silu_gate_d(&gate, &up)?;
                b.linear_rows_d(&gate, &layer.ffn_down, &o)?;
                b.add_inplace_d(&hidden, &o)?;
            }

            b.rmsnorm_rows_d(&hidden, h, &self.output_norm, eps, &norm)?;
            pool_texts(cfg.pooling, &norm.to_host_owned()?, h, &lengths)
        }
    }
}

#[cfg(feature = "_gpu")]
pub use gpu::PplxEmbedGpu;

#[cfg(test)]
mod tests {
    use super::*;

    /// See the test of the same name in `gemma::embedding`.
    #[test]
    #[ignore = "requires OCELOTL_PPLX_GGUF + OCELOTL_BENCH_TOKENS + OCELOTL_EMBED_OUT"]
    fn dump_embeddings_for_parity() {
        let gguf = std::env::var("OCELOTL_PPLX_GGUF").expect("set OCELOTL_PPLX_GGUF");
        let path = std::path::Path::new(&gguf);
        #[cfg(feature = "_gpu")]
        if std::env::var("OCELOTL_EMBED_GPU").is_ok() {
            let model =
                PplxEmbedGpu::load_with_precision(path, crate::embedding::bench_precision())
                    .expect("GPU load");
            return crate::embedding::dump_for_parity(|t| model.embed_batch(t));
        }
        let model = PplxEmbedModel::load_from_gguf(path).expect("load");
        crate::embedding::dump_for_parity(|t| model.embed_batch(t));
    }

    #[test]
    #[ignore = "requires OCELOTL_PPLX_GGUF; dumps an embedding for external cosine vs llama-embedding"]
    fn pplx_embed_dump_embedding() {
        let gguf = std::env::var("OCELOTL_PPLX_GGUF")
            .expect("set OCELOTL_PPLX_GGUF to the pplx-embed F16 GGUF");
        let model = PplxEmbedModel::load_from_gguf(std::path::Path::new(&gguf))
            .expect("pplx-embed must load");
        // Token IDs come from `llama-tokenize` on the prompt (Qwen3: add_bos=false).
        // Override with OCELOTL_PPLX_TOKENS="151643 ..." to drive any prompt.
        let tok_str = std::env::var("OCELOTL_PPLX_TOKENS").expect("set OCELOTL_PPLX_TOKENS");
        let toks: Vec<TokenId> = tok_str
            .split_whitespace()
            .map(|x| TokenId(x.parse().expect("token id must be u32")))
            .collect();
        let emb = model.embed(&toks).expect("embed must run");
        assert_eq!(emb.len(), model.config().embedding_length);
        eprintln!(
            "PPLX_EMB {}",
            emb.iter()
                .map(|x| format!("{x:.6}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }

    /// Every text of the file as one call.
    #[cfg(feature = "_gpu")]
    #[test]
    #[ignore = "requires OCELOTL_PPLX_GGUF + OCELOTL_BENCH_TOKENS + a GPU"]
    fn pplx_embed_gpu_bench() {
        let gguf = std::env::var("OCELOTL_PPLX_GGUF").expect("set OCELOTL_PPLX_GGUF");
        let model = PplxEmbedGpu::load_with_precision(
            std::path::Path::new(&gguf),
            crate::embedding::bench_precision(),
        )
        .expect("GPU load");
        crate::embedding::time_embeds("PPLX_GPU_BENCH", |t| model.embed_batch(t));
    }

    /// Every text of the file as one call.
    #[test]
    #[ignore = "requires OCELOTL_PPLX_GGUF + OCELOTL_BENCH_TOKENS"]
    fn pplx_embed_bench() {
        let gguf = std::env::var("OCELOTL_PPLX_GGUF").expect("set OCELOTL_PPLX_GGUF");
        let model = PplxEmbedModel::load_from_gguf(std::path::Path::new(&gguf)).expect("load");
        crate::embedding::time_embeds("PPLX_BENCH", |t| model.embed_batch(t));
    }
}
