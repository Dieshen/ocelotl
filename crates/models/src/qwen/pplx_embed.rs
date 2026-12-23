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
use std::sync::Arc;

use ocelotl_core::{OcelotlError, Result, RuntimeError, TokenId};
use ocelotl_kernels::KernelBackend;
use ocelotl_kernels::attention::{
    scaled_dot_product_attention_bidirectional_with_scale, scaled_dot_product_attention_with_scale,
};
use ocelotl_kernels::mlp::silu_inplace;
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
    attn_q: Vec<f32>,
    attn_k: Vec<f32>,
    attn_v: Vec<f32>,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    attn_output: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_down: Vec<f32>,
}

/// Harrier-OSS-v1-0.6b: the same Qwen3 block, run causally and pooled from the
/// last token. The GGUF says which; see the module docs.
pub type Harrier06bModel = PplxEmbedModel;

/// A loaded Qwen3 embedder. `embed` runs the model, pools and L2-normalizes.
pub struct PplxEmbedModel {
    config: PplxEmbedConfig,
    token_embd: Vec<f32>,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
    kernels: Arc<dyn KernelBackend>,
}

fn take(map: &mut BTreeMap<String, LoadedTensor>, name: &str) -> Result<Vec<f32>> {
    map.remove(name)
        .map(|t| t.values)
        .ok_or_else(|| rt(format!("pplx-embed GGUF missing tensor `{name}`")))
}

/// Take a 2D linear weight in the raw GGUF `[out_features][in_features]` layout,
/// validating its length. `linear_out_by_in` (and its AVX2 microkernel) consume
/// this layout directly — `out[o] = Σ_i x[i]·W[o,i]` — so no transpose is needed.
fn take_linear(
    map: &mut BTreeMap<String, LoadedTensor>,
    name: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<f32>> {
    let raw = take(map, name)?;
    if raw.len() != out_dim * in_dim {
        return Err(rt(format!(
            "pplx-embed tensor `{name}` len {} != out*in = {out_dim}*{in_dim}",
            raw.len()
        )));
    }
    Ok(raw)
}

impl PplxEmbedModel {
    /// Load a dense GGUF (F32, F16 or BF16).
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
        let loaded = load_gguf_tensors_f32(path, &names)?;
        let mut map: BTreeMap<String, LoadedTensor> =
            loaded.into_iter().map(|t| (t.name.clone(), t)).collect();

        let token_embd = take(&mut map, "token_embd.weight")?;
        let output_norm = take(&mut map, "output_norm.weight")?;
        let h = config.embedding_length;
        let hd = config.head_dim;
        let q_dim = config.head_count * hd;
        let kv_dim = config.head_count_kv * hd;
        let f = config.feed_forward_length;
        let mut layers = Vec::with_capacity(config.block_count);
        for il in 0..config.block_count {
            let g = |s: &str| format!("blk.{il}.{s}.weight");
            layers.push(Layer {
                attn_norm: take(&mut map, &g("attn_norm"))?,
                attn_q: take_linear(&mut map, &g("attn_q"), q_dim, h)?,
                attn_k: take_linear(&mut map, &g("attn_k"), kv_dim, h)?,
                attn_v: take_linear(&mut map, &g("attn_v"), kv_dim, h)?,
                attn_q_norm: take(&mut map, &g("attn_q_norm"))?,
                attn_k_norm: take(&mut map, &g("attn_k_norm"))?,
                attn_output: take_linear(&mut map, &g("attn_output"), h, q_dim)?,
                ffn_norm: take(&mut map, &g("ffn_norm"))?,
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
        let cfg = &self.config;
        let seq = tokens.len();
        cfg.pooling.check(tokens)?;
        let h = cfg.embedding_length;
        let hd = cfg.head_dim;
        let nq = cfg.head_count;
        let nkv = cfg.head_count_kv;
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let f = cfg.feed_forward_length;
        let eps = cfg.rms_norm_eps;
        let theta = cfg.rope_freq_base;
        let attn_scale = 1.0_f32 / (hd as f32).sqrt();

        // Token embedding — no Gemma-style √n_embd scaling for Qwen.
        let mut hidden = vec![0.0_f32; seq * h];
        for (pos, tok) in tokens.iter().enumerate() {
            let src = (tok.0 as usize) * h;
            if src + h > self.token_embd.len() {
                return Err(rt(format!("token id {} out of vocab range", tok.0)));
            }
            hidden[pos * h..pos * h + h].copy_from_slice(&self.token_embd[src..src + h]);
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
        let mut ffn_in = vec![0.0_f32; seq * h];
        let mut gate_buf = vec![0.0_f32; seq * f];
        let mut up_buf = vec![0.0_f32; seq * f];
        let mut mlp_out = vec![0.0_f32; seq * h];

        for layer in &self.layers {
            // --- attention sublayer (pre-norm, no post-norm) ---
            // Projections use `linear_out_by_in` on the raw GGUF [out][in]
            // weights so the AVX2 microkernel applies.
            rmsnorm(&hidden, seq, h, &layer.attn_norm, eps, &mut norm)?;
            let kern = self.kernels.as_ref();
            kern.linear_out_by_in(&norm, seq, h, &layer.attn_q, q_dim, None, &mut q)?;
            kern.linear_out_by_in(&norm, seq, h, &layer.attn_k, kv_dim, None, &mut k)?;
            kern.linear_out_by_in(&norm, seq, h, &layer.attn_v, kv_dim, None, &mut v)?;
            // QK-norm: per-head RMSNorm over head_dim, weight shared across heads.
            rmsnorm(&q, seq * nq, hd, &layer.attn_q_norm, eps, &mut qn)?;
            rmsnorm(&k, seq * nkv, hd, &layer.attn_k_norm, eps, &mut kn)?;
            // RoPE (NEOX) per (position, head); single global base.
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
            let attend = if cfg.causal {
                scaled_dot_product_attention_with_scale
            } else {
                scaled_dot_product_attention_bidirectional_with_scale
            };
            attend(&qn, &kn, &v, seq, nq, nkv, hd, attn_scale, &mut attn)?;
            kern.linear_out_by_in(&attn, seq, q_dim, &layer.attn_output, h, None, &mut o)?;
            for i in 0..seq * h {
                hidden[i] += o[i];
            }

            // --- FFN sublayer (SwiGLU, pre-norm, no post-norm, [out][in]) ---
            rmsnorm(&hidden, seq, h, &layer.ffn_norm, eps, &mut ffn_in)?;
            kern.linear_out_by_in(&ffn_in, seq, h, &layer.ffn_gate, f, None, &mut gate_buf)?;
            kern.linear_out_by_in(&ffn_in, seq, h, &layer.ffn_up, f, None, &mut up_buf)?;
            silu_inplace(&mut gate_buf);
            for (g, u) in gate_buf.iter_mut().zip(up_buf.iter()) {
                *g *= *u;
            }
            kern.linear_out_by_in(&gate_buf, seq, f, &layer.ffn_down, h, None, &mut mlp_out)?;
            for i in 0..seq * h {
                hidden[i] += mlp_out[i];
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
// Device-resident (GPU) forward: weights uploaded once, every layer on-device,
// one read back at the end. Same shape as `gemma::embedding`'s.
// ---------------------------------------------------------------------------
#[cfg(feature = "_gpu")]
mod gpu {
    use super::*;
    use crate::embedding::rope_tables;
    use ocelotl_kernels::cubecl_backend::CausalAttentionShape;
    use ocelotl_kernels::{CubeClKernelBackend, DeviceTensor};

    struct GpuLayer {
        attn_norm: DeviceTensor,
        attn_q: DeviceTensor,
        attn_k: DeviceTensor,
        attn_v: DeviceTensor,
        attn_q_norm: DeviceTensor,
        attn_k_norm: DeviceTensor,
        attn_output: DeviceTensor,
        ffn_norm: DeviceTensor,
        ffn_gate: DeviceTensor,
        ffn_up: DeviceTensor,
        ffn_down: DeviceTensor,
    }

    /// A Qwen3 embedder with all weights resident on the GPU.
    pub struct PplxEmbedGpu {
        config: PplxEmbedConfig,
        backend: CubeClKernelBackend,
        token_embd: Vec<f32>,
        output_norm: DeviceTensor,
        layers: Vec<GpuLayer>,
    }

    impl PplxEmbedGpu {
        /// Load the GGUF on CPU, then upload every weight to GPU ordinal 0.
        pub fn load_from_gguf(path: &std::path::Path) -> Result<Self> {
            let cpu = PplxEmbedModel::load_from_gguf(path)?;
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
                    ffn_norm: up(&l.ffn_norm)?,
                    ffn_gate: up(&l.ffn_gate)?,
                    ffn_up: up(&l.ffn_up)?,
                    ffn_down: up(&l.ffn_down)?,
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

        /// Device-resident [`PplxEmbedModel::embed`].
        pub fn embed(&self, tokens: &[TokenId]) -> Result<Vec<f32>> {
            let cfg = &self.config;
            cfg.pooling.check(tokens)?;
            let seq = tokens.len();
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

            let mut hidden_host = vec![0.0_f32; seq * h];
            for (pos, tok) in tokens.iter().enumerate() {
                let src = (tok.0 as usize) * h;
                if src + h > self.token_embd.len() {
                    return Err(rt(format!("token id {} out of vocab range", tok.0)));
                }
                hidden_host[pos * h..pos * h + h].copy_from_slice(&self.token_embd[src..src + h]);
            }
            let hidden = b.upload(&hidden_host)?;
            let (cos, sin) = rope_tables(hd, seq, cfg.rope_freq_base);
            let (cos, sin) = (b.upload(&cos)?, b.upload(&sin)?);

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
            let gate = b.alloc(seq * f)?;
            let up = b.alloc(seq * f)?;

            for layer in &self.layers {
                // Attention.
                b.rmsnorm_d(&hidden, seq, h, &layer.attn_norm, eps, &norm)?;
                b.linear_d(&norm, seq, h, &layer.attn_q, q_dim, None, &q)?;
                b.linear_d(&norm, seq, h, &layer.attn_k, kv_dim, None, &k)?;
                b.linear_d(&norm, seq, h, &layer.attn_v, kv_dim, None, &v)?;
                b.rmsnorm_d(&q, seq * nq, hd, &layer.attn_q_norm, eps, &qn)?;
                b.rmsnorm_d(&k, seq * nkv, hd, &layer.attn_k_norm, eps, &kn)?;
                b.rope_tables_d(&qn, &cos, &sin, hd, nq)?;
                b.rope_tables_d(&kn, &cos, &sin, hd, nkv)?;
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
                b.add_inplace_d(&hidden, &o)?;
                // SwiGLU.
                b.rmsnorm_d(&hidden, seq, h, &layer.ffn_norm, eps, &norm)?;
                b.linear_d(&norm, seq, h, &layer.ffn_gate, f, None, &gate)?;
                b.linear_d(&norm, seq, h, &layer.ffn_up, f, None, &up)?;
                b.silu_inplace_d(&gate)?;
                b.mul_inplace_d(&gate, &up)?;
                b.linear_d(&gate, seq, f, &layer.ffn_down, h, None, &o)?;
                b.add_inplace_d(&hidden, &o)?;
            }

            b.rmsnorm_d(&hidden, seq, h, &self.output_norm, eps, &norm)?;
            let normed = norm.to_host_owned()?;
            cfg.pooling
                .finish(&normed[cfg.pooling.first_row(seq) * h..], h)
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
            let model = PplxEmbedGpu::load_from_gguf(path).expect("GPU load");
            return crate::embedding::dump_for_parity(|t| model.embed(t));
        }
        let model = PplxEmbedModel::load_from_gguf(path).expect("load");
        crate::embedding::dump_for_parity(|t| model.embed(t));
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

    /// GPU counterpart of the bench below.
    #[cfg(feature = "_gpu")]
    #[test]
    #[ignore = "requires OCELOTL_PPLX_GGUF + OCELOTL_BENCH_TOKENS + a GPU"]
    fn pplx_embed_gpu_bench() {
        let gguf = std::env::var("OCELOTL_PPLX_GGUF").expect("set OCELOTL_PPLX_GGUF");
        let model = PplxEmbedGpu::load_from_gguf(std::path::Path::new(&gguf)).expect("GPU load");
        crate::embedding::time_embeds("PPLX_GPU_BENCH", |t| model.embed(t));
    }

    /// Load-once, time-many CPU throughput bench. `OCELOTL_BENCH_TOKENS` points
    /// at a file with one space-separated token-id line per prompt; the corpus
    /// is repeated to `OCELOTL_BENCH_ITERS` (default 200) embeds.
    #[test]
    #[ignore = "requires OCELOTL_PPLX_GGUF + OCELOTL_BENCH_TOKENS; CPU throughput bench"]
    fn pplx_embed_bench() {
        let gguf = std::env::var("OCELOTL_PPLX_GGUF").expect("set OCELOTL_PPLX_GGUF");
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
        let model =
            PplxEmbedModel::load_from_gguf(std::path::Path::new(&gguf)).expect("model must load");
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
            "PPLX_BENCH parallel={parallel} embeds={iters} elapsed_s={elapsed:.3} ms_per_embed={:.3} embeds_per_s={:.1} tokens_per_s={:.1}",
            elapsed / iters as f64 * 1000.0,
            iters as f64 / elapsed,
            total_tokens as f64 / elapsed,
        );
    }
}
