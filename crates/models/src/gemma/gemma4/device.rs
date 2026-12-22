//! The Gemma4 text model, device-resident.
//!
//! The same layer as [`Gemma4TextModel::prefill`], expressed in the GPU
//! backend's operations so every intermediate stays on the device. Weights are
//! placed once, still packed in their GGUF blocks. The two embedding tables
//! stay on the host: a prompt reads one row per token, and the per-layer table
//! is the largest tensor in the file.
//!
//! This is a second implementation of the layer. It is held to the first, layer
//! by layer on the real weights, by `tests/gemma4_device_layers.rs`, and as a
//! whole by the llama.cpp gate (docs/validation/parity.md).

use ocelotl_core::RuntimeError;
use ocelotl_kernels::cubecl_backend::{CausalAttentionShape, PackedFormat};
use ocelotl_kernels::rope::rope_tables_ggml;
use ocelotl_kernels::{CubeClKernelBackend, DeviceLinear, DeviceTensor, LinearWeight};
use rayon::prelude::*;

use super::*;

/// Longest prompt one pass accepts. Attention holds `heads x rows x rows`
/// scores, and one row of feed-forward cells is 40 of the 65,535 workgroups a
/// dispatch may have.
pub const MAX_PREFILL_ROWS: usize = 1536;

/// The output matrix is unpacked this many token rows at a time, so its
/// transient dense form stays a fraction of the whole table.
const LM_HEAD_ROWS: usize = 32_768;

struct DeviceLayer {
    attention: Gemma4LayerAttentionDims,
    /// Decides the head width and the RoPE tables. Not the same as having no
    /// window: a file may declare no window size at all.
    global: bool,
    window: Option<usize>,
    kv_source: Option<usize>,
    attn_norm: DeviceTensor,
    q: DeviceLinear,
    /// Absent on layers that read another layer's keys and values.
    kv: Option<DeviceKvProjections>,
    o: DeviceLinear,
    q_norm: DeviceTensor,
    attn_post_norm: DeviceTensor,
    ffn_norm: DeviceTensor,
    gate: DeviceLinear,
    up: DeviceLinear,
    down: DeviceLinear,
    ffn_post_norm: DeviceTensor,
    ple_gate: DeviceLinear,
    ple_proj: DeviceLinear,
    ple_post_norm: DeviceTensor,
    output_scale: f32,
}

struct DeviceKvProjections {
    k: DeviceLinear,
    v: DeviceLinear,
    k_norm: DeviceTensor,
    /// Values are normalized without a learned weight.
    v_norm: DeviceTensor,
}

/// Rotated keys and normalized values of one layer, `[seq][kv_heads * head_dim]`.
#[doc(hidden)]
pub struct DeviceKv {
    pub k: DeviceTensor,
    pub v: DeviceTensor,
}

struct RopeTables {
    cos: DeviceTensor,
    sin: DeviceTensor,
}

/// Per-prompt state shared by the layers.
#[doc(hidden)]
pub struct DevicePrompt {
    rows: usize,
    /// `[rows][block_count * embedding_length_per_layer_input]`.
    per_layer_inputs: DeviceTensor,
    global_rope: RopeTables,
    window_rope: RopeTables,
}

impl DevicePrompt {
    #[doc(hidden)]
    pub fn per_layer_inputs(&self) -> &DeviceTensor {
        &self.per_layer_inputs
    }
}

/// Sees each named intermediate of a layer, under the CPU trace's names
/// without the layer suffix.
#[doc(hidden)]
pub type StageObserver<'a> = dyn FnMut(&str, &DeviceTensor) -> Result<()> + 'a;

/// A [`Gemma4TextModel`] with its weights on the GPU.
pub struct Gemma4DeviceModel {
    config: Gemma4Config,
    backend: CubeClKernelBackend,
    layers: Vec<DeviceLayer>,
    token_embd_rows: GgufQuantizedRows,
    per_layer_token_embd_rows: GgufQuantizedRows,
    per_layer_model_proj: DeviceLinear,
    per_layer_proj_norm: DeviceTensor,
    rope_freqs: Vec<f32>,
    output_norm: DeviceTensor,
    lm_head: Vec<DeviceLinear>,
}

impl std::fmt::Debug for Gemma4DeviceModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gemma4DeviceModel")
            .field("layers", &self.layers.len())
            .field("quantization", &self.config.quantization)
            .finish_non_exhaustive()
    }
}

fn unsupported(what: &str) -> OcelotlError {
    invalid("gemma4.device", &format!("{what} has no GPU placement"))
}

/// Weights the file stores unpacked are multiplied in f32, not in f16 on tensor
/// cores. The per-layer gate is one, and it reads the hidden state before any
/// normalization, where nothing holds values below f16's 65,504.
fn exact(backend: &CubeClKernelBackend) -> CubeClKernelBackend {
    backend.clone().without_cmma()
}

/// Place one projection: packed when the model kept it packed, else its dense
/// `[in][out]` weights as f32.
fn place_projection(
    backend: &CubeClKernelBackend,
    native: Option<Gemma4NativeProjection>,
    dense_in_by_out: &[f32],
    out_features: usize,
    in_features: usize,
) -> Result<DeviceLinear> {
    match native {
        Some(p) => backend.place_packed_linear(
            packed_format(&p.kind)?,
            &p.data,
            p.output_features,
            p.input_features,
        ),
        None => exact(backend).place_linear(
            &LinearWeight::F32(transpose_2d(dense_in_by_out, in_features, out_features)),
            out_features,
            in_features,
        ),
    }
}

fn packed_format(kind: &Gemma4NativeProjectionKind) -> Result<PackedFormat> {
    match kind {
        Gemma4NativeProjectionKind::Q4K => Ok(PackedFormat::Q4K),
        Gemma4NativeProjectionKind::Q6K => Ok(PackedFormat::Q6K),
        Gemma4NativeProjectionKind::Q8_0 => Ok(PackedFormat::Q8_0),
        Gemma4NativeProjectionKind::Q5K => Err(unsupported("a Q5_K projection")),
    }
}

impl Gemma4DeviceModel {
    /// Move `model`'s weights to the GPU. The host copies are dropped as each
    /// is placed, except the two embedding tables. Only a quantization whose
    /// GPU logits passed the llama.cpp gate is accepted.
    pub fn place(model: Gemma4TextModel, backend: CubeClKernelBackend) -> Result<Self> {
        ensure_gpu_validated(&model.config.quantization)?;
        Self::place_unvalidated(model, backend)
    }

    /// [`Self::place`] without the quantization check, for the tests that
    /// decide what that check accepts.
    #[doc(hidden)]
    pub fn place_unvalidated(model: Gemma4TextModel, backend: CubeClKernelBackend) -> Result<Self> {
        let Gemma4TextModel {
            config,
            weights,
            native_text: mut native,
            ..
        } = model;
        let b = &backend;
        let (h, f) = (config.embedding_length, config.feed_forward_length);
        let epl = config.embedding_length_per_layer_input;
        let mut layers = Vec::with_capacity(config.block_count);
        for (i, w) in weights.layers.into_iter().enumerate() {
            let attention = gemma4_layer_attention_dims(&config, i, None)?;
            let kv_source = gemma4_shared_kv_source_layer(&config, i)?;
            let att = &mut native.attention;
            let kv = match kv_source {
                Some(_) => None,
                None => Some(DeviceKvProjections {
                    k: place_projection(
                        b,
                        att.attn_k[i].take(),
                        &w.attn_k_w,
                        attention.k_width,
                        h,
                    )?,
                    v: place_projection(
                        b,
                        att.attn_v[i].take(),
                        &w.attn_v_w,
                        attention.v_width,
                        h,
                    )?,
                    k_norm: b.upload(&w.attn_k_norm_w)?,
                    v_norm: b.upload(&vec![1.0; attention.key_length])?,
                }),
            };
            let global = gemma4_uses_global_attention(&config, i);
            layers.push(DeviceLayer {
                attention,
                global,
                window: config.attention_sliding_window.filter(|_| !global),
                kv_source,
                attn_norm: b.upload(&w.attn_norm_w)?,
                q: place_projection(b, att.attn_q[i].take(), &w.attn_q_w, attention.q_width, h)?,
                kv,
                o: place_projection(b, att.attn_o[i].take(), &w.attn_o_w, h, attention.q_width)?,
                q_norm: b.upload(&w.attn_q_norm_w)?,
                attn_post_norm: b.upload(&w.attn_post_norm_w)?,
                ffn_norm: b.upload(&w.ffn_norm_w)?,
                gate: place_projection(b, native.ffn_gate[i].take(), &w.ffn_gate_w, f, h)?,
                up: place_projection(b, native.ffn_up[i].take(), &w.ffn_up_w, f, h)?,
                down: place_projection(b, native.ffn_down[i].take(), &w.ffn_down_w, h, f)?,
                ffn_post_norm: b.upload(&w.ffn_post_norm_w)?,
                ple_gate: place_projection(
                    b,
                    native.per_layer_inp_gate[i].take(),
                    &w.per_layer_inp_gate_w,
                    epl,
                    h,
                )?,
                ple_proj: place_projection(
                    b,
                    native.per_layer_proj[i].take(),
                    &w.per_layer_proj_w,
                    h,
                    epl,
                )?,
                ple_post_norm: b.upload(&w.per_layer_post_norm_w)?,
                output_scale: w.layer_output_scale,
            });
        }

        let head = native
            .lm_head
            .take()
            .ok_or_else(|| unsupported("a dense output matrix"))?;
        let format = packed_format(&head.kind)?;
        let row_bytes = head.data.len() / head.output_features;
        let lm_head = head
            .data
            .chunks(LM_HEAD_ROWS * row_bytes)
            .map(|rows| {
                b.place_packed_linear(format, rows, rows.len() / row_bytes, head.input_features)
            })
            .collect::<Result<Vec<_>>>()?;
        let per_layer_proj: Vec<f32> = weights
            .per_layer_model_proj_bf16
            .iter()
            .map(|bits| f32::from_bits(u32::from(*bits) << 16))
            .collect();
        Ok(Self {
            token_embd_rows: native
                .token_embd_rows
                .ok_or_else(|| unsupported("a dense token embedding"))?,
            per_layer_token_embd_rows: native
                .per_layer_token_embd_rows
                .ok_or_else(|| unsupported("a dense per-layer token embedding"))?,
            per_layer_model_proj: exact(b).place_linear(
                &LinearWeight::F32(per_layer_proj),
                config.block_count * epl,
                h,
            )?,
            per_layer_proj_norm: b.upload(&weights.per_layer_proj_norm_w)?,
            rope_freqs: weights.rope_freqs,
            output_norm: b.upload(&weights.output_norm_w)?,
            lm_head,
            layers,
            config,
            backend,
        })
    }

    pub fn config(&self) -> &Gemma4Config {
        &self.config
    }

    #[doc(hidden)]
    pub fn backend(&self) -> &CubeClKernelBackend {
        &self.backend
    }

    /// Logits after the last token, `[vocab]`.
    pub fn prefill(&self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        self.prefill_logits_from(tokens, tokens.len().saturating_sub(1))
    }

    /// See [`Gemma4TextModel::prefill_logits_from`].
    pub fn prefill_logits_from(
        &self,
        tokens: &[TokenId],
        first_position: usize,
    ) -> Result<Vec<f32>> {
        validate_prompt_tokens(&self.config, tokens)?;
        if tokens.len() > MAX_PREFILL_ROWS {
            return Err(OcelotlError::InvalidRequest(InvalidRequestError {
                field: "tokens".to_string(),
                message: format!(
                    "{} tokens in one GPU pass, at most {MAX_PREFILL_ROWS}",
                    tokens.len()
                ),
            }));
        }
        validate_first_position(tokens, first_position)?;
        let (hidden, prompt) = self.start(tokens)?;
        let mut kv: Vec<Option<DeviceKv>> = Vec::with_capacity(self.layers.len());
        for index in 0..self.layers.len() {
            let source = self.layers[index]
                .kv_source
                .and_then(|source| kv[source].as_ref());
            let produced = self.layer(index, &hidden, &prompt, source, &mut |_, _| Ok(()))?;
            kv.push(produced);
        }
        self.logits(&hidden, tokens.len(), first_position)
    }

    /// The scaled token embeddings and the state every layer reads.
    #[doc(hidden)]
    pub fn start(&self, tokens: &[TokenId]) -> Result<(DeviceTensor, DevicePrompt)> {
        let cfg = &self.config;
        let b = &self.backend;
        let (rows, h) = (tokens.len(), cfg.embedding_length);
        let epl = cfg.embedding_length_per_layer_input;
        let hidden = b.upload(&scaled_rows(
            &self.token_embd_rows,
            tokens,
            (h as f32).sqrt(),
        )?)?;

        let width = cfg.block_count * epl;
        let projected = b.alloc(rows * width)?;
        b.linear_placed_d(&hidden, rows, &self.per_layer_model_proj, None, &projected)?;
        b.scale_inplace_d(&projected, 1.0 / (h as f32).sqrt())?;
        let per_layer_inputs = b.alloc(rows * width)?;
        b.rmsnorm_d(
            &projected,
            rows * cfg.block_count,
            epl,
            &self.per_layer_proj_norm,
            cfg.rms_norm_eps,
            &per_layer_inputs,
        )?;
        let token_inputs = b.upload(&scaled_rows(
            &self.per_layer_token_embd_rows,
            tokens,
            (epl as f32).sqrt(),
        )?)?;
        b.add_inplace_d(&per_layer_inputs, &token_inputs)?;
        b.scale_inplace_d(&per_layer_inputs, 1.0 / 2.0_f32.sqrt())?;

        let rope = |head_dim, theta, factors| -> Result<RopeTables> {
            let (cos, sin) = rope_tables_ggml(head_dim, rows, theta, factors)?;
            Ok(RopeTables {
                cos: b.upload(&cos)?,
                sin: b.upload(&sin)?,
            })
        };
        // Global layers use rope_freqs, SWA layers none, as llama.cpp does.
        let global_rope = rope(
            cfg.attention_key_length,
            cfg.rope_freq_base,
            Some(self.rope_freqs.as_slice()),
        )?;
        let window_rope = rope(cfg.attention_key_length_swa, cfg.rope_freq_base_swa, None)?;
        Ok((
            hidden,
            DevicePrompt {
                rows,
                per_layer_inputs,
                global_rope,
                window_rope,
            },
        ))
    }

    /// The layer whose keys and values layer `index` reads, if not its own.
    #[doc(hidden)]
    pub fn kv_source(&self, index: usize) -> Option<usize> {
        self.layers[index].kv_source
    }

    /// Run one layer on `hidden` in place. Returns the keys and values it
    /// produced, unless it reads `shared_kv`.
    #[doc(hidden)]
    pub fn layer(
        &self,
        index: usize,
        hidden: &DeviceTensor,
        prompt: &DevicePrompt,
        shared_kv: Option<&DeviceKv>,
        observe: &mut StageObserver<'_>,
    ) -> Result<Option<DeviceKv>> {
        let cfg = &self.config;
        let b = &self.backend;
        let layer = &self.layers[index];
        let (rows, eps) = (prompt.rows, cfg.rms_norm_eps);
        let (h, f) = (cfg.embedding_length, cfg.feed_forward_length);
        let epl = cfg.embedding_length_per_layer_input;
        let (q_heads, kv_heads) = (cfg.attention_head_count, cfg.attention_head_count_kv);
        let head_dim = layer.attention.key_length;
        let rope = if layer.global {
            &prompt.global_rope
        } else {
            &prompt.window_rope
        };
        let project = |x: &DeviceTensor, w: &DeviceLinear| project(b, x, rows, w);
        let norm = |x: &DeviceTensor, width, w: &DeviceTensor| -> Result<DeviceTensor> {
            let out = b.alloc(x.len())?;
            b.rmsnorm_d(x, x.len() / width, width, w, eps, &out)?;
            Ok(out)
        };

        let normed = norm(hidden, h, &layer.attn_norm)?;
        observe("attn_norm", &normed)?;
        let q = norm(&project(&normed, &layer.q)?, head_dim, &layer.q_norm)?;
        b.rope_tables_d(&q, &rope.cos, &rope.sin, head_dim, q_heads)?;
        observe("Qcur_pos", &q)?;
        let produced = match &layer.kv {
            Some(kv) => {
                let k = norm(&project(&normed, &kv.k)?, head_dim, &kv.k_norm)?;
                b.rope_tables_d(&k, &rope.cos, &rope.sin, head_dim, kv_heads)?;
                observe("Kcur_pos", &k)?;
                let v = norm(&project(&normed, &kv.v)?, head_dim, &kv.v_norm)?;
                observe("Vcur_normed", &v)?;
                Some(DeviceKv { k, v })
            }
            None => None,
        };
        let kv = produced.as_ref().or(shared_kv).ok_or_else(|| {
            invalid(
                "gemma4.attention.shared_kv_layers",
                &format!("layer {index} needs another layer's keys and values"),
            )
        })?;
        let attn = b.alloc(q.len())?;
        b.attention_causal_d(
            &q,
            &kv.k,
            &kv.v,
            CausalAttentionShape {
                rows,
                q_heads,
                kv_heads,
                head_dim,
                window: layer.window,
                scale: GEMMA4_TEXT_ATTENTION_SCALE,
            },
            &attn,
        )?;
        observe("kqv_out", &attn)?;
        let post = norm(&project(&attn, &layer.o)?, h, &layer.attn_post_norm)?;
        observe("attn_post_norm", &post)?;
        b.add_inplace_d(hidden, &post)?;
        observe("attn_out", hidden)?;

        let normed = norm(hidden, h, &layer.ffn_norm)?;
        observe("ffn_norm", &normed)?;
        let gate = project(&normed, &layer.gate)?;
        b.gelu_tanh_inplace_d(&gate)?;
        b.mul_inplace_d(&gate, &project(&normed, &layer.up)?)?;
        debug_assert_eq!(gate.len(), rows * f);
        let down = project(&gate, &layer.down)?;
        observe("ffn_out", &down)?;
        let post = norm(&down, h, &layer.ffn_post_norm)?;
        observe("ffn_post_norm", &post)?;
        b.add_inplace_d(hidden, &post)?;
        observe("pe_in", hidden)?;

        let gate = project(hidden, &layer.ple_gate)?;
        b.gelu_tanh_inplace_d(&gate)?;
        let stride = cfg.block_count * epl;
        b.mul_columns_inplace_d(&gate, rows, &prompt.per_layer_inputs, stride, index * epl)?;
        let post = norm(&project(&gate, &layer.ple_proj)?, h, &layer.ple_post_norm)?;
        observe("per_layer_embd_out", &post)?;
        b.add_inplace_d(hidden, &post)?;
        b.scale_inplace_d(hidden, layer.output_scale)?;
        observe("l_out", hidden)?;
        Ok(produced)
    }

    /// Logits of rows `first..rows` from the last layer's output.
    #[doc(hidden)]
    pub fn logits(&self, hidden: &DeviceTensor, rows: usize, first: usize) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let b = &self.backend;
        let (h, vocab) = (cfg.embedding_length, cfg.tokenizer_token_count);
        let normed = b.alloc(rows * h)?;
        b.rmsnorm_d(
            hidden,
            rows,
            h,
            &self.output_norm,
            cfg.rms_norm_eps,
            &normed,
        )?;
        let scored = rows - first;
        let normed = if first == 0 {
            normed
        } else {
            b.upload(&normed.to_host_owned()?[first * h..])?
        };
        let mut logits = vec![0.0_f32; scored * vocab];
        let mut column = 0;
        for part in &self.lm_head {
            let width = part.out_features();
            let out = project(b, &normed, scored, part)?;
            let values = out.to_host_owned()?;
            logits
                .par_chunks_mut(vocab)
                .zip(values.par_chunks(width))
                .for_each(|(row, part)| row[column..column + width].copy_from_slice(part));
            column += width;
        }
        // An activation past f16's range turns into NaN here and nowhere sooner.
        if !logits.par_iter().all(|logit| logit.is_finite()) {
            return Err(OcelotlError::Runtime(RuntimeError {
                message: "the GPU pass produced logits that are not finite".to_string(),
            }));
        }
        if let Some(cap) = cfg.final_logit_softcap {
            logits
                .par_iter_mut()
                .for_each(|logit| *logit = cap * (*logit / cap).tanh());
        }
        Ok(logits)
    }
}

/// `x` through `w`. Activations meeting Q8_0 weights are rounded to Q8_0 first,
/// as llama.cpp does and as `Q8_0Activations::QuantizedQ8_0` does on the CPU.
fn project(
    b: &CubeClKernelBackend,
    x: &DeviceTensor,
    rows: usize,
    w: &DeviceLinear,
) -> Result<DeviceTensor> {
    let out = b.alloc(rows * w.out_features())?;
    if w.kind() == PackedFormat::Q8_0.kind() {
        b.linear_placed_d(&b.round_to_q8_0_d(x)?, rows, w, None, &out)?;
    } else {
        b.linear_placed_d(x, rows, w, None, &out)?;
    }
    Ok(out)
}

/// The tokens' rows of a packed embedding table, times `scale`.
fn scaled_rows(table: &GgufQuantizedRows, tokens: &[TokenId], scale: f32) -> Result<Vec<f32>> {
    let width = table.row_len();
    let mut out = vec![0.0_f32; tokens.len() * width];
    out.par_chunks_mut(width)
        .zip(tokens)
        .try_for_each(|(dst, token)| -> Result<()> {
            let mut row = Vec::with_capacity(width);
            table.dequantize_row_into(token.0 as usize, &mut row)?;
            for (d, v) in dst.iter_mut().zip(row) {
                *d = v * scale;
            }
            Ok(())
        })?;
    Ok(out)
}
