//! The `qwen35` text model, device-resident.
//!
//! The same layers as [`Qwen35Model`]'s in the GPU backend's operations, so that every
//! intermediate stays on the device. This is a second implementation of them: it is held
//! to the first, step by step, by `tests/qwen35_device.rs`.
//!
//! There is one way through a layer here too, for a prompt and for a written token.

use std::sync::Arc;

use ocelotl_kernels::cubecl_backend::{DeltaNetTensors, DeviceQueue, L2Norm, TextSpans, Turn};
use ocelotl_kernels::encoder::FullAttentionShape;
use ocelotl_kernels::{CubeClKernelBackend, DeviceTensor, KernelBackend};

use super::*;
use crate::gguf::device::{
    HostRope, Projection, RopeTables, limit_queue, output_logits, place_output, project,
    project_each, scaled_rows,
};

/// Tokens that one pass takes. Attention holds `heads x rows x (past + rows)` scores;
/// more tokens than this go in several passes.
const MAX_ROWS: usize = 1536;

struct DeviceDelta {
    qkv: Projection,
    gate: Projection,
    alpha: Projection,
    beta: Projection,
    out: Projection,
    conv: DeviceTensor,
    bias: DeviceTensor,
    decay: DeviceTensor,
    norm: DeviceTensor,
    /// Of the queries and keys, a head at a time.
    length: Arc<L2Norm>,
}

struct DeviceAttention {
    q_and_gate: Projection,
    k: Projection,
    v: Projection,
    out: Projection,
    q_norm: DeviceTensor,
    k_norm: DeviceTensor,
}

enum DeviceMixer {
    Delta(Box<DeviceDelta>),
    Attention(Box<DeviceAttention>),
}

struct DeviceLayer {
    norm: DeviceTensor,
    mixer: DeviceMixer,
    ffn_norm: DeviceTensor,
    ffn_gate: Projection,
    ffn_up: Projection,
    ffn_down: Projection,
}

/// What the layers of a [`Qwen35DeviceModel`] keep of the text so far, with room for
/// `capacity` tokens. Make it with [`Qwen35DeviceModel::new_state`]. As with
/// [`Qwen35State`], the way back to an earlier token is a copy from then:
/// [`Qwen35DeviceModel::copy_state`].
pub struct Qwen35DeviceState {
    tokens: usize,
    capacity: usize,
    layers: Vec<DeviceLayerState>,
    /// Everything that touches the state runs here, whichever thread asks: a step
    /// changes it in place, so the steps have to stay in order.
    queue: DeviceQueue,
}

enum DeviceLayerState {
    Delta {
        recent: DeviceTensor,
        matrices: DeviceTensor,
    },
    /// `[capacity][kv_heads * head_width]` each.
    Attention { k: DeviceTensor, v: DeviceTensor },
}

impl Qwen35DeviceState {
    /// Tokens read so far.
    pub fn len(&self) -> usize {
        self.tokens
    }

    pub fn is_empty(&self) -> bool {
        self.tokens == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

/// What the layers of one pass share.
struct Pass {
    rows: usize,
    /// Tokens before these.
    past: usize,
    spans: TextSpans,
    rope: RopeTables,
}

/// Called with each step's name and its values. The names are the CPU model's, but for
/// two steps that the device makes together: `queries_and_keys` and `rates`.
#[doc(hidden)]
pub type DeviceObserver<'a> = &'a mut dyn FnMut(&str, &DeviceTensor) -> Result<()>;

/// A [`Qwen35Model`] with its weights on the GPU, except the embedding table.
pub struct Qwen35DeviceModel {
    config: Qwen35Config,
    backend: CubeClKernelBackend,
    embedding: GgufMatrix,
    layers: Vec<DeviceLayer>,
    output_norm: DeviceTensor,
    output: Vec<Projection>,
}

impl std::fmt::Debug for Qwen35DeviceModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen35DeviceModel")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl Qwen35DeviceModel {
    /// Move `model`'s weights to the GPU. The host copies are dropped as each layer is
    /// placed.
    ///
    /// On CUDA, and on Vulkan and ROCm cards without tensor cores, more than 8 tokens at
    /// once multiply the Q4_K and Q6_K layers in signed bytes; the output matrix, written
    /// tokens and other formats are not rounded.
    pub fn place(model: Qwen35Model, backend: CubeClKernelBackend) -> Result<Self> {
        let b = backend.clone();
        b.place_for_good(|| Self::place_weights(model, backend, true))
    }

    /// [`Self::place`] without the signed bytes, so that a prompt and written tokens go
    /// through the same arithmetic. For tests.
    #[doc(hidden)]
    pub fn place_unrounded(model: Qwen35Model, backend: CubeClKernelBackend) -> Result<Self> {
        let b = backend.clone();
        b.place_for_good(|| Self::place_weights(model, backend, false))
    }

    fn place_weights(
        model: Qwen35Model,
        backend: CubeClKernelBackend,
        round: bool,
    ) -> Result<Self> {
        let Qwen35Model {
            config,
            embedding,
            layers,
            output_norm,
            output,
            ..
        } = model;
        let b = &backend;
        let place = |matrix: &GgufMatrix| Projection::place(b, matrix, round);
        let length = Arc::new(b.place_l2_norm(config.delta.width)?);
        let layers = layers
            .into_iter()
            .map(|layer| {
                let mixer = match &layer.mixer {
                    Mixer::Delta(w) => DeviceMixer::Delta(Box::new(DeviceDelta {
                        qkv: place(&w.qkv)?,
                        gate: place(&w.gate)?,
                        alpha: place(&w.alpha)?,
                        beta: place(&w.beta)?,
                        out: place(&w.out)?,
                        conv: b.upload(&w.conv)?,
                        bias: b.upload(&w.bias)?,
                        decay: b.upload(&w.decay)?,
                        norm: b.upload(&w.norm)?,
                        length: length.clone(),
                    })),
                    Mixer::Attention(w) => DeviceMixer::Attention(Box::new(DeviceAttention {
                        q_and_gate: place(&w.q_and_gate)?,
                        k: place(&w.k)?,
                        v: place(&w.v)?,
                        out: place(&w.out)?,
                        q_norm: b.upload(&w.q_norm)?,
                        k_norm: b.upload(&w.k_norm)?,
                    })),
                };
                Ok(DeviceLayer {
                    norm: b.upload(&layer.norm)?,
                    mixer,
                    ffn_norm: b.upload(&layer.ffn_norm)?,
                    ffn_gate: place(&layer.ffn_gate)?,
                    ffn_up: place(&layer.ffn_up)?,
                    ffn_down: place(&layer.ffn_down)?,
                })
            })
            .collect::<Result<_>>()?;
        let head = output.as_ref().unwrap_or(&embedding);
        let output = match head {
            GgufMatrix::Quantized(kind, table) => {
                place_output(b, kind, table.bytes(), table.row_count(), table.row_len())?
            }
            GgufMatrix::Dense { .. } => vec![place(head)?],
        };
        Ok(Self {
            output_norm: b.upload(&output_norm)?,
            output,
            layers,
            embedding,
            config,
            backend,
        })
    }

    pub fn config(&self) -> &Qwen35Config {
        &self.config
    }

    #[doc(hidden)]
    pub fn backend(&self) -> &CubeClKernelBackend {
        &self.backend
    }

    /// The state before the first token of a text of up to `capacity`.
    pub fn new_state(&self, capacity: usize) -> Result<Qwen35DeviceState> {
        if capacity == 0 || capacity > self.config.context_length {
            let message = format!(
                "{capacity} tokens, of 1 to the model's {}",
                self.config.context_length
            );
            return Err(refused("capacity", message));
        }
        let layers = self.config.recurrent.iter();
        Ok(Qwen35DeviceState {
            tokens: 0,
            capacity,
            layers: layers
                .map(|&recurrent| self.new_layer_state(recurrent, capacity))
                .collect::<Result<_>>()?,
            queue: DeviceQueue::current(),
        })
    }

    fn new_layer_state(&self, recurrent: bool, capacity: usize) -> Result<DeviceLayerState> {
        let (cfg, b) = (&self.config, &self.backend);
        Ok(if recurrent {
            let recent = (cfg.conv_kernel - 1) * cfg.delta_channels();
            DeviceLayerState::Delta {
                recent: b.zeros_d(recent)?,
                matrices: b.zeros_d(cfg.delta.state_len())?,
            }
        } else {
            let len = capacity * cfg.kv_heads * cfg.head_width;
            DeviceLayerState::Attention {
                k: b.alloc(len)?,
                v: b.alloc(len)?,
            }
        })
    }

    /// A state of its own that goes on from where `state` is now.
    pub fn copy_state(&self, state: &Qwen35DeviceState) -> Result<Qwen35DeviceState> {
        let (cfg, b) = (&self.config, &self.backend);
        self.check_state(state)?;
        let layers = state.queue.run(|| {
            let layers = state.layers.iter().map(|layer| {
                Ok(match layer {
                    DeviceLayerState::Delta { recent, matrices } => DeviceLayerState::Delta {
                        recent: b.rows_from_d(recent, cfg.delta_channels(), 0)?,
                        matrices: b.rows_from_d(matrices, cfg.delta.width, 0)?,
                    },
                    DeviceLayerState::Attention { k, v } => {
                        let row = cfg.kv_heads * cfg.head_width;
                        DeviceLayerState::Attention {
                            k: b.rows_from_d(k, row, 0)?,
                            v: b.rows_from_d(v, row, 0)?,
                        }
                    }
                })
            });
            layers.collect::<Result<_>>()
        })?;
        Ok(Qwen35DeviceState {
            layers,
            tokens: state.tokens,
            capacity: state.capacity,
            queue: state.queue,
        })
    }

    fn check_state(&self, state: &Qwen35DeviceState) -> Result<()> {
        if state.layers.len() == self.layers.len() {
            return Ok(());
        }
        let message = "not a state of this model, or lost in a failed step";
        Err(refused("state", message.to_string()))
    }

    /// Read `tokens` on from `state`, and return the logits after each of them from the
    /// `first`th on, as [`Qwen35Model::extend`] does. If the device fails, the state is
    /// lost, and says so when it is used again.
    pub fn extend(
        &self,
        state: &mut Qwen35DeviceState,
        tokens: &[TokenId],
        first: usize,
    ) -> Result<Vec<f32>> {
        self.check_state(state)?;
        self.config.check_tokens(tokens, first, state.tokens)?;
        if tokens.len() > state.capacity - state.tokens {
            let message = format!(
                "{} tokens after {} in a state for {}",
                tokens.len(),
                state.tokens,
                state.capacity
            );
            return Err(refused("tokens", message));
        }
        let layers = std::mem::take(&mut state.layers);
        let logits = state
            .queue
            .run(|| self.read(&layers, state.tokens, tokens, first))?;
        state.layers = layers;
        state.tokens += tokens.len();
        Ok(logits)
    }

    fn read(
        &self,
        kept: &[DeviceLayerState],
        mut past: usize,
        tokens: &[TokenId],
        first: usize,
    ) -> Result<Vec<f32>> {
        let b = &self.backend;
        let mut logits = Vec::new();
        let mut before = 0;
        for part in tokens.chunks(MAX_ROWS) {
            let hidden = self.embed(part)?;
            let pass = self.pass(past, part.len())?;
            for (index, kept) in kept.iter().enumerate() {
                self.layer(index, &hidden, &pass, kept, &mut |_, _| Ok(()))?;
                limit_queue(b, index, part.len())?;
            }
            past += part.len();
            let skipped = first.saturating_sub(before);
            before += part.len();
            if skipped < part.len() {
                logits.extend(self.logits(&hidden, part.len(), skipped)?);
            }
        }
        Ok(logits)
    }

    fn embed(&self, tokens: &[TokenId]) -> Result<DeviceTensor> {
        match &self.embedding {
            GgufMatrix::Quantized(_, table) => scaled_rows(&self.backend, table, tokens, 1.0),
            dense => {
                let mut rows = Vec::with_capacity(tokens.len() * self.config.embedding_length);
                for token in tokens {
                    dense.row_into(token.0 as usize, &mut rows)?;
                }
                self.backend.upload(&rows)
            }
        }
    }

    fn pass(&self, past: usize, rows: usize) -> Result<Pass> {
        let (cfg, b) = (&self.config, &self.backend);
        let rope = HostRope::new(cfg.rope_width, past..past + rows, cfg.rope_freq_base, None)?;
        Ok(Pass {
            rows,
            past,
            spans: b.text_spans_after(rows, past)?,
            rope: rope.upload(b, 0, rows)?,
        })
    }

    fn norm(&self, x: &DeviceTensor, weight: &DeviceTensor, eps: f32) -> Result<DeviceTensor> {
        let out = self.backend.alloc(x.len())?;
        self.backend
            .rmsnorm_rows_d(x, weight.len(), weight, eps, &out)?;
        Ok(out)
    }

    /// The logits of rows `first..rows` of the last layer's output.
    fn logits(&self, hidden: &DeviceTensor, rows: usize, first: usize) -> Result<Vec<f32>> {
        let (cfg, b) = (&self.config, &self.backend);
        let wanted = b.rows_from_d(hidden, cfg.embedding_length, first)?;
        let normed = self.norm(&wanted, &self.output_norm, cfg.rms_norm_eps)?;
        output_logits(b, &self.output, &normed, rows - first, cfg.vocab)
    }

    /// One layer: `hidden` holds a row a token and is changed.
    fn layer(
        &self,
        index: usize,
        hidden: &DeviceTensor,
        pass: &Pass,
        kept: &DeviceLayerState,
        see: DeviceObserver<'_>,
    ) -> Result<()> {
        let (b, eps) = (&self.backend, self.config.rms_norm_eps);
        let layer = &self.layers[index];
        let x = self.norm(hidden, &layer.norm, eps)?;
        see("attn_norm", &x)?;
        let mixed = match (&layer.mixer, kept) {
            (DeviceMixer::Delta(w), DeviceLayerState::Delta { recent, matrices }) => {
                self.delta(w, &x, pass, recent, matrices, see)?
            }
            (DeviceMixer::Attention(w), DeviceLayerState::Attention { k, v }) => {
                self.attention(w, &x, pass, k, v, see)?
            }
            _ => return Err(refused("state", "of another model".to_string())),
        };
        b.add_scale_inplace_d(hidden, &mixed, 1.0)?;
        see("attn_residual", hidden)?;

        let x = self.norm(hidden, &layer.ffn_norm, eps)?;
        see("attn_post_norm", &x)?;
        let wide = project_each(b, &x, pass.rows, &[&layer.ffn_gate, &layer.ffn_up])?;
        b.silu_gate_d(&wide[0], &wide[1])?;
        let out = project(b, &wide[0], pass.rows, &layer.ffn_down)?;
        see("ffn_out", &out)?;
        b.add_scale_inplace_d(hidden, &out, 1.0)?;
        see("l_out", hidden)
    }

    /// One layer alone, from the start of a text, on `hidden` as another program has it.
    #[doc(hidden)]
    pub fn layer_observed(
        &self,
        index: usize,
        hidden: &[f32],
        see: DeviceObserver<'_>,
    ) -> Result<()> {
        let rows = hidden.len() / self.config.embedding_length;
        let kept = self.new_layer_state(self.config.recurrent[index], rows)?;
        let hidden = self.backend.upload(hidden)?;
        self.layer(index, &hidden, &self.pass(0, rows)?, &kept, see)
    }

    fn delta(
        &self,
        w: &DeviceDelta,
        x: &DeviceTensor,
        pass: &Pass,
        recent: &DeviceTensor,
        matrices: &DeviceTensor,
        see: DeviceObserver<'_>,
    ) -> Result<DeviceTensor> {
        let (cfg, b, rows) = (&self.config, &self.backend, pass.rows);
        let shape = cfg.delta;
        let channels = cfg.delta_channels();
        let pairs = 2 * shape.key_heads * shape.width;

        let made = project_each(b, x, rows, &[&w.qkv, &w.gate, &w.alpha, &w.beta])?;
        let [mixed, z, alpha, beta] = made.as_slice() else {
            unreachable!("one for each weight");
        };
        see("linear_attn_qkv_mixed", mixed)?;
        see("z", z)?;
        let rates = b.alloc(2 * alpha.len())?;
        b.delta_net_rates_d(alpha, beta, &w.bias, &w.decay, &rates)?;
        see("rates", &rates)?;

        let qkv = b.alloc(mixed.len())?;
        b.causal_depthwise_silu_d(recent, mixed, &w.conv, channels, &qkv)?;
        b.keep_recent_rows_d(recent, mixed, channels)?;
        let both = b.alloc(rows * pairs)?;
        b.columns_d(&qkv, channels, 0, pairs, &both, None)?;
        let queries_and_keys = b.alloc(both.len())?;
        b.l2_normalize_rows_d(&both, &w.length, cfg.rms_norm_eps, &queries_and_keys)?;
        see("queries_and_keys", &queries_and_keys)?;
        let values = b.alloc(rows * cfg.delta_width())?;
        b.columns_d(&qkv, channels, pairs, cfg.delta_width(), &values, None)?;

        let out = b.alloc(values.len())?;
        let tokens = DeltaNetTensors {
            queries_and_keys: &queries_and_keys,
            values: &values,
            rates: &rates,
        };
        b.gated_delta_net_d(rows, shape, tokens, matrices, &out)?;
        see("attn_output", &out)?;
        let out = self.norm(&out, &w.norm, cfg.rms_norm_eps)?;
        b.silu_gate_d(z, &out)?;
        see("final_output", z)?;
        let out = project(b, z, rows, &w.out)?;
        see("linear_attn_out", &out)?;
        Ok(out)
    }

    fn attention(
        &self,
        w: &DeviceAttention,
        x: &DeviceTensor,
        pass: &Pass,
        keys: &DeviceTensor,
        values: &DeviceTensor,
        see: DeviceObserver<'_>,
    ) -> Result<DeviceTensor> {
        let (cfg, b, rows) = (&self.config, &self.backend, pass.rows);
        let (eps, width) = (cfg.rms_norm_eps, cfg.head_width);
        let made = project_each(b, x, rows, &[&w.q_and_gate, &w.k, &w.v])?;
        let [both, k, v] = made.as_slice() else {
            unreachable!("one for each weight");
        };
        see("Qcur_full", both)?;
        let half = |first: usize| -> Result<DeviceTensor> {
            let out = b.alloc(both.len() / 2)?;
            b.columns_d(both, 2 * width, first, width, &out, None)?;
            Ok(out)
        };
        let turn = |heads| {
            Some(Turn {
                cos: &pass.rope.cos,
                sin: &pass.rope.sin,
                heads,
                width: cfg.rope_width,
            })
        };
        let q = b.alloc(both.len() / 2)?;
        b.rmsnorm_into_d(&half(0)?, width, &w.q_norm, eps, turn(cfg.heads), &q, None)?;
        see("Qcur", &q)?;
        let after = Some(&pass.spans);
        b.rmsnorm_into_d(k, width, &w.k_norm, eps, turn(cfg.kv_heads), keys, after)?;
        see("Kcur", keys)?;
        let row = cfg.kv_heads * width;
        b.columns_d(v, row, 0, row, values, after)?;

        let out = b.alloc(q.len())?;
        let shape = FullAttentionShape {
            rows,
            past: pass.past,
            q_heads: cfg.heads,
            kv_heads: cfg.kv_heads,
            head_dim: width,
            causal: true,
            window: None,
            scale: 1.0 / (width as f32).sqrt(),
        };
        b.attention_full_d(&q, keys, values, &pass.spans, shape, &out)?;
        see("attn_pregate", &out)?;
        let gated = half(width)?;
        b.sigmoid_gate_d(&gated, &out)?;
        see("attn_gated", &gated)?;
        let out = project(b, &gated, rows, &w.out)?;
        see("attn_output", &out)?;
        Ok(out)
    }
}
