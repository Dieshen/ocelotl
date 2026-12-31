//! The `qwen35` text model, device-resident.
//!
//! The same layers as [`Qwen35Model`]'s in the GPU backend's operations, so that every
//! intermediate stays on the device. This is a second implementation of them: it is held
//! to the first, step by step, by `tests/qwen35_device.rs`.
//!
//! There is one way through a layer here too, for a prompt and for a written token.

use ocelotl_kernels::cubecl_backend::{DeltaNetTensors, DeviceQueue, Recording, TextSpans, Turn};
use ocelotl_kernels::encoder::FullAttentionShape;
use ocelotl_kernels::{CubeClKernelBackend, DeviceTensor, KernelBackend};

use super::*;
use crate::gguf::device::{
    HostRope, Joined, Projection, RopeTables, Step, check_keep, gather_logits, limit_queue,
    new_model_id, output_logits, place_output, project, project_each, queue_logits, read_best,
    read_top, scaled_rows, tops,
};

/// Tokens that one pass takes. Attention holds `heads x rows x (past + rows)` scores;
/// more tokens than this go in several passes.
const MAX_ROWS: usize = 1536;

struct DeviceDelta {
    qkv: Projection,
    gate: Projection,
    /// The alphas of all heads, then the betas.
    alpha_beta: Joined,
    out: Projection,
    conv: DeviceTensor,
    bias: DeviceTensor,
    decay: DeviceTensor,
    norm: DeviceTensor,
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
    feed_forward: DeviceFeedForward,
}

struct DeviceSwiGlu {
    gate_up: Joined,
    down: Projection,
}

struct DeviceExperts {
    choice: Projection,
    /// One after the other, those of all experts.
    gate: Projection,
    up: Projection,
    down: Projection,
    shared: DeviceSwiGlu,
    shared_gate: Projection,
}

enum DeviceFeedForward {
    Dense(Box<DeviceSwiGlu>),
    Experts(Box<DeviceExperts>),
    HostExperts(Box<HostExperts>),
}

/// A layer whose many experts stay in the host's memory, and are worked out there.
struct HostExperts {
    routed: RoutedExperts,
    shared: DeviceSwiGlu,
    shared_gate: Projection,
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
    step: Step<RecordedStep>,
}

/// The launches from a token's inputs to its logits. They change the state they were
/// recorded with, in its own memory, as launching them does.
struct RecordedStep {
    /// The model whose weights it reads.
    model: u64,
    recording: Recording,
    /// Rewritten for every token.
    embedding: DeviceTensor,
    pass: Pass,
    /// What the device leaves: a part of the logits in each,
    logits: Vec<DeviceTensor>,
    /// and the largest of each group of them.
    tops: Vec<DeviceTensor>,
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

    /// Record what the device does for a single token and replay it for the next ones,
    /// in place of asking for each launch again. The logits are the same.
    ///
    /// Off by default. While the step is being recorded, some milliseconds once for each
    /// state, work of another thread fails if its queue shares a device stream with this
    /// one's ([`CubeClKernelBackend::record`]). A state that records holds on to about
    /// 50 MB more device memory (Qwen3.5-2B on CUDA), which matters if many are kept.
    pub fn record_steps(mut self) -> Self {
        self.step = Step::to_be_recorded();
        self
    }

    /// Whether single tokens are replayed by now, or why they cannot be.
    pub fn replays_steps(&self) -> std::result::Result<bool, &str> {
        self.step.replays()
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
    /// Not that of any other model of this process.
    id: u64,
    config: Qwen35Config,
    backend: CubeClKernelBackend,
    embedding: GgufMatrix,
    layers: Vec<DeviceLayer>,
    output_norm: DeviceTensor,
    output: Vec<Projection>,
    /// For the experts that stay on the host.
    host: SharedKernelBackend,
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
    /// once multiply the layers in signed bytes; the output matrix, written tokens, Q8_0,
    /// and Q5_K on CUDA are not rounded.
    pub fn place(model: Qwen35Model, backend: CubeClKernelBackend) -> Result<Self> {
        Self::place_part(model, backend, 0)
    }

    /// [`Self::place`], but the experts of the last `host_layers` layers stay in the
    /// host's memory, for a model that the device has no room for, and the kernels that
    /// `model` was loaded with work them out. The host waits for the device in each of
    /// those layers, and a step cannot be recorded.
    pub fn place_part(
        model: Qwen35Model,
        backend: CubeClKernelBackend,
        host_layers: usize,
    ) -> Result<Self> {
        Self::place_checked(model, backend, true, host_layers)
    }

    /// [`Self::place_part`] without the signed bytes, so that a prompt and written tokens
    /// go through the same arithmetic. For tests.
    #[doc(hidden)]
    pub fn place_part_unrounded(
        model: Qwen35Model,
        backend: CubeClKernelBackend,
        host_layers: usize,
    ) -> Result<Self> {
        Self::place_checked(model, backend, false, host_layers)
    }

    fn place_checked(
        model: Qwen35Model,
        backend: CubeClKernelBackend,
        round: bool,
        host_layers: usize,
    ) -> Result<Self> {
        let experts = matches!(model.config.feed_forward, FeedForward::Experts(_));
        if host_layers > if experts { model.config.layers } else { 0 } {
            let message = format!("{host_layers}, of a model without so many layers of experts");
            return Err(refused("host_layers", message));
        }
        let b = backend.clone();
        b.place_for_good(|| Self::place_weights(model, backend, round, host_layers))
    }

    fn place_weights(
        model: Qwen35Model,
        backend: CubeClKernelBackend,
        round: bool,
        host_layers: usize,
    ) -> Result<Self> {
        let Qwen35Model {
            kernels: host,
            config,
            embedding,
            layers,
            output_norm,
            output,
            ..
        } = model;
        let b = &backend;
        let place = |matrix: &GgufMatrix| Projection::place(b, matrix, round);
        let first_on_host = config.layers - host_layers;
        let layers = layers
            .into_iter()
            .enumerate()
            .map(|(index, layer)| {
                let mixer = match &layer.mixer {
                    Mixer::Delta(w) => DeviceMixer::Delta(Box::new(DeviceDelta {
                        qkv: place(&w.qkv)?,
                        gate: place(&w.gate)?,
                        alpha_beta: Joined::place(b, &[&w.alpha, &w.beta], round)?,
                        out: place(&w.out)?,
                        conv: b.upload(&w.conv)?,
                        bias: b.upload(&w.bias)?,
                        decay: b.upload(&w.decay)?,
                        norm: b.upload(&w.norm)?,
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
                let swiglu = |w: &SwiGlu| -> Result<_> {
                    Ok(DeviceSwiGlu {
                        gate_up: Joined::place(b, &[&w.gate, &w.up], round)?,
                        down: place(&w.down)?,
                    })
                };
                let feed_forward = match layer.feed_forward {
                    FeedForwardWeights::Dense(w) => DeviceFeedForward::Dense(Box::new(swiglu(&w)?)),
                    FeedForwardWeights::Experts(w) => {
                        let shared_gate = GgufMatrix::Dense {
                            input_features: config.embedding_length,
                            output_features: 1,
                            values: w.shared_gate.clone(),
                        };
                        let (shared, shared_gate) = (swiglu(&w.shared)?, place(&shared_gate)?);
                        // Their products are never rounded.
                        let place_all = |matrix| Projection::place(b, matrix, false);
                        if index >= first_on_host {
                            DeviceFeedForward::HostExperts(Box::new(HostExperts {
                                routed: w.routed,
                                shared,
                                shared_gate,
                            }))
                        } else {
                            DeviceFeedForward::Experts(Box::new(DeviceExperts {
                                choice: place(&w.routed.choice)?,
                                gate: place_all(&w.routed.experts.gate)?,
                                up: place_all(&w.routed.experts.up)?,
                                down: place_all(&w.routed.experts.down)?,
                                shared,
                                shared_gate,
                            }))
                        }
                    }
                };
                Ok(DeviceLayer {
                    norm: b.upload(&layer.norm)?,
                    mixer,
                    ffn_norm: b.upload(&layer.ffn_norm)?,
                    feed_forward,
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
            id: new_model_id(),
            output_norm: b.upload(&output_norm)?,
            output,
            layers,
            embedding,
            config,
            backend,
            host,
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
            step: Step::Launched,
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

    /// A state of its own that goes on from where `state` is now. It replays its steps if
    /// that one was asked to, from a recording of its own.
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
            step: match state.step {
                Step::Launched => Step::Launched,
                _ => Step::to_be_recorded(),
            },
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
        let (b, vocab) = (&self.backend, self.config.vocab);
        let mut logits = Vec::new();
        let replayed = self.extend_with(
            state,
            tokens,
            first,
            |step| gather_logits(1, vocab, |take| b.read_each_d(&step.logits, take)),
            &mut |normed, rows| {
                logits.extend(output_logits(b, &self.output, normed, rows, vocab)?);
                Ok(())
            },
        )?;
        Ok(replayed.unwrap_or(logits))
    }

    /// [`Self::extend`], but only the token with the largest logit after the last of
    /// `tokens`, the first of equals, and that logit. The device finds it, which spares it
    /// a wait while the host reads all of them.
    pub fn extend_top(
        &self,
        state: &mut Qwen35DeviceState,
        tokens: &[TokenId],
    ) -> Result<(TokenId, f32)> {
        let b = &self.backend;
        self.extend_last(
            state,
            tokens,
            |step| read_top(b, &step.tops),
            |logits| read_top(b, &tops(b, logits)?),
        )
    }

    /// [`Self::extend`], but only the `keep` tokens with the largest logits after the last
    /// of `tokens`, and those logits: the largest first, and of equals the first. For a
    /// sampler that looks at no others. `keep` is 1 to 1,024.
    pub fn extend_best(
        &self,
        state: &mut Qwen35DeviceState,
        tokens: &[TokenId],
        keep: usize,
    ) -> Result<Vec<(TokenId, f32)>> {
        // Before the state takes the tokens.
        check_keep(keep)?;
        let b = &self.backend;
        self.extend_last(
            state,
            tokens,
            |step| read_best(b, &step.logits, keep),
            |logits| read_best(b, logits, keep),
        )
    }

    /// Read `tokens`, then what `replayed` takes from a replayed step, or `launched` from
    /// the logits of the last row.
    fn extend_last<T>(
        &self,
        state: &mut Qwen35DeviceState,
        tokens: &[TokenId],
        replayed: impl FnOnce(&RecordedStep) -> Result<T>,
        launched: impl Fn(&[DeviceTensor]) -> Result<T>,
    ) -> Result<T> {
        let mut found = None;
        let last = tokens.len().saturating_sub(1);
        let made = self.extend_with(state, tokens, last, replayed, &mut |normed, _| {
            let logits = queue_logits(&self.backend, &self.output, normed)?;
            found = Some(launched(&logits)?);
            Ok(())
        })?;
        Ok(made.or(found).expect("the last row is one of them"))
    }

    /// Read `tokens`: by the recording if there is one for this, and then return what
    /// `replayed` takes from it, else launch by launch, with `launched` called for the
    /// normed rows from the `first` on, some at a time, and their number.
    fn extend_with<T>(
        &self,
        state: &mut Qwen35DeviceState,
        tokens: &[TokenId],
        first: usize,
        replayed: impl FnOnce(&RecordedStep) -> Result<T>,
        launched: &mut dyn FnMut(&DeviceTensor, usize) -> Result<()>,
    ) -> Result<Option<T>> {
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
        // Not put back after an error: the state is half changed.
        let layers = std::mem::take(&mut state.layers);
        let (past, step) = (state.tokens, &mut state.step);
        let made = state.queue.run(|| match tokens {
            [token] if self.replays(step, &layers, past, *token)? => {
                self.replay(step, past, *token, replayed).map(Some)
            }
            _ => self
                .launch(&layers, past, tokens, first, launched)
                .map(|()| None),
        })?;
        state.layers = layers;
        state.tokens += tokens.len();
        Ok(made)
    }

    /// Whether there is a recording of this model, once it is time for one.
    fn replays(
        &self,
        step: &mut Step<RecordedStep>,
        kept: &[DeviceLayerState],
        past: usize,
        token: TokenId,
    ) -> Result<bool> {
        match step {
            Step::RecordAfter(_) if self.host_layers() > 0 => {
                *step = Step::Refused("some of the experts are on the host".to_string());
            }
            Step::RecordAfter(0) => {
                *step = match self.record_step(kept, past, token)? {
                    Ok(step) => Step::Recorded(Box::new(step)),
                    Err(error) => Step::Refused(error.to_string()),
                };
            }
            Step::RecordAfter(more) => *more -= 1,
            _ => {}
        }
        Ok(matches!(step, Step::Recorded(step) if step.model == self.id))
    }

    /// One token, by the recording that [`Self::replays`] saw.
    fn replay<T>(
        &self,
        step: &mut Step<RecordedStep>,
        past: usize,
        token: TokenId,
        read: impl FnOnce(&RecordedStep) -> Result<T>,
    ) -> Result<T> {
        let Step::Recorded(step) = step else {
            unreachable!("only called for a recorded step");
        };
        let b = &self.backend;
        b.overwrite_d(&step.embedding, &self.embedding_values(&[token])?)?;
        step.pass.spans.move_to(past)?;
        step.pass.past = past;
        let rope = self.host_rope(past, 1)?;
        b.overwrite_d(&step.pass.rope.cos, &rope.cos)?;
        b.overwrite_d(&step.pass.rope.sin, &rope.sin)?;
        step.recording.replay()?;
        read(step)
    }

    /// Record the step that takes `token`, and leave the state before it: recording does
    /// the step once, and a replay will do it again. The outer error means that the state
    /// is lost, the inner one that there is no recording.
    fn record_step(
        &self,
        kept: &[DeviceLayerState],
        past: usize,
        token: TokenId,
    ) -> Result<Result<RecordedStep>> {
        let b = &self.backend;
        // The keys and values are written again to the same place, and need no copy.
        let before = kept
            .iter()
            .map(|layer| match layer {
                DeviceLayerState::Delta { recent, matrices } => {
                    let recent = b.rows_from_d(recent, self.config.delta_channels(), 0)?;
                    let matrices = b.rows_from_d(matrices, self.config.delta.width, 0)?;
                    Ok(Some([recent, matrices]))
                }
                DeviceLayerState::Attention { .. } => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        let made = self.record_launches(kept, past, token);
        for (layer, before) in kept.iter().zip(&before) {
            let (DeviceLayerState::Delta { recent, matrices }, Some(before)) = (layer, before)
            else {
                continue;
            };
            // Into the memory they have: the recording holds on to it.
            for (now, before) in [recent, matrices].into_iter().zip(before) {
                b.columns_d(before, before.len(), 0, before.len(), now, None)?;
            }
        }
        Ok(made)
    }

    fn record_launches(
        &self,
        kept: &[DeviceLayerState],
        past: usize,
        token: TokenId,
    ) -> Result<RecordedStep> {
        let b = &self.backend;
        let (embedding, pass) = (self.embed(&[token])?, self.pass(past, 1)?);
        let (recording, (logits, tops)) = b.record(|| {
            // The layers give this tensor new memory; the input has to keep its own.
            let hidden = b.share_d(&embedding)?;
            let normed = self.run_layers(&hidden, &pass, kept)?;
            let logits = queue_logits(b, &self.output, &normed)?;
            let tops = tops(b, &logits)?;
            Ok((logits, tops))
        })?;
        Ok(RecordedStep {
            model: self.id,
            recording,
            embedding,
            pass,
            logits,
            tops,
        })
    }

    fn launch(
        &self,
        kept: &[DeviceLayerState],
        mut past: usize,
        tokens: &[TokenId],
        first: usize,
        take: &mut dyn FnMut(&DeviceTensor, usize) -> Result<()>,
    ) -> Result<()> {
        let mut before = 0;
        for part in tokens.chunks(MAX_ROWS) {
            let rows = part.len();
            let normed = self.run_layers(&self.embed(part)?, &self.pass(past, rows)?, kept)?;
            past += rows;
            let skipped = first.saturating_sub(before);
            before += rows;
            if skipped == 0 {
                take(&normed, rows)?;
            } else if skipped < rows {
                let width = self.config.embedding_length;
                let wanted = self.backend.rows_from_d(&normed, width, skipped)?;
                take(&wanted, rows - skipped)?;
            }
        }
        Ok(())
    }

    /// `hidden` through all layers, and the norm for the output matrix.
    fn run_layers(
        &self,
        hidden: &DeviceTensor,
        pass: &Pass,
        kept: &[DeviceLayerState],
    ) -> Result<DeviceTensor> {
        let mut normed = self.norm(hidden, &self.layers[0].norm, self.config.rms_norm_eps)?;
        for (index, kept) in kept.iter().enumerate() {
            normed = self.layer(index, hidden, normed, pass, kept, &mut |_, _| Ok(()))?;
            limit_queue(&self.backend, index, pass.rows)?;
        }
        Ok(normed)
    }

    fn embedding_values(&self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        let mut rows = Vec::with_capacity(tokens.len() * self.config.embedding_length);
        for token in tokens {
            self.embedding.row_into(token.0 as usize, &mut rows)?;
        }
        Ok(rows)
    }

    fn embed(&self, tokens: &[TokenId]) -> Result<DeviceTensor> {
        match &self.embedding {
            GgufMatrix::Quantized(_, table) => scaled_rows(&self.backend, table, tokens, 1.0),
            GgufMatrix::Dense { .. } => self.backend.upload(&self.embedding_values(tokens)?),
        }
    }

    /// The tables of `rows` positions after `past`.
    fn host_rope(&self, past: usize, rows: usize) -> Result<HostRope> {
        let cfg = &self.config;
        HostRope::new(cfg.rope_width, past..past + rows, cfg.rope_freq_base, None)
    }

    fn pass(&self, past: usize, rows: usize) -> Result<Pass> {
        let b = &self.backend;
        Ok(Pass {
            rows,
            past,
            spans: b.text_spans_after(rows, past)?,
            rope: self.host_rope(past, rows)?.upload(b, 0, rows)?,
        })
    }

    fn norm(&self, x: &DeviceTensor, weight: &DeviceTensor, eps: f32) -> Result<DeviceTensor> {
        let out = self.backend.alloc(x.len())?;
        self.backend
            .rmsnorm_rows_d(x, weight.len(), weight, eps, &out)?;
        Ok(out)
    }

    /// One layer: `hidden` holds a row a token and is changed, and `x` is its norm for
    /// this layer. Returns its norm for what comes next.
    fn layer(
        &self,
        index: usize,
        hidden: &DeviceTensor,
        x: DeviceTensor,
        pass: &Pass,
        kept: &DeviceLayerState,
        see: DeviceObserver<'_>,
    ) -> Result<DeviceTensor> {
        let (b, eps) = (&self.backend, self.config.rms_norm_eps);
        let layer = &self.layers[index];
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
        let x = b.add_rmsnorm_d(hidden, &mixed, &layer.ffn_norm, eps)?;
        see("attn_residual", hidden)?;
        see("attn_post_norm", &x)?;
        let out = match &layer.feed_forward {
            DeviceFeedForward::Dense(w) => self.swiglu(w, &x, pass.rows)?,
            DeviceFeedForward::Experts(w) => self.experts(w, &x, pass.rows, see)?,
            DeviceFeedForward::HostExperts(w) => self.host_experts(w, &x, pass.rows, see)?,
        };
        see("ffn_out", &out)?;
        let next = self.layers.get(index + 1);
        let next = next.map_or(&self.output_norm, |layer| &layer.norm);
        let normed = b.add_rmsnorm_d(hidden, &out, next, eps)?;
        see("l_out", hidden)?;
        Ok(normed)
    }

    fn swiglu(&self, w: &DeviceSwiGlu, x: &DeviceTensor, rows: usize) -> Result<DeviceTensor> {
        let b = &self.backend;
        let wide = w.gate_up.project(b, x, rows)?;
        let gated = b.silu_gate_halves_d(&wide, wide.len() / rows / 2)?;
        project(b, &gated, rows, &w.down)
    }

    /// Each token through its own experts, whatever others take: for a prompt the weights
    /// of an expert are read again for every token that takes it.
    fn experts(
        &self,
        w: &DeviceExperts,
        x: &DeviceTensor,
        rows: usize,
        see: DeviceObserver<'_>,
    ) -> Result<DeviceTensor> {
        let FeedForward::Experts(shape) = self.config.feed_forward else {
            unreachable!("the weights are those of the settings");
        };
        let b = &self.backend;
        let logits = project(b, x, rows, &w.choice)?;
        see("ffn_moe_logits", &logits)?;
        let chosen = b.choose_experts_d(&logits, shape.count, shape.used)?;
        see("ffn_moe_weights_norm", chosen.shares())?;
        let gate = b.experts_product_d(x, &chosen, false, (&w.gate).into())?;
        let up = b.experts_product_d(x, &chosen, false, (&w.up).into())?;
        b.silu_gate_d(&gate, &up)?;
        let made = b.experts_product_d(&gate, &chosen, true, (&w.down).into())?;
        let shared = self.swiglu(&w.shared, x, rows)?;
        see("ffn_shexp", &shared)?;
        let gate = project(b, x, rows, &w.shared_gate)?;
        b.add_experts_d(&made, &chosen, &shared, &gate)
    }

    fn host_experts(
        &self,
        w: &HostExperts,
        x: &DeviceTensor,
        rows: usize,
        see: DeviceObserver<'_>,
    ) -> Result<DeviceTensor> {
        let FeedForward::Experts(shape) = self.config.feed_forward else {
            unreachable!("the weights are those of the settings");
        };
        let b = &self.backend;
        let on_host = x.to_host_owned()?;
        // The device does these while the host works.
        let shared = self.swiglu(&w.shared, x, rows)?;
        let gate = project(b, x, rows, &w.shared_gate)?;
        let mut seen = Ok(());
        let mut shown = |name: &str, x: &[f32]| {
            if seen.is_ok() && ["ffn_moe_logits", "ffn_moe_weights_norm"].contains(&name) {
                seen = b.upload(x).and_then(|x| see(name, &x));
            }
        };
        let kernels = self.host.as_ref();
        let made = (w.routed).apply(kernels, shape, &on_host, rows, None, &mut shown)?;
        seen?;
        see("ffn_shexp", &shared)?;
        b.add_gated_rows_d(&b.upload(&made)?, &shared, &gate)
    }

    /// Layers whose experts are on the host.
    pub fn host_layers(&self) -> usize {
        let layers = self.layers.iter();
        let on_host =
            layers.filter(|layer| matches!(layer.feed_forward, DeviceFeedForward::HostExperts(_)));
        on_host.count()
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
        let x = self.norm(&hidden, &self.layers[index].norm, self.config.rms_norm_eps)?;
        self.layer(index, &hidden, x, &self.pass(0, rows)?, &kept, see)?;
        Ok(())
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
        let made = project_each(b, x, rows, &[&w.qkv, &w.gate])?;
        let [mixed, z] = made.as_slice() else {
            unreachable!("one for each weight");
        };
        see("linear_attn_qkv_mixed", mixed)?;
        see("z", z)?;
        let alpha_beta = w.alpha_beta.project(b, x, rows)?;
        let rates = b.alloc(alpha_beta.len())?;
        b.delta_net_rates_d(&alpha_beta, &w.bias, &w.decay, &rates)?;
        see("rates", &rates)?;

        let (queries_and_keys, values) =
            b.delta_net_inputs_d(recent, mixed, &w.conv, cfg.delta, cfg.rms_norm_eps)?;
        b.keep_recent_rows_d(recent, mixed, cfg.delta_channels())?;
        see("queries_and_keys", &queries_and_keys)?;

        let out = b.alloc(values.len())?;
        let tokens = DeltaNetTensors {
            queries_and_keys: &queries_and_keys,
            values: &values,
            rates: &rates,
        };
        b.gated_delta_net_d(rows, cfg.delta, tokens, matrices, &out)?;
        see("attn_output", &out)?;
        b.silu_gate_rmsnorm_d(z, &out, &w.norm, cfg.rms_norm_eps)?;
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
