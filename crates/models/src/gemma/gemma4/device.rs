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

use ocelotl_kernels::cubecl_backend::{
    DeviceQueue, Precision, Recording, TOP_GROUP, TextSpans, Turn, best_of, top_of,
};
use ocelotl_kernels::encoder::FullAttentionShape;
use ocelotl_kernels::{CubeClKernelBackend, DeviceTensor};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use crate::gguf::device::{
    HOST_CHUNK, HostRope, Projection, RopeTables, gather_logits, limit_queue, not_finite,
    output_logits, packed_format, place_output, project, project_each, row_format, scaled_rows,
    scaled_values, unsupported,
};

/// Longest prompt one pass accepts. Attention holds `heads x rows x rows`
/// scores, and one row of feed-forward cells is 40 of the 65,535 workgroups a
/// dispatch may have.
pub const MAX_PREFILL_ROWS: usize = 1536;

struct DeviceLayer {
    attention: Gemma4LayerAttentionDims,
    /// Decides the head width and the RoPE tables. Not the same as having no
    /// window: a file may declare no window size at all.
    global: bool,
    window: Option<usize>,
    kv_source: Option<usize>,
    attn_norm: DeviceTensor,
    q: Projection,
    /// Absent on layers that read another layer's keys and values.
    kv: Option<DeviceKvProjections>,
    o: Projection,
    q_norm: DeviceTensor,
    attn_post_norm: DeviceTensor,
    ffn_norm: DeviceTensor,
    gate: Projection,
    up: Projection,
    down: Projection,
    ffn_post_norm: DeviceTensor,
    ple_gate: Projection,
    ple_proj: Projection,
    ple_post_norm: DeviceTensor,
    output_scale: f32,
}

struct DeviceKvProjections {
    k: Projection,
    v: Projection,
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

/// The keys and values of the tokens a [`Gemma4DeviceModel`] has read, with room
/// for `capacity` of them. Make it with [`Gemma4DeviceModel::new_cache`].
pub struct Gemma4DeviceCache {
    len: usize,
    capacity: usize,
    /// One for each layer that makes its own, `[capacity][kv_heads * head_dim]`.
    layers: Vec<Option<DeviceKv>>,
    global_rope: HostRope,
    window_rope: HostRope,
    /// Everything that touches the cache runs here, whichever thread asks.
    queue: DeviceQueue,
    step: Step,
}

/// How a cache takes a single token.
enum Step {
    /// Launch by launch.
    Launched,
    /// The same, to be recorded after this many more.
    RecordAfter(usize),
    Recorded(Box<RecordedStep>),
    /// Launch by launch, because recording or replaying it failed.
    Refused(String),
}

/// Single tokens a cache takes before the step is recorded, which costs about
/// two more: a caller that asks for one token does not pay that.
const LAUNCHED_STEPS: usize = 1;

/// The launches from a token's inputs to its logits.
struct RecordedStep {
    /// The model whose weights it reads.
    model: u64,
    recording: Recording,
    /// Rewritten for every token.
    inputs: RowInputs,
    /// What the device leaves: a part of the logits in each,
    logits: Vec<DeviceTensor>,
    /// and the largest of each group of them.
    tops: Vec<DeviceTensor>,
}

/// What the host sends for some rows.
struct RowInputs {
    embeddings: DeviceTensor,
    per_layer_embeddings: DeviceTensor,
    spans: TextSpans,
    global_rope: RopeTables,
    window_rope: RopeTables,
}

impl Gemma4DeviceCache {
    /// Tokens read so far.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Record what the device does for a single token and replay it for the next
    /// ones, in place of asking for each launch again. The logits are the same.
    ///
    /// Off by default. While the step is being recorded, some milliseconds once
    /// for each cache, work of another thread fails if its queue shares a device
    /// stream with this one's ([`CubeClKernelBackend::record`]).
    pub fn record_steps(mut self) -> Self {
        self.step = Step::RecordAfter(LAUNCHED_STEPS);
        self
    }

    /// Whether single tokens are replayed by now, or why they cannot be.
    pub fn replays_steps(&self) -> std::result::Result<bool, &str> {
        match &self.step {
            Step::Launched | Step::RecordAfter(_) => Ok(false),
            Step::Recorded(_) => Ok(true),
            Step::Refused(error) => Err(error),
        }
    }

    /// Forget everything after the first `len` tokens.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }
}

/// Per-prompt state shared by the layers.
#[doc(hidden)]
pub struct DevicePrompt {
    rows: usize,
    /// Tokens before these, held in a cache.
    past: usize,
    /// The prompt as attention wants it: one text.
    spans: TextSpans,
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
    /// Not that of any other model of this process.
    id: u64,
    config: Gemma4Config,
    backend: CubeClKernelBackend,
    layers: Vec<DeviceLayer>,
    /// From this layer to the last, all read another layer's keys and values.
    first_borrower: usize,
    token_embd_rows: GgufQuantizedRows,
    per_layer_token_embd_rows: GgufQuantizedRows,
    per_layer_model_proj: Projection,
    per_layer_proj_norm: DeviceTensor,
    rope_freqs: Vec<f32>,
    /// Global and window tables for texts of up to [`MAX_PREFILL_ROWS`].
    prefill_ropes: (HostRope, HostRope),
    output_norm: DeviceTensor,
    lm_head: Vec<Projection>,
}

static MODELS_PLACED: AtomicU64 = AtomicU64::new(0);

impl std::fmt::Debug for Gemma4DeviceModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gemma4DeviceModel")
            .field("layers", &self.layers.len())
            .field("quantization", &self.config.quantization)
            .finish_non_exhaustive()
    }
}

/// Place one projection: packed when the model kept it packed, else its dense
/// `[in][out]` weights as f32. `round` lets prompts multiply it in signed bytes.
fn place_projection(
    backend: &CubeClKernelBackend,
    round: bool,
    native: Option<Gemma4NativeProjection>,
    dense_in_by_out: &[f32],
    out_features: usize,
    in_features: usize,
) -> Result<Projection> {
    Ok(match native {
        // What the rounding costs: docs/validation/parity.md, "Q4_K_M in signed
        // bytes on CUDA".
        Some(p) => {
            let format = packed_format(&p.kind);
            let (rows, columns) = (p.output_features, p.input_features);
            Projection::Packed(if round {
                backend.place_rounded_linear(format, &p.data, rows, columns)?
            } else {
                backend.place_packed_linear(format, &p.data, rows, columns)?
            })
        }
        None => Projection::Dense(backend.place_rows_weight(
            &transpose_2d(dense_in_by_out, in_features, out_features),
            in_features,
            out_features,
            Precision::F32,
        )?),
    })
}

impl Gemma4DeviceModel {
    /// Move `model`'s weights to the GPU. The host copies are dropped as each
    /// is placed, except the two embedding tables. Only a quantization whose
    /// GPU logits have been validated is accepted.
    ///
    /// On CUDA, and on Vulkan and ROCm cards without tensor cores, prompts
    /// multiply Q4_K and Q6_K layers in signed bytes; the output matrix, written
    /// tokens and other formats are not rounded.
    pub fn place(model: Gemma4TextModel, backend: CubeClKernelBackend) -> Result<Self> {
        let b = backend.clone();
        b.place_for_good(|| Self::place_weights(model, backend, true))
    }

    /// [`Self::place`] without the signed bytes, so that a prompt and written
    /// tokens go through the same arithmetic. For tests of the cache.
    #[doc(hidden)]
    pub fn place_unrounded(model: Gemma4TextModel, backend: CubeClKernelBackend) -> Result<Self> {
        let b = backend.clone();
        b.place_for_good(|| Self::place_weights(model, backend, false))
    }

    fn place_weights(
        model: Gemma4TextModel,
        backend: CubeClKernelBackend,
        round: bool,
    ) -> Result<Self> {
        ensure_gpu_validated(&model.config.quantization)?;
        let Gemma4TextModel {
            config,
            weights,
            native_text: mut native,
            ..
        } = model;
        let b = &backend;
        let place = |native, dense: &[f32], out_features, in_features| {
            place_projection(b, round, native, dense, out_features, in_features)
        };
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
                    k: place(att.attn_k[i].take(), &w.attn_k_w, attention.k_width, h)?,
                    v: place(att.attn_v[i].take(), &w.attn_v_w, attention.v_width, h)?,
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
                q: place(att.attn_q[i].take(), &w.attn_q_w, attention.q_width, h)?,
                kv,
                o: place(att.attn_o[i].take(), &w.attn_o_w, h, attention.q_width)?,
                q_norm: b.upload(&w.attn_q_norm_w)?,
                attn_post_norm: b.upload(&w.attn_post_norm_w)?,
                ffn_norm: b.upload(&w.ffn_norm_w)?,
                gate: place(native.ffn_gate[i].take(), &w.ffn_gate_w, f, h)?,
                up: place(native.ffn_up[i].take(), &w.ffn_up_w, f, h)?,
                down: place(native.ffn_down[i].take(), &w.ffn_down_w, h, f)?,
                ffn_post_norm: b.upload(&w.ffn_post_norm_w)?,
                ple_gate: place(
                    native.per_layer_inp_gate[i].take(),
                    &w.per_layer_inp_gate_w,
                    epl,
                    h,
                )?,
                ple_proj: place(native.per_layer_proj[i].take(), &w.per_layer_proj_w, h, epl)?,
                ple_post_norm: b.upload(&w.per_layer_post_norm_w)?,
                output_scale: w.layer_output_scale,
            });
        }

        let head = native
            .lm_head
            .take()
            .ok_or_else(|| unsupported("a dense output matrix"))?;
        let (outputs, inputs) = (head.output_features, head.input_features);
        let lm_head = place_output(b, &head.kind, &head.data, outputs, inputs)?;
        let token_embd_rows = native
            .token_embd_rows
            .ok_or_else(|| unsupported("a dense token embedding"))?;
        let per_layer_token_embd_rows = native
            .per_layer_token_embd_rows
            .ok_or_else(|| unsupported("a dense per-layer token embedding"))?;
        row_format(&token_embd_rows)?;
        row_format(&per_layer_token_embd_rows)?;
        let last_owner = layers.iter().rposition(|layer| layer.kv_source.is_none());
        Ok(Self {
            id: MODELS_PLACED.fetch_add(1, Ordering::Relaxed),
            first_borrower: last_owner.map_or(0, |index| index + 1),
            token_embd_rows,
            per_layer_token_embd_rows,
            prefill_ropes: host_ropes(&config, &weights.rope_freqs, MAX_PREFILL_ROWS)?,
            per_layer_model_proj: Projection::Dense(b.place_rows_bf16(
                &weights.per_layer_model_proj_bf16,
                h,
                config.block_count * epl,
            )?),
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
        let (mut hidden, mut prompt) = self.start(tokens)?;
        let mut kv: Vec<Option<DeviceKv>> = Vec::with_capacity(self.layers.len());
        for index in 0..self.layers.len() {
            if index == self.first_borrower {
                let (global, window) = &self.prefill_ropes;
                self.keep_rows_from(first_position, &mut hidden, &mut prompt, (global, window))?;
            }
            let source = self.layers[index]
                .kv_source
                .and_then(|source| kv[source].as_ref());
            let produced = self.layer(index, &hidden, &prompt, source, &mut |_, _| Ok(()))?;
            kv.push(produced);
            limit_queue(&self.backend, index, prompt.rows)?;
        }
        self.logits(&hidden, prompt.rows, first_position - prompt.past)
    }

    /// An empty cache for up to `capacity` tokens.
    pub fn new_cache(&self, capacity: usize) -> Result<Gemma4DeviceCache> {
        if capacity == 0 || capacity > self.config.context_length {
            return Err(OcelotlError::InvalidRequest(InvalidRequestError {
                field: "capacity".to_string(),
                message: format!(
                    "a cache of {capacity} tokens for a context of {}",
                    self.config.context_length
                ),
            }));
        }
        let kv_heads = self.config.attention_head_count_kv;
        let layers = self
            .layers
            .iter()
            .map(|layer| {
                let len = capacity * kv_heads * layer.attention.key_length;
                layer
                    .kv
                    .as_ref()
                    .map(|_| {
                        Ok(DeviceKv {
                            k: self.backend.alloc(len)?,
                            v: self.backend.alloc(len)?,
                        })
                    })
                    .transpose()
            })
            .collect::<Result<_>>()?;
        let (global_rope, window_rope) = host_ropes(&self.config, &self.rope_freqs, capacity)?;
        Ok(Gemma4DeviceCache {
            len: 0,
            capacity,
            layers,
            global_rope,
            window_rope,
            queue: DeviceQueue::current(),
            step: Step::Launched,
        })
    }

    /// Read `tokens` after those in `cache`, and return the logits that follow
    /// the last of them, `[vocab]`. On an error the cache keeps what it held.
    pub fn extend(&self, cache: &mut Gemma4DeviceCache, tokens: &[TokenId]) -> Result<Vec<f32>> {
        self.extend_with(
            cache,
            tokens,
            |step| {
                let vocab = self.config.tokenizer_token_count;
                let read = |take: &mut dyn FnMut(usize, &[f32])| {
                    self.backend.read_each_d(&step.logits, take)
                };
                Ok(self.all_capped(gather_logits(1, vocab, read)?))
            },
            |hidden| self.logits(hidden, 1, 0),
        )
    }

    /// [`Self::extend`], but only the token with the largest logit, the first of
    /// equals, and that logit. The device finds it, which spares it a wait while the
    /// host reads all of them.
    pub fn extend_top(
        &self,
        cache: &mut Gemma4DeviceCache,
        tokens: &[TokenId],
    ) -> Result<(TokenId, f32)> {
        self.extend_with(
            cache,
            tokens,
            |step| self.read_top(&step.tops),
            |hidden| {
                let tops = self.tops(&self.queue_logits(hidden)?)?;
                self.read_top(&tops)
            },
        )
    }

    /// [`Self::extend`], but only the `keep` tokens with the largest logits, and those
    /// logits: the largest first, and of equals the first. The device finds them, for
    /// a sampler that looks at no others. `keep` is 1 to [`TOP_GROUP`].
    pub fn extend_best(
        &self,
        cache: &mut Gemma4DeviceCache,
        tokens: &[TokenId],
        keep: usize,
    ) -> Result<Vec<(TokenId, f32)>> {
        // Before the cache takes the tokens.
        if keep == 0 || keep > TOP_GROUP {
            return Err(OcelotlError::InvalidRequest(InvalidRequestError {
                field: "keep".to_string(),
                message: format!("{keep} tokens, of 1 to {TOP_GROUP}"),
            }));
        }
        self.extend_with(
            cache,
            tokens,
            |step| self.read_best(&step.logits, keep),
            |hidden| self.read_best(&self.queue_logits(hidden)?, keep),
        )
    }

    /// Read `tokens`, then what `replayed` takes from a replayed step, or what
    /// `launched` makes of the last row of the last layer.
    fn extend_with<T>(
        &self,
        cache: &mut Gemma4DeviceCache,
        tokens: &[TokenId],
        replayed: impl FnOnce(&RecordedStep) -> Result<T>,
        launched: impl FnOnce(&DeviceTensor) -> Result<T>,
    ) -> Result<T> {
        validate_prompt_tokens(&self.config, tokens)?;
        if tokens.len() > cache.capacity - cache.len {
            return Err(OcelotlError::InvalidRequest(InvalidRequestError {
                field: "tokens".to_string(),
                message: format!(
                    "{} tokens after {} in a cache of {}",
                    tokens.len(),
                    cache.len,
                    cache.capacity
                ),
            }));
        }
        cache.queue.run(|| match tokens {
            [token] if self.replays(cache, *token) => self.replay(cache, *token, replayed),
            _ => self.launch(cache, tokens, launched),
        })
    }

    /// Whether the cache has a recording of this model, once it is time for one.
    fn replays(&self, cache: &mut Gemma4DeviceCache, token: TokenId) -> bool {
        match &mut cache.step {
            Step::RecordAfter(0) => {
                cache.step = match self.record_step(cache, token) {
                    Ok(step) => Step::Recorded(Box::new(step)),
                    Err(error) => Step::Refused(error.to_string()),
                };
            }
            Step::RecordAfter(more) => *more -= 1,
            _ => {}
        }
        matches!(&cache.step, Step::Recorded(step) if step.model == self.id)
    }

    /// One token, by the recording that [`Self::replays`] saw.
    fn replay<T>(
        &self,
        cache: &mut Gemma4DeviceCache,
        token: TokenId,
        read: impl FnOnce(&RecordedStep) -> Result<T>,
    ) -> Result<T> {
        let past = cache.len;
        let Step::Recorded(step) = &mut cache.step else {
            unreachable!("only called for a recorded step");
        };
        let ropes = (&cache.global_rope, &cache.window_rope);
        let made = self
            .rewrite(&mut step.inputs, token, past, ropes)
            .and_then(|()| step.recording.replay())
            .and_then(|()| read(step));
        match &made {
            Ok(_) => cache.len = past + 1,
            Err(error) => cache.step = Step::Refused(error.to_string()),
        }
        made
    }

    /// Record the step that takes `token`. That does the step, but leaves its
    /// logits nowhere: replay the recording for them. The replay writes the same
    /// keys and values to the same place.
    fn record_step(&self, cache: &Gemma4DeviceCache, token: TokenId) -> Result<RecordedStep> {
        let b = &self.backend;
        let past = cache.len;
        let ropes = (&cache.global_rope, &cache.window_rope);
        let embeddings = self.token_embeddings(&[token])?;
        let inputs = self.row_inputs(embeddings, &[token], past, ropes)?;
        let (recording, (logits, tops)) = b.record(|| {
            // The layers give this tensor new memory; the input has to keep its own.
            let hidden = b.share_d(&inputs.embeddings)?;
            let projected = self.per_layer_projection(&hidden, 1)?;
            let prompt = self.prompt(projected, &inputs, past, 1)?;
            for index in 0..self.layers.len() {
                let held = self.layers[index].kv_source.unwrap_or(index);
                let kv = cache.layers[held].as_ref();
                self.layer(index, &hidden, &prompt, kv, &mut |_, _| Ok(()))?;
            }
            let logits = self.queue_logits(&hidden)?;
            let tops = self.tops(&logits)?;
            Ok((logits, tops))
        })?;
        Ok(RecordedStep {
            model: self.id,
            recording,
            inputs,
            logits,
            tops,
        })
    }

    /// Put the inputs of `token` after `past` others where those of the token
    /// before it are.
    fn rewrite(
        &self,
        inputs: &mut RowInputs,
        token: TokenId,
        past: usize,
        (global, window): (&HostRope, &HostRope),
    ) -> Result<()> {
        let b = &self.backend;
        let (embeddings, per_layer) = self.embedding_scales();
        let values = scaled_values(&self.token_embd_rows, &[token], embeddings)?;
        b.overwrite_d(&inputs.embeddings, &values)?;
        let values = scaled_values(&self.per_layer_token_embd_rows, &[token], per_layer)?;
        b.overwrite_d(&inputs.per_layer_embeddings, &values)?;
        inputs.spans.move_to(past)?;
        for (host, tables) in [(global, &inputs.global_rope), (window, &inputs.window_rope)] {
            let here = past * host.half..(past + 1) * host.half;
            b.overwrite_d(&tables.cos, &host.cos[here.clone()])?;
            b.overwrite_d(&tables.sin, &host.sin[here])?;
        }
        Ok(())
    }

    /// `extend_with` launch by launch, for tokens that fit.
    fn launch<T>(
        &self,
        cache: &mut Gemma4DeviceCache,
        tokens: &[TokenId],
        finish: impl FnOnce(&DeviceTensor) -> Result<T>,
    ) -> Result<T> {
        let mut past = cache.len;
        let mut last = None;
        for part in tokens.chunks(MAX_PREFILL_ROWS) {
            let ropes = (&cache.global_rope, &cache.window_rope);
            let (mut hidden, mut prompt) = self.start_after(part, past, ropes)?;
            past += part.len();
            for index in 0..self.layers.len() {
                if index == self.first_borrower {
                    // Nothing reads what these layers make of the earlier parts.
                    if past < cache.len + tokens.len() {
                        break;
                    }
                    self.keep_rows_from(part.len() - 1, &mut hidden, &mut prompt, ropes)?;
                }
                let held = self.layers[index].kv_source.unwrap_or(index);
                let kv = cache.layers[held].as_ref();
                self.layer(index, &hidden, &prompt, kv, &mut |_, _| Ok(()))?;
                limit_queue(&self.backend, index, prompt.rows)?;
            }
            last = Some((hidden, prompt.rows));
        }
        let (mut hidden, rows) = last.expect("validated as not empty");
        if rows > 1 {
            let width = self.config.embedding_length;
            hidden = self.backend.rows_from_d(&hidden, width, rows - 1)?;
        }
        let made = finish(&hidden)?;
        cache.len = past;
        Ok(made)
    }

    /// Go on with only the rows from `first` on, once no later layer makes keys
    /// and values. Rows see each other only through those, so a row whose logits
    /// nobody asked for has nothing left to do.
    fn keep_rows_from(
        &self,
        first: usize,
        hidden: &mut DeviceTensor,
        prompt: &mut DevicePrompt,
        (global, window): (&HostRope, &HostRope),
    ) -> Result<()> {
        if first == 0 {
            return Ok(());
        }
        let (cfg, b) = (&self.config, &self.backend);
        let (rows, past) = (prompt.rows - first, prompt.past + first);
        *hidden = b.rows_from_d(hidden, cfg.embedding_length, first)?;
        let width = cfg.block_count * cfg.embedding_length_per_layer_input;
        *prompt = DevicePrompt {
            rows,
            past,
            spans: b.text_spans_after(rows, past)?,
            per_layer_inputs: b.rows_from_d(&prompt.per_layer_inputs, width, first)?,
            global_rope: global.upload(b, past, rows)?,
            window_rope: window.upload(b, past, rows)?,
        };
        Ok(())
    }

    /// The scaled token embeddings and the state every layer reads, for a text
    /// that starts with `tokens`, at most [`MAX_PREFILL_ROWS`].
    #[doc(hidden)]
    pub fn start(&self, tokens: &[TokenId]) -> Result<(DeviceTensor, DevicePrompt)> {
        let (global, window) = &self.prefill_ropes;
        self.start_after(tokens, 0, (global, window))
    }

    fn start_after(
        &self,
        tokens: &[TokenId],
        past: usize,
        ropes: (&HostRope, &HostRope),
    ) -> Result<(DeviceTensor, DevicePrompt)> {
        let rows = tokens.len();
        let embeddings = self.token_embeddings(tokens)?;
        // The device does this while the host gathers the per-layer embeddings.
        let projected = self.per_layer_projection(&embeddings, rows)?;
        let inputs = self.row_inputs(embeddings, tokens, past, ropes)?;
        let prompt = self.prompt(projected, &inputs, past, rows)?;
        Ok((inputs.embeddings, prompt))
    }

    /// What the token embeddings and the per-layer ones are multiplied by.
    fn embedding_scales(&self) -> (f32, f32) {
        let cfg = &self.config;
        (
            (cfg.embedding_length as f32).sqrt(),
            (cfg.embedding_length_per_layer_input as f32).sqrt(),
        )
    }

    fn token_embeddings(&self, tokens: &[TokenId]) -> Result<DeviceTensor> {
        let (scale, _) = self.embedding_scales();
        scaled_rows(&self.backend, &self.token_embd_rows, tokens, scale)
    }

    fn row_inputs(
        &self,
        embeddings: DeviceTensor,
        tokens: &[TokenId],
        past: usize,
        (global, window): (&HostRope, &HostRope),
    ) -> Result<RowInputs> {
        let b = &self.backend;
        let rows = tokens.len();
        let (_, per_layer) = self.embedding_scales();
        Ok(RowInputs {
            embeddings,
            per_layer_embeddings: scaled_rows(
                b,
                &self.per_layer_token_embd_rows,
                tokens,
                per_layer,
            )?,
            spans: b.text_spans_after(rows, past)?,
            global_rope: global.upload(b, past, rows)?,
            window_rope: window.upload(b, past, rows)?,
        })
    }

    /// What the token embeddings give each layer, before the per-layer embeddings
    /// are added.
    fn per_layer_projection(&self, embeddings: &DeviceTensor, rows: usize) -> Result<DeviceTensor> {
        let (cfg, b) = (&self.config, &self.backend);
        let (h, epl) = (cfg.embedding_length, cfg.embedding_length_per_layer_input);
        let projected = project(b, embeddings, rows, &self.per_layer_model_proj)?;
        b.scale_inplace_d(&projected, 1.0 / (h as f32).sqrt())?;
        let normed = b.alloc(rows * cfg.block_count * epl)?;
        b.rmsnorm_rows_d(
            &projected,
            epl,
            &self.per_layer_proj_norm,
            cfg.rms_norm_eps,
            &normed,
        )?;
        Ok(normed)
    }

    /// The state every layer reads, from `inputs` and their embeddings. Starts
    /// kernels and sends nothing, so that it can be recorded.
    fn prompt(
        &self,
        per_layer_inputs: DeviceTensor,
        inputs: &RowInputs,
        past: usize,
        rows: usize,
    ) -> Result<DevicePrompt> {
        self.backend.add_scale_inplace_d(
            &per_layer_inputs,
            &inputs.per_layer_embeddings,
            1.0 / 2.0_f32.sqrt(),
        )?;
        Ok(DevicePrompt {
            rows,
            past,
            spans: inputs.spans.clone(),
            per_layer_inputs,
            global_rope: inputs.global_rope.clone(),
            window_rope: inputs.window_rope.clone(),
        })
    }

    /// The layer whose keys and values layer `index` reads, if not its own.
    #[doc(hidden)]
    pub fn kv_source(&self, index: usize) -> Option<usize> {
        self.layers[index].kv_source
    }

    /// Run one layer on `hidden` in place. `kv` is what a layer that shares
    /// reads, or the cache that one with its own adds to and reads; without it,
    /// that layer sees only these rows and returns the keys and values it made.
    #[doc(hidden)]
    pub fn layer(
        &self,
        index: usize,
        hidden: &DeviceTensor,
        prompt: &DevicePrompt,
        kv: Option<&DeviceKv>,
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
        let project = |x: &DeviceTensor, w: &Projection| project(b, x, rows, w);
        let norm = |x: &DeviceTensor, width, w: &DeviceTensor| -> Result<DeviceTensor> {
            let out = b.alloc(x.len())?;
            b.rmsnorm_rows_d(x, width, w, eps, &out)?;
            Ok(out)
        };

        let normed = norm(hidden, h, &layer.attn_norm)?;
        observe("attn_norm", &normed)?;
        let turn = |heads| {
            Some(Turn {
                cos: &rope.cos,
                sin: &rope.sin,
                heads,
                width: head_dim,
            })
        };
        let own = layer.kv.as_ref();
        let weights = [Some(&layer.q), own.map(|kv| &kv.k), own.map(|kv| &kv.v)];
        let weights: Vec<_> = weights.into_iter().flatten().collect();
        let mut projected = project_each(b, &normed, rows, &weights)?.into_iter();
        let mut projected = || projected.next().expect("one for each weight");
        let q = b.alloc(rows * q_heads * head_dim)?;
        b.rmsnorm_into_d(
            &projected(),
            head_dim,
            &layer.q_norm,
            eps,
            turn(q_heads),
            &q,
            None,
        )?;
        observe("Qcur_pos", &q)?;
        let produced = match &layer.kv {
            Some(own) => {
                let (k, v) = (projected(), projected());
                let fresh = match kv {
                    Some(_) => None,
                    None => Some(DeviceKv {
                        k: b.alloc(k.len())?,
                        v: b.alloc(v.len())?,
                    }),
                };
                let into = kv.or(fresh.as_ref()).expect("one of the two");
                let after = Some(&prompt.spans);
                let (k_norm, v_norm) = (&own.k_norm, &own.v_norm);
                b.rmsnorm_into_d(&k, head_dim, k_norm, eps, turn(kv_heads), &into.k, after)?;
                observe("Kcur_pos", &into.k)?;
                b.rmsnorm_into_d(&v, head_dim, v_norm, eps, None, &into.v, after)?;
                observe("Vcur_normed", &into.v)?;
                fresh
            }
            None => None,
        };
        let kv = kv.or(produced.as_ref()).ok_or_else(|| {
            invalid(
                "gemma4.attention.shared_kv_layers",
                &format!("layer {index} needs another layer's keys and values"),
            )
        })?;
        let attn = b.alloc(q.len())?;
        b.attention_full_d(
            &q,
            &kv.k,
            &kv.v,
            &prompt.spans,
            FullAttentionShape {
                rows,
                past: prompt.past,
                q_heads,
                kv_heads,
                head_dim,
                causal: true,
                window: layer.window,
                scale: GEMMA4_TEXT_ATTENTION_SCALE,
            },
            &attn,
        )?;
        observe("kqv_out", &attn)?;
        let post = project(&attn, &layer.o)?;
        b.rmsnorm_add_d(&post, h, &layer.attn_post_norm, eps, hidden)?;
        observe("attn_out", hidden)?;

        let normed = norm(hidden, h, &layer.ffn_norm)?;
        observe("ffn_norm", &normed)?;
        let wide = project_each(b, &normed, rows, &[&layer.gate, &layer.up])?;
        let gate = &wide[0];
        b.gelu_gate_d(gate, &wide[1])?;
        debug_assert_eq!(gate.len(), rows * f);
        let down = project(gate, &layer.down)?;
        drop(wide);
        observe("ffn_out", &down)?;
        b.rmsnorm_add_d(&down, h, &layer.ffn_post_norm, eps, hidden)?;
        observe("pe_in", hidden)?;

        let gate = project(hidden, &layer.ple_gate)?;
        let stride = cfg.block_count * epl;
        b.gelu_gate_columns_d(&gate, rows, &prompt.per_layer_inputs, stride, index * epl)?;
        let post = norm(&project(&gate, &layer.ple_proj)?, h, &layer.ple_post_norm)?;
        observe("per_layer_embd_out", &post)?;
        b.add_scale_inplace_d(hidden, &post, layer.output_scale)?;
        observe("l_out", hidden)?;
        Ok(produced)
    }

    /// Whether prompts round the layers' weights and inputs to 8 bits.
    #[doc(hidden)]
    pub fn rounds_prompts(&self) -> bool {
        self.layers.iter().any(
            |layer| matches!(&layer.gate, Projection::Packed(w) if self.backend.rounds_inputs(w)),
        )
    }

    /// Logits of rows `first..rows` from the last layer's output.
    #[doc(hidden)]
    pub fn logits(&self, hidden: &DeviceTensor, rows: usize, first: usize) -> Result<Vec<f32>> {
        let b = &self.backend;
        let h = self.config.embedding_length;
        let normed = self.output_normed(hidden, rows)?;
        let scored = rows - first;
        let normed = if first == 0 {
            normed
        } else {
            b.upload(&normed.to_host_owned()?[first * h..])?
        };
        let vocab = self.config.tokenizer_token_count;
        let logits = output_logits(b, &self.lm_head, &normed, scored, vocab)?;
        Ok(self.all_capped(logits))
    }

    /// Every part of the logits of one row, on the device and before the cap.
    fn queue_logits(&self, hidden: &DeviceTensor) -> Result<Vec<DeviceTensor>> {
        let normed = self.output_normed(hidden, 1)?;
        self.lm_head
            .iter()
            .map(|part| project(&self.backend, &normed, 1, part))
            .collect()
    }

    /// The largest of each group of those logits.
    fn tops(&self, logits: &[DeviceTensor]) -> Result<Vec<DeviceTensor>> {
        logits
            .iter()
            .map(|part| self.backend.group_tops_d(part))
            .collect()
    }

    /// The largest logit of a row, from its `tops`. The cap comes after: it keeps
    /// the order, and rounding only ever makes equals of two.
    fn read_top(&self, tops: &[DeviceTensor]) -> Result<(TokenId, f32)> {
        let mut groups = Vec::new();
        self.backend
            .read_each_d(tops, |_, part| groups.extend_from_slice(part))?;
        let (at, logit) = top_of(&groups).ok_or_else(not_finite)?;
        Ok((TokenId(at as u32), self.capped(logit)))
    }

    /// The `keep` largest logits of a row, from all of them on the device. Capped
    /// after, as in [`Self::read_top`].
    fn read_best(&self, logits: &[DeviceTensor], keep: usize) -> Result<Vec<(TokenId, f32)>> {
        let bests = logits
            .iter()
            .map(|part| self.backend.group_bests_d(part, keep))
            .collect::<Result<Vec<_>>>()?;
        let mut groups = Vec::new();
        self.backend
            .read_each_d(&bests, |_, part| groups.extend_from_slice(part))?;
        let best = best_of(&groups, keep).ok_or_else(not_finite)?;
        Ok(best
            .into_iter()
            .map(|(at, logit)| (TokenId(at as u32), self.capped(logit)))
            .collect())
    }

    fn capped(&self, logit: f32) -> f32 {
        match self.config.final_logit_softcap {
            Some(cap) => cap * (logit / cap).tanh(),
            None => logit,
        }
    }

    fn output_normed(&self, hidden: &DeviceTensor, rows: usize) -> Result<DeviceTensor> {
        let (b, h) = (&self.backend, self.config.embedding_length);
        let normed = b.alloc(rows * h)?;
        b.rmsnorm_rows_d(
            hidden,
            h,
            &self.output_norm,
            self.config.rms_norm_eps,
            &normed,
        )?;
        Ok(normed)
    }

    fn all_capped(&self, mut logits: Vec<f32>) -> Vec<f32> {
        if let Some(cap) = self.config.final_logit_softcap {
            logits.par_chunks_mut(HOST_CHUNK).for_each(|part| {
                for logit in part {
                    *logit = cap * (*logit / cap).tanh();
                }
            });
        }
        logits
    }
}

/// The tables of the global and of the sliding-window layers.
fn host_ropes(
    cfg: &Gemma4Config,
    rope_freqs: &[f32],
    positions: usize,
) -> Result<(HostRope, HostRope)> {
    // Global layers use rope_freqs, SWA layers none, as llama.cpp does.
    Ok((
        HostRope::new(
            cfg.attention_key_length,
            0..positions,
            cfg.rope_freq_base,
            Some(rope_freqs),
        )?,
        HostRope::new(
            cfg.attention_key_length_swa,
            0..positions,
            cfg.rope_freq_base_swa,
            None,
        )?,
    ))
}
