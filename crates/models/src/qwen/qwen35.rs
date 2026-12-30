//! The text model of a `qwen35` GGUF: Qwen3.5's dense sizes, Qwen3.6-27B and
//! Qwen3.8-27B. (`qwen3_5` is another thing: the Hugging Face settings of the variant
//! with experts, which it recognizes and refuses.)
//!
//! Most layers mix tokens with a gated DeltaNet ([`ocelotl_kernels::delta_net`]), which
//! keeps a matrix a head whatever the length of the text; every fourth has ordinary
//! attention with a gate. After either comes a SwiGLU.
//!
//! There is one way through a layer: [`Qwen35Model::extend`] takes any number of tokens
//! on from a [`Qwen35State`]. A prompt starts from an empty one.

use std::collections::BTreeSet;
use std::path::Path;

use ocelotl_core::{InvalidRequestError, OcelotlError, Result, TokenId};
use ocelotl_kernels::activation::{sigmoid, sigmoid_inplace};
use ocelotl_kernels::delta_net::{
    DeltaNetRows, DeltaNetShape, causal_depthwise, gated_delta_net, l2_normalize_rows,
};
use ocelotl_kernels::mlp::silu_inplace;
use ocelotl_kernels::{RopeArithmetic, SharedKernelBackend};
use ocelotl_loader::{GgufManifest, GgufMetadataValue, inspect_gguf};
use rayon::prelude::*;

use crate::gguf::{
    GgufMatrix, invalid, load_vectors, metadata_string, optional_bool_array, optional_string,
    optional_usize, required_f32, required_usize, validate_finite_positive, validate_positive,
};

#[cfg(feature = "_gpu")]
pub mod device;

const ARCHITECTURE: &str = "qwen35";

/// What the `qwen35.*` settings of a GGUF say.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35Config {
    pub context_length: usize,
    /// Layers of the text model, without those that guess tokens ahead.
    pub layers: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    /// Values of a head that turn with the position: the first ones.
    pub rope_width: usize,
    pub rope_freq_base: f32,
    pub rms_norm_eps: f32,
    pub delta: DeltaNetShape,
    /// Rows the convolution before the DeltaNet sees, the token's own included.
    pub conv_kernel: usize,
    /// For each layer, whether it is a DeltaNet; otherwise it is attention.
    pub recurrent: Vec<bool>,
    pub vocab: usize,
    /// Whether the file has an output matrix of its own; if not, the embedding table is it.
    pub own_output: bool,
}

impl TryFrom<&GgufManifest> for Qwen35Config {
    type Error = OcelotlError;

    fn try_from(m: &GgufManifest) -> Result<Self> {
        let architecture = metadata_string(m, "general.architecture")?;
        if architecture != ARCHITECTURE {
            let message = format!("must be {ARCHITECTURE}, got {architecture}");
            return Err(invalid("general.architecture", &message));
        }
        let size = |key: &str| {
            let key = format!("{ARCHITECTURE}.{key}");
            let value = required_usize(m, &key)?;
            validate_positive(&key, value)?;
            Ok::<_, OcelotlError>(value)
        };
        let real = |key: &str| {
            let key = format!("{ARCHITECTURE}.{key}");
            let value = required_f32(m, &key)?;
            validate_finite_positive(&key, value)?;
            Ok::<_, OcelotlError>(value)
        };
        let refuse =
            |key: &str, message: String| Err(invalid(&format!("{ARCHITECTURE}.{key}"), &message));

        let blocks = size("block_count")?;
        let ahead = optional_usize(m, "qwen35.nextn_predict_layers")?.unwrap_or(0);
        if ahead >= blocks {
            return refuse(
                "nextn_predict_layers",
                format!("{ahead} of {blocks} blocks"),
            );
        }
        let layers = blocks - ahead;
        let recurrent = match optional_bool_array(m, "qwen35.attention.recurrent_layers")? {
            Some(all) if all.len() >= layers => all[..layers].to_vec(),
            Some(all) => {
                let message = format!("{} entries for {layers} layers", all.len());
                return refuse("attention.recurrent_layers", message);
            }
            None => {
                let every = optional_usize(m, "qwen35.full_attention_interval")?.unwrap_or(4);
                validate_positive("qwen35.full_attention_interval", every)?;
                (1..=layers).map(|n| n % every != 0).collect()
            }
        };

        let (heads, kv_heads) = (
            size("attention.head_count")?,
            size("attention.head_count_kv")?,
        );
        if heads % kv_heads != 0 {
            let message = format!("{heads} is not a multiple of {kv_heads} key heads");
            return refuse("attention.head_count", message);
        }
        let head_width = size("attention.key_length")?;
        if size("attention.value_length")? != head_width {
            return refuse("attention.value_length", format!("must be {head_width}"));
        }
        let rope_width = size("rope.dimension_count")?;
        if rope_width > head_width || rope_width % 2 != 0 {
            let message = format!("{rope_width} of the {head_width} values of a head");
            return refuse("rope.dimension_count", message);
        }
        if let Some(scaling) = optional_string(m, "qwen35.rope.scaling.type") {
            if scaling != "none" {
                return refuse("rope.scaling.type", format!("{scaling} is not supported"));
            }
        }
        if !text_turns_as_one(rope_sections(m)?, rope_width / 2) {
            let message = "a text's position would not reach every value".to_string();
            return refuse("rope.dimension_sections", message);
        }

        let delta = DeltaNetShape {
            key_heads: size("ssm.group_count")?,
            value_heads: size("ssm.time_step_rank")?,
            width: size("ssm.state_size")?,
        };
        if delta.value_heads % delta.key_heads != 0 {
            return refuse("ssm.time_step_rank", format!("{delta:?} is not a shape"));
        }
        if size("ssm.inner_size")? != delta.value_heads * delta.width {
            return refuse("ssm.inner_size", format!("does not fit {delta:?}"));
        }

        let embedding_length = size("embedding_length")?;
        let table = m.tensors.iter().find(|t| t.name == "token_embd.weight");
        let vocab = match table.map(|t| t.shape.as_slice()) {
            Some(&[width, vocab]) if width == embedding_length && vocab > 0 => vocab,
            other => {
                let message = format!("must be [{embedding_length}, tokens], got {other:?}");
                return Err(invalid("token_embd.weight", &message));
            }
        };
        Ok(Self {
            context_length: size("context_length")?,
            layers,
            embedding_length,
            feed_forward_length: size("feed_forward_length")?,
            heads,
            kv_heads,
            head_width,
            rope_width,
            rope_freq_base: real("rope.freq_base")?,
            rms_norm_eps: real("attention.layer_norm_rms_epsilon")?,
            delta,
            conv_kernel: size("ssm.conv_kernel")?,
            recurrent,
            vocab,
            own_output: m.tensors.iter().any(|t| t.name == "output.weight"),
        })
    }
}

impl Qwen35Config {
    /// Values of the queries, keys and values of all heads of a DeltaNet, one token's.
    fn delta_channels(&self) -> usize {
        (2 * self.delta.key_heads + self.delta.value_heads) * self.delta.width
    }

    fn delta_width(&self) -> usize {
        self.delta.value_heads * self.delta.width
    }

    /// Whether `tokens` can follow `past` others, with logits from the `first`th on.
    fn check_tokens(&self, tokens: &[TokenId], first: usize, past: usize) -> Result<()> {
        let message = if first >= tokens.len() {
            format!("{} tokens have no row {first}", tokens.len())
        } else if past + tokens.len() > self.context_length {
            format!(
                "{} after {past} are more than the model's {}",
                tokens.len(),
                self.context_length
            )
        } else if let Some(token) = tokens.iter().find(|t| t.0 as usize >= self.vocab) {
            format!("{} is not one of {}", token.0, self.vocab)
        } else {
            return Ok(());
        };
        Err(refused("tokens", message))
    }
}

fn refused(field: &str, message: String) -> OcelotlError {
    OcelotlError::InvalidRequest(InvalidRequestError {
        field: field.to_string(),
        message,
    })
}

fn rope_sections(m: &GgufManifest) -> Result<[usize; 4]> {
    let key = "qwen35.rope.dimension_sections";
    let refuse = |got: String| invalid(key, &format!("must be four counts, got {got}"));
    match m.metadata_value(key) {
        Some(GgufMetadataValue::I32Array(values)) => {
            let counts: Vec<usize> = values.iter().flat_map(|&n| usize::try_from(n)).collect();
            counts.try_into().map_err(|_| refuse(format!("{values:?}")))
        }
        other => Err(refuse(format!("{other:?}"))),
    }
}

/// Pictures give a token three positions, and `sections` says which pair of values turns
/// with which. A text has the same number in all three, but none in a fourth: then this
/// is the ordinary rotary, provided that no pair takes the fourth. As ggml deals them
/// out for this architecture (`ggml_mrope_cache_init`, interleaved).
fn text_turns_as_one(sections: [usize; 4], pairs: usize) -> bool {
    let total: usize = sections.iter().sum();
    total > 0
        && (0..pairs).all(|pair| {
            let at = pair % total;
            at < 3 * sections[at % 3]
        })
}

/// Every tensor of the text model, by what it is used for. The loader, and the check
/// that the file has no others, both go by these names.
fn matrix(name: String, inputs: usize, outputs: usize) -> (String, [usize; 2]) {
    (name + ".weight", [inputs, outputs])
}

struct LayerNames {
    matrices: Vec<(String, [usize; 2])>,
    vectors: Vec<(String, Vec<usize>)>,
}

fn layer_names(cfg: &Qwen35Config, layer: usize) -> LayerNames {
    let name = |suffix: &str| format!("blk.{layer}.{suffix}");
    let (h, f) = (cfg.embedding_length, cfg.feed_forward_length);
    let mut matrices = vec![
        matrix(name("ffn_gate"), h, f),
        matrix(name("ffn_up"), h, f),
        matrix(name("ffn_down"), f, h),
    ];
    let mut vectors = vec![
        (name("attn_norm.weight"), vec![h]),
        (name("post_attention_norm.weight"), vec![h]),
    ];
    if cfg.recurrent[layer] {
        let (channels, heads) = (cfg.delta_channels(), cfg.delta.value_heads);
        matrices.extend([
            matrix(name("attn_qkv"), h, channels),
            matrix(name("attn_gate"), h, cfg.delta_width()),
            matrix(name("ssm_alpha"), h, heads),
            matrix(name("ssm_beta"), h, heads),
            matrix(name("ssm_out"), cfg.delta_width(), h),
        ]);
        vectors.extend([
            (name("ssm_conv1d.weight"), vec![cfg.conv_kernel, channels]),
            (name("ssm_dt.bias"), vec![heads]),
            (name("ssm_a"), vec![heads]),
            (name("ssm_norm.weight"), vec![cfg.delta.width]),
        ]);
    } else {
        let (q, kv) = (cfg.heads * cfg.head_width, cfg.kv_heads * cfg.head_width);
        matrices.extend([
            matrix(name("attn_q"), h, 2 * q),
            matrix(name("attn_k"), h, kv),
            matrix(name("attn_v"), h, kv),
            matrix(name("attn_output"), q, h),
        ]);
        vectors.extend([
            (name("attn_q_norm.weight"), vec![cfg.head_width]),
            (name("attn_k_norm.weight"), vec![cfg.head_width]),
        ]);
    }
    LayerNames { matrices, vectors }
}

#[derive(Debug)]
struct DeltaWeights {
    qkv: GgufMatrix,
    gate: GgufMatrix,
    alpha: GgufMatrix,
    beta: GgufMatrix,
    out: GgufMatrix,
    conv: Vec<f32>,
    /// Added to `alpha`'s product.
    bias: Vec<f32>,
    /// What the softplus of that is multiplied by: negative, so the state fades.
    decay: Vec<f32>,
    norm: Vec<f32>,
}

#[derive(Debug)]
struct AttentionWeights {
    /// Each head's queries, then its gate.
    q_and_gate: GgufMatrix,
    k: GgufMatrix,
    v: GgufMatrix,
    out: GgufMatrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

#[derive(Debug)]
enum Mixer {
    Delta(DeltaWeights),
    Attention(AttentionWeights),
}

#[derive(Debug)]
struct Layer {
    norm: Vec<f32>,
    mixer: Mixer,
    ffn_norm: Vec<f32>,
    ffn_gate: GgufMatrix,
    ffn_up: GgufMatrix,
    ffn_down: GgufMatrix,
}

/// What the layers keep of the text so far. A DeltaNet's part can't be cut back to an
/// earlier token: to return to one, keep a clone of the state from then.
#[derive(Debug, Clone)]
pub struct Qwen35State {
    tokens: usize,
    layers: Vec<LayerState>,
}

#[derive(Debug, Clone)]
enum LayerState {
    Delta {
        /// The last rows that went into the convolution, one fewer than its kernel.
        recent: Vec<f32>,
        matrices: Vec<f32>,
    },
    Attention {
        k: Vec<f32>,
        v: Vec<f32>,
    },
}

impl Qwen35State {
    /// Tokens read so far.
    pub fn len(&self) -> usize {
        self.tokens
    }

    pub fn is_empty(&self) -> bool {
        self.tokens == 0
    }
}

/// Called with each step's name, as llama.cpp calls it, and its values, a row a token.
type Observer<'a> = &'a mut dyn FnMut(&str, &[f32]);

#[derive(Debug)]
pub struct Qwen35Model {
    config: Qwen35Config,
    kernels: SharedKernelBackend,
    embedding: GgufMatrix,
    layers: Vec<Layer>,
    output_norm: Vec<f32>,
    /// `None` where the embedding table is used.
    output: Option<GgufMatrix>,
}

impl Qwen35Model {
    pub fn load(path: &Path, kernels: SharedKernelBackend) -> Result<Self> {
        let manifest = inspect_gguf(path)?;
        let cfg = Qwen35Config::try_from(&manifest)?;
        let h = cfg.embedding_length;
        let names: Vec<LayerNames> = (0..cfg.layers).map(|l| layer_names(&cfg, l)).collect();
        let mut matrices = vec![matrix("token_embd".into(), h, cfg.vocab)];
        if cfg.own_output {
            matrices.push(matrix("output".into(), h, cfg.vocab));
        }
        matrices.extend(names.iter().flat_map(|n| n.matrices.iter().cloned()));
        let mut vectors = vec![("output_norm.weight".to_string(), vec![h])];
        vectors.extend(names.iter().flat_map(|n| n.vectors.iter().cloned()));
        let known = matrices.iter().map(|(name, _)| name.as_str());
        let known = known.chain(vectors.iter().map(|(name, _)| name.as_str()));
        refuse_other_tensors(&manifest, &cfg, &known.collect())?;

        let mut matrices = GgufMatrix::load_all(path, &matrices)?.into_iter();
        let mut vectors = load_vectors(path, &vectors)?.into_iter();
        // The order is that of the names above.
        let mut m = || matrices.next().expect("a matrix for every name");
        let mut v = || vectors.next().expect("a vector for every name");
        let embedding = m();
        let output = cfg.own_output.then(&mut m);
        let output_norm = v();
        let layers = (cfg.recurrent.iter())
            .map(|&recurrent| {
                let (ffn_gate, ffn_up, ffn_down) = (m(), m(), m());
                let (norm, ffn_norm) = (v(), v());
                let mixer = if recurrent {
                    Mixer::Delta(DeltaWeights {
                        qkv: m(),
                        gate: m(),
                        alpha: m(),
                        beta: m(),
                        out: m(),
                        conv: v(),
                        bias: v(),
                        decay: v(),
                        norm: v(),
                    })
                } else {
                    Mixer::Attention(AttentionWeights {
                        q_and_gate: m(),
                        k: m(),
                        v: m(),
                        out: m(),
                        q_norm: v(),
                        k_norm: v(),
                    })
                };
                Layer {
                    norm,
                    mixer,
                    ffn_norm,
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                }
            })
            .collect();
        Ok(Self {
            config: cfg,
            kernels,
            embedding,
            layers,
            output_norm,
            output,
        })
    }

    pub fn config(&self) -> &Qwen35Config {
        &self.config
    }

    /// The state before the first token.
    pub fn new_state(&self) -> Qwen35State {
        let cfg = &self.config;
        let layers = cfg.recurrent.iter().map(|&recurrent| {
            if recurrent {
                LayerState::Delta {
                    recent: vec![0.0; (cfg.conv_kernel - 1) * cfg.delta_channels()],
                    matrices: vec![0.0; cfg.delta.state_len()],
                }
            } else {
                LayerState::Attention {
                    k: Vec::new(),
                    v: Vec::new(),
                }
            }
        });
        Qwen35State {
            tokens: 0,
            layers: layers.collect(),
        }
    }

    /// Read `tokens` on from `state`, and return the logits after each of them from the
    /// `first`th on, a row of the vocabulary each. The result does not depend on how a
    /// text is divided into calls. If a kernel fails, the state is lost, and says so
    /// when it is used again.
    pub fn extend(
        &self,
        state: &mut Qwen35State,
        tokens: &[TokenId],
        first: usize,
    ) -> Result<Vec<f32>> {
        self.extend_observed(state, tokens, first, &mut |_, _| {})
    }

    /// [`Self::extend`], showing every step on the way.
    #[doc(hidden)]
    pub fn extend_observed(
        &self,
        state: &mut Qwen35State,
        tokens: &[TokenId],
        first: usize,
        seen: Observer<'_>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        if state.layers.len() != self.layers.len() {
            let message = "not a state of this model, or lost in a failed step".to_string();
            return Err(refused("state", message));
        }
        cfg.check_tokens(tokens, first, state.tokens)?;

        let (rows, h) = (tokens.len(), cfg.embedding_length);
        let mut hidden = Vec::with_capacity(rows * h);
        for token in tokens {
            self.embedding.row_into(token.0 as usize, &mut hidden)?;
        }
        seen("model.input_embed", &hidden);

        let mut layers = std::mem::take(&mut state.layers);
        for (index, (layer, kept)) in self.layers.iter().zip(&mut layers).enumerate() {
            self.step(index, layer, kept, state.tokens, &mut hidden, seen)?;
        }

        let wanted = self.norm(&hidden[first * h..], &self.output_norm)?;
        seen("result_norm", &wanted);
        let output = self.output.as_ref().unwrap_or(&self.embedding);
        let logits = output.project(self.kernels.as_ref(), &wanted, rows - first)?;
        seen("result_output", &logits);
        state.layers = layers;
        state.tokens += rows;
        Ok(logits)
    }

    /// One layer: `hidden` holds a row a token, and `kept` what `past` tokens left.
    fn step(
        &self,
        index: usize,
        layer: &Layer,
        kept: &mut LayerState,
        past: usize,
        hidden: &mut [f32],
        seen: Observer<'_>,
    ) -> Result<()> {
        let rows = hidden.len() / self.config.embedding_length;
        let mut see = |name: &str, x: &[f32]| seen(&format!("{name}-{index}"), x);
        let x = self.norm(hidden, &layer.norm)?;
        see("attn_norm", &x);
        let mixed = match (&layer.mixer, kept) {
            (Mixer::Delta(w), LayerState::Delta { recent, matrices }) => {
                self.delta(w, &x, rows, recent, matrices, &mut see)?
            }
            (Mixer::Attention(w), LayerState::Attention { k, v }) => {
                self.attention(w, &x, past, k, v, &mut see)?
            }
            _ => return Err(refused("state", "of another model".to_string())),
        };
        add(hidden, &mixed);
        see("attn_residual", hidden);
        let x = self.norm(hidden, &layer.ffn_norm)?;
        see("attn_post_norm", &x);
        let out = self.feed_forward(layer, &x, rows)?;
        see("ffn_out", &out);
        add(hidden, &out);
        see("l_out", hidden);
        Ok(())
    }

    /// One layer alone, from the start of a text, on `hidden` as another program has it:
    /// so that a difference can be traced to the layer that makes it.
    #[doc(hidden)]
    pub fn layer_observed(
        &self,
        index: usize,
        hidden: &mut [f32],
        seen: Observer<'_>,
    ) -> Result<()> {
        let kept = &mut self.new_state().layers[index];
        self.step(index, &self.layers[index], kept, 0, hidden, seen)
    }

    fn norm(&self, x: &[f32], weight: &[f32]) -> Result<Vec<f32>> {
        let mut out = vec![0.0; x.len()];
        let (rows, eps) = (x.len() / weight.len(), self.config.rms_norm_eps);
        self.kernels
            .rmsnorm(x, rows, weight.len(), weight, eps, &mut out)?;
        Ok(out)
    }

    fn feed_forward(&self, layer: &Layer, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let kernels = self.kernels.as_ref();
        let mut gate = layer.ffn_gate.project(kernels, x, rows)?;
        silu_inplace(&mut gate);
        multiply(&mut gate, &layer.ffn_up.project(kernels, x, rows)?);
        layer.ffn_down.project(kernels, &gate, rows)
    }

    fn delta(
        &self,
        w: &DeltaWeights,
        x: &[f32],
        rows: usize,
        recent: &mut Vec<f32>,
        matrices: &mut [f32],
        see: Observer<'_>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let kernels = self.kernels.as_ref();
        let channels = cfg.delta_channels();

        let mixed = w.qkv.project(kernels, x, rows)?;
        see("linear_attn_qkv_mixed", &mixed);
        let mut z = w.gate.project(kernels, x, rows)?;
        see("z", &z);
        let mut rate = w.beta.project(kernels, x, rows)?;
        sigmoid_inplace(&mut rate);
        see("beta_sigmoid", &rate);
        let mut log_decay = w.alpha.project(kernels, x, rows)?;
        for row in log_decay.chunks_exact_mut(cfg.delta.value_heads) {
            for ((x, bias), decay) in row.iter_mut().zip(&w.bias).zip(&w.decay) {
                *x = softplus(*x + bias) * decay;
            }
        }
        see("gate", &log_decay);

        recent.extend_from_slice(&mixed);
        let mut qkv = vec![0.0; rows * channels];
        causal_depthwise(recent, &w.conv, channels, cfg.conv_kernel, &mut qkv)?;
        recent.drain(..rows * channels);
        see("conv_output_raw", &qkv);
        silu_inplace(&mut qkv);

        let key_width = cfg.delta.key_heads * cfg.delta.width;
        let part = |from: usize, len: usize| -> Vec<f32> {
            qkv.chunks_exact(channels)
                .flat_map(|row| &row[from..from + len])
                .copied()
                .collect()
        };
        let (mut q, mut k) = (part(0, key_width), part(key_width, key_width));
        let v = part(2 * key_width, cfg.delta_width());
        l2_normalize_rows(&mut q, cfg.delta.width, cfg.rms_norm_eps);
        l2_normalize_rows(&mut k, cfg.delta.width, cfg.rms_norm_eps);
        see("q_conv_predelta", &q);
        see("k_conv_predelta", &k);

        let mut out = vec![0.0; v.len()];
        let tokens = DeltaNetRows {
            q: &q,
            k: &k,
            v: &v,
            log_decay: &log_decay,
            rate: &rate,
        };
        gated_delta_net(rows, cfg.delta, tokens, matrices, &mut out)?;
        see("attn_output", &out);
        let mut out = self.norm(&out, &w.norm)?;
        silu_inplace(&mut z);
        multiply(&mut out, &z);
        see("final_output", &out);
        let out = w.out.project(kernels, &out, rows)?;
        see("linear_attn_out", &out);
        Ok(out)
    }

    fn attention(
        &self,
        w: &AttentionWeights,
        x: &[f32],
        past: usize,
        keys: &mut Vec<f32>,
        values: &mut Vec<f32>,
        see: Observer<'_>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let kernels = self.kernels.as_ref();
        let width = cfg.head_width;
        let rows = x.len() / cfg.embedding_length;

        let both = w.q_and_gate.project(kernels, x, rows)?;
        see("Qcur_full", &both);
        let half = |from: usize| -> Vec<f32> {
            both.chunks_exact(2 * width)
                .flat_map(|head| &head[from..from + width])
                .copied()
                .collect()
        };
        let mut q = self.norm(&half(0), &w.q_norm)?;
        see("Qcur_normed", &q);
        let mut k = self.norm(&w.k.project(kernels, x, rows)?, &w.k_norm)?;
        see("Kcur_normed", &k);
        self.turn(&mut q, cfg.heads, past)?;
        self.turn(&mut k, cfg.kv_heads, past)?;
        see("Qcur", &q);
        see("Kcur", &k);
        keys.extend_from_slice(&k);
        values.extend_from_slice(&w.v.project(kernels, x, rows)?);

        // A row sees itself and what came before, in the same way whether the row is
        // read alone or with others.
        let (q_row, kv_row) = (cfg.heads * width, cfg.kv_heads * width);
        let mut out = vec![0.0; rows * q_row];
        let attend = |(row, (q, out)): (usize, (&[f32], &mut [f32]))| {
            let visible = past + row + 1;
            let (k, v) = (&keys[..visible * kv_row], &values[..visible * kv_row]);
            let (heads, kv_heads) = (cfg.heads, cfg.kv_heads);
            kernels.scaled_dot_product_attention_incremental(
                q, k, v, visible, heads, kv_heads, width, out,
            )
        };
        match kernels.cpu_thread_pool() {
            Some(pool) => pool.install(|| {
                (q.par_chunks_exact(q_row)
                    .zip(out.par_chunks_exact_mut(q_row)))
                .enumerate()
                .try_for_each(attend)
            })?,
            None => (q.chunks_exact(q_row).zip(out.chunks_exact_mut(q_row)))
                .enumerate()
                .try_for_each(attend)?,
        }
        see("attn_pregate", &out);
        for (out, gate) in out.iter_mut().zip(half(width)) {
            *out *= sigmoid(gate);
        }
        see("attn_gated", &out);
        let out = w.out.project(kernels, &out, rows)?;
        see("attn_output", &out);
        Ok(out)
    }

    /// Turn the first values of every head by its row's position; the rest stay.
    fn turn(&self, x: &mut [f32], heads: usize, first_position: usize) -> Result<()> {
        let cfg = &self.config;
        for (at, head) in x.chunks_exact_mut(cfg.head_width).enumerate() {
            self.kernels.rope_apply_inplace_with_arithmetic(
                &mut head[..cfg.rope_width],
                cfg.rope_width,
                first_position + at / heads,
                cfg.rope_freq_base,
                None,
                RopeArithmetic::GgmlX86,
            )?;
        }
        Ok(())
    }
}

/// A tensor nobody reads is a part of the model nobody computes.
fn refuse_other_tensors(
    manifest: &GgufManifest,
    cfg: &Qwen35Config,
    known: &BTreeSet<&str>,
) -> Result<()> {
    let ahead = |name: &str| {
        let block = name.strip_prefix("blk.").and_then(|n| n.split('.').next());
        block
            .and_then(|n| n.parse().ok())
            .is_some_and(|n: usize| n >= cfg.layers)
    };
    let names = manifest.tensors.iter().map(|t| t.name.as_str());
    match names
        .filter(|name| !ahead(name))
        .find(|name| !known.contains(name))
    {
        Some(name) => Err(invalid(name, "this tensor has no place in the model")),
        None => Ok(()),
    }
}

/// `ln(1 + exp(x))`, and `x` itself where the two are the same: ggml's.
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

fn multiply(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x *= y);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ocelotl_loader::{GgufMetadataEntry, GgufTensorEntry};

    fn manifest() -> GgufManifest {
        let file = "../../fixtures/qwen35/tiny/model.gguf";
        inspect_gguf(&Path::new(env!("CARGO_MANIFEST_DIR")).join(file)).unwrap()
    }

    fn with(key: &str, value: GgufMetadataValue) -> Result<Qwen35Config> {
        let mut m = manifest();
        m.metadata.retain(|entry| entry.key != key);
        let key = key.to_string();
        m.metadata.push(GgufMetadataEntry { key, value });
        Qwen35Config::try_from(&m)
    }

    #[test]
    fn the_settings_are_read_from_the_file() {
        let cfg = Qwen35Config::try_from(&manifest()).unwrap();
        let want = Qwen35Config {
            context_length: 256,
            layers: 5,
            embedding_length: 16,
            feed_forward_length: 24,
            heads: 4,
            kv_heads: 2,
            head_width: 12,
            rope_width: 8,
            rope_freq_base: 10000.0,
            rms_norm_eps: 1e-6,
            delta: DeltaNetShape {
                key_heads: 2,
                value_heads: 6,
                width: 4,
            },
            conv_kernel: 4,
            recurrent: vec![true, true, true, false, true],
            vocab: 64,
            own_output: true,
        };
        assert_eq!(cfg, want);
    }

    #[test]
    fn the_kinds_of_layers_can_be_listed_or_counted() {
        use GgufMetadataValue::{BoolArray, U32};
        let listed = vec![false, true, true, true, true];
        let cfg = with(
            "qwen35.attention.recurrent_layers",
            BoolArray(listed.clone()),
        );
        assert_eq!(cfg.unwrap().recurrent, listed);
        assert!(
            with(
                "qwen35.attention.recurrent_layers",
                BoolArray(vec![true; 4])
            )
            .is_err()
        );
        let cfg = with("qwen35.full_attention_interval", U32(2)).unwrap();
        assert_eq!(cfg.recurrent, [true, false, true, false, true]);
        // Layers that guess ahead are blocks of the file and not of the text model.
        let cfg = with("qwen35.nextn_predict_layers", U32(1)).unwrap();
        assert_eq!((cfg.layers, cfg.recurrent.len()), (4, 4));
        assert!(with("qwen35.nextn_predict_layers", U32(5)).is_err());
    }

    #[test]
    fn settings_that_do_not_fit_are_refused() {
        use GgufMetadataValue::{I32Array, String, U32};
        for (key, value) in [
            ("general.architecture", String("qwen35moe".into())),
            ("qwen35.attention.head_count", U32(3)),
            ("qwen35.attention.value_length", U32(8)),
            ("qwen35.rope.dimension_count", U32(14)),
            ("qwen35.rope.dimension_count", U32(7)),
            ("qwen35.rope.scaling.type", String("yarn".into())),
            ("qwen35.rope.dimension_sections", I32Array(vec![2, 1, 1])),
            (
                "qwen35.rope.dimension_sections",
                I32Array(vec![2, 1, 1, -1]),
            ),
            ("qwen35.rope.dimension_sections", I32Array(vec![1, 1, 1, 1])),
            ("qwen35.ssm.time_step_rank", U32(5)),
            ("qwen35.ssm.inner_size", U32(32)),
            ("qwen35.ssm.conv_kernel", U32(0)),
            ("qwen35.embedding_length", U32(32)),
        ] {
            assert!(with(key, value.clone()).is_err(), "{key} = {value:?}");
        }
    }

    /// Qwen3.5's own sections reach every one of its 32 pairs, and no fourth position.
    #[test]
    fn a_text_position_must_reach_every_pair() {
        assert!(text_turns_as_one([11, 11, 10, 0], 32));
        assert!(!text_turns_as_one([11, 10, 10, 1], 32));
        assert!(!text_turns_as_one([16, 8, 8, 0], 32));
        assert!(!text_turns_as_one([0; 4], 32));
    }

    #[test]
    fn a_tensor_without_a_place_is_refused() {
        let mut m = manifest();
        let cfg = Qwen35Config::try_from(&m).unwrap();
        let names: Vec<String> = m.tensors.iter().map(|t| t.name.clone()).collect();
        let known = names.iter().map(String::as_str).collect();
        refuse_other_tensors(&m, &cfg, &known).unwrap();
        let mut extra = |name: &str| {
            let first = m.tensors[0].clone();
            m.tensors.push(GgufTensorEntry {
                name: name.to_string(),
                ..first
            });
            refuse_other_tensors(&m, &cfg, &known)
        };
        extra("blk.5.attn_q.weight").unwrap();
        let error = extra("blk.4.attn_q.bias").unwrap_err().to_string();
        assert!(error.contains("no place"), "{error}");
    }
}
