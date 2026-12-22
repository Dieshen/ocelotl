//! Gemma4 GGUF metadata contract.
//!
//! Gemma4 support starts as an inspect/reject path. `ocelotl-loader` owns the
//! GGUF parser; this module projects the loader-owned manifest into the
//! Gemma4-specific facts the model layer must preserve before any execution
//! path is allowed to run.

use ocelotl_core::{
    InvalidModelError, InvalidRequestError, OcelotlError, Result, TokenId, UnsupportedError,
};
use ocelotl_kernels::{
    Bf16Activations, Bf16MatrixRef, GgmlKQuantKind, GgmlKQuantMatrixRef, KernelBackend,
    Q8_0_BLOCK_BYTES, Q8_0Activations, Q8_0MatrixRef, QK8_0, RopeArithmetic,
    default_kernel_backend,
};
use ocelotl_loader::{
    GgmlTensorType, GgufManifest, GgufMetadataType, GgufMetadataValue, GgufQuantizedRows,
    GgufTensorEntry, LoadedGgufKQuantTensorBytes, LoadedTensor, SupportedDtype, inspect_gguf,
    load_gguf_k_quant_tensors_bytes, load_gguf_tensors_dequantized_f32, load_gguf_tensors_f32,
};
use std::{
    collections::{BTreeMap, BTreeSet, btree_map::Entry},
    path::Path,
    sync::Arc,
};

#[cfg(feature = "_gpu")]
pub mod device;

const GEMMA4_ARCHITECTURE: &str = "gemma4";
const GEMMA4_TEXT_ATTENTION_SCALE: f32 = 1.0;
const GGUF_FILE_TYPE_Q4_K_M: u32 = 15;
/// llama.cpp `LLAMA_FTYPE_MOSTLY_Q8_0`.
const GGUF_FILE_TYPE_Q8_0: u32 = 7;
const GGML_K_QUANT_BLOCK_ELEMENTS: usize = 256;
const GGML_Q4_K_BLOCK_BYTES: usize = 144;
const GGML_Q5_K_BLOCK_BYTES: usize = 176;
const GGML_Q6_K_BLOCK_BYTES: usize = 210;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Gemma4Quantization {
    Unquantized,
    Q4KM,
    Q8_0,
    FileType(u32),
}

impl Gemma4Quantization {
    fn from_file_type(file_type: u32) -> Self {
        match file_type {
            0 => Self::Unquantized,
            GGUF_FILE_TYPE_Q4_K_M => Self::Q4KM,
            GGUF_FILE_TYPE_Q8_0 => Self::Q8_0,
            other => Self::FileType(other),
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::Unquantized => "unquantized".to_string(),
            Self::Q4KM => "q4_k_m".to_string(),
            Self::Q8_0 => "q8_0".to_string(),
            Self::FileType(file_type) => format!("gguf_file_type_{file_type}"),
        }
    }
}

/// Whether the GPU model may run this quantization: only those whose GPU logits
/// have been validated (docs/validation/parity.md). Q4_K_M passes the llama.cpp
/// gate. Q8_0 misses its p99 limit, and is accepted because it is closer to the
/// original model than llama.cpp's own CPU and CUDA runs are.
#[cfg(any(test, feature = "_gpu"))]
fn ensure_gpu_validated(quantization: &Gemma4Quantization) -> Result<()> {
    match quantization {
        Gemma4Quantization::Q4KM | Gemma4Quantization::Q8_0 => Ok(()),
        other => Err(OcelotlError::Unsupported(UnsupportedError {
            feature: "Gemma4 on the GPU".to_string(),
            requested: Some(other.label()),
            supported: vec!["q4_k_m".to_string(), "q8_0".to_string()],
        })),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4Config {
    pub context_length: usize,
    pub block_count: usize,
    pub embedding_length: usize,
    pub embedding_length_per_layer_input: usize,
    pub feed_forward_length: usize,
    pub attention_head_count: usize,
    pub attention_head_count_kv: usize,
    pub attention_key_length: usize,
    pub attention_value_length: usize,
    pub attention_key_length_swa: usize,
    pub attention_value_length_swa: usize,
    pub rope_dimension_count: usize,
    pub rope_dimension_count_swa: usize,
    pub rope_freq_base: f32,
    pub rope_freq_base_swa: f32,
    pub rms_norm_eps: f32,
    pub attention_sliding_window: Option<usize>,
    pub attention_shared_kv_layers: Option<usize>,
    pub attention_sliding_window_pattern: Option<Vec<bool>>,
    pub final_logit_softcap: Option<f32>,
    pub tokenizer_model: Option<String>,
    pub tokenizer_token_count: usize,
    pub quantization: Gemma4Quantization,
    pub has_quantized_tensors: bool,
    pub tensor_count: usize,
    pub multimodal: bool,
}

impl Gemma4Config {
    pub fn requires_dequant_policy(&self) -> bool {
        matches!(
            self.quantization,
            Gemma4Quantization::Q4KM | Gemma4Quantization::Q8_0 | Gemma4Quantization::FileType(_)
        ) || self.has_quantized_tensors
    }

    /// Return `Ok(())` only for the explicitly supported MF.7 text-forward
    /// subset. Real Gemma4 GGUF artifacts still fail here because they carry
    /// multimodal features whose execution semantics are not implemented yet.
    pub fn ensure_supported_for_text_forward(&self) -> Result<()> {
        let mut requested = Vec::new();

        if self.multimodal {
            requested.push("multimodal".to_string());
        }
        match (&self.quantization, self.has_quantized_tensors) {
            (Gemma4Quantization::Unquantized, false)
            | (Gemma4Quantization::Q4KM, true)
            | (Gemma4Quantization::Q8_0, true) => {}
            (Gemma4Quantization::Unquantized, true) => {
                requested
                    .push("quantization_metadata=unquantized_with_quantized_tensors".to_string());
            }
            (Gemma4Quantization::Q4KM, false) => {
                requested
                    .push("quantization_metadata=q4_k_m_without_quantized_tensors".to_string());
            }
            (Gemma4Quantization::Q8_0, false) => {
                requested.push("quantization_metadata=q8_0_without_quantized_tensors".to_string());
            }
            (Gemma4Quantization::FileType(_), _) => {
                requested.push(format!("quantization={}", self.quantization.label()));
            }
        }
        if self.attention_key_length != self.attention_value_length {
            requested.push("distinct_global_key_value_widths".to_string());
        }
        if self.attention_key_length_swa != self.attention_value_length_swa {
            requested.push("distinct_swa_key_value_widths".to_string());
        }
        if self.rope_dimension_count != self.attention_key_length
            || self.rope_dimension_count_swa != self.attention_key_length_swa
        {
            requested.push("rope_frequency_table_or_partial_rope".to_string());
        }

        if requested.is_empty() {
            return Ok(());
        }

        Err(OcelotlError::from(UnsupportedError {
            feature: "gemma4.text_forward_features".to_string(),
            requested: Some(requested.join(",")),
            supported: vec![
                "text-only dense F32/dequantized-F32 subset with full or sliding-window causal attention, GGUF sliding-window pattern metadata, shared-KV reuse, layer-specific SWA/global widths, and final logit softcap"
                    .to_string(),
            ],
        }))
    }

    pub fn ensure_supported_for_execution(&self) -> Result<()> {
        let mut requested = Vec::new();

        if self.multimodal {
            requested.push("multimodal".to_string());
        }
        if self.attention_sliding_window.is_some() {
            requested.push("sliding_window_attention".to_string());
        }
        if self.attention_shared_kv_layers.is_some() {
            requested.push("shared_kv_layers".to_string());
        }
        if self.final_logit_softcap.is_some() {
            requested.push("final_logit_softcap".to_string());
        }
        if self.requires_dequant_policy() {
            requested.push(format!("quantization={}", self.quantization.label()));
        }

        if requested.is_empty() {
            return Ok(());
        }

        Err(OcelotlError::from(UnsupportedError {
            feature: "gemma4.execution_features".to_string(),
            requested: Some(requested.join(",")),
            supported: vec!["none for Gemma4 execution yet".to_string()],
        }))
    }
}

impl TryFrom<&GgufManifest> for Gemma4Config {
    type Error = OcelotlError;

    fn try_from(manifest: &GgufManifest) -> Result<Self> {
        let architecture = metadata_string(manifest, "general.architecture")?;
        if architecture != GEMMA4_ARCHITECTURE {
            return Err(OcelotlError::from(UnsupportedError {
                feature: "gemma4.architecture".to_string(),
                requested: Some(architecture),
                supported: vec![GEMMA4_ARCHITECTURE.to_string()],
            }));
        }

        let context_length = required_usize(manifest, "gemma4.context_length")?;
        let block_count = required_usize(manifest, "gemma4.block_count")?;
        let embedding_length = required_usize(manifest, "gemma4.embedding_length")?;
        let embedding_length_per_layer_input =
            required_usize(manifest, "gemma4.embedding_length_per_layer_input")?;
        let feed_forward_length = required_usize(manifest, "gemma4.feed_forward_length")?;
        let attention_head_count = required_usize(manifest, "gemma4.attention.head_count")?;
        let attention_head_count_kv = required_usize(manifest, "gemma4.attention.head_count_kv")?;
        let attention_key_length = required_usize(manifest, "gemma4.attention.key_length")?;
        let attention_value_length = required_usize(manifest, "gemma4.attention.value_length")?;
        let attention_key_length_swa = required_usize(manifest, "gemma4.attention.key_length_swa")?;
        let attention_value_length_swa =
            required_usize(manifest, "gemma4.attention.value_length_swa")?;
        let rope_dimension_count = required_usize(manifest, "gemma4.rope.dimension_count")?;
        let rope_dimension_count_swa = required_usize(manifest, "gemma4.rope.dimension_count_swa")?;
        let rope_freq_base = required_f32(manifest, "gemma4.rope.freq_base")?;
        let rope_freq_base_swa = required_f32(manifest, "gemma4.rope.freq_base_swa")?;
        let rms_norm_eps = required_f32(manifest, "gemma4.attention.layer_norm_rms_epsilon")?;
        let quantization =
            Gemma4Quantization::from_file_type(required_u32(manifest, "general.file_type")?);

        validate_positive("gemma4.context_length", context_length)?;
        validate_positive("gemma4.block_count", block_count)?;
        validate_positive("gemma4.embedding_length", embedding_length)?;
        validate_positive(
            "gemma4.embedding_length_per_layer_input",
            embedding_length_per_layer_input,
        )?;
        validate_positive("gemma4.feed_forward_length", feed_forward_length)?;
        validate_positive("gemma4.attention.head_count", attention_head_count)?;
        validate_positive("gemma4.attention.head_count_kv", attention_head_count_kv)?;
        validate_positive("gemma4.attention.key_length", attention_key_length)?;
        validate_positive("gemma4.attention.value_length", attention_value_length)?;
        validate_positive("gemma4.attention.key_length_swa", attention_key_length_swa)?;
        validate_positive(
            "gemma4.attention.value_length_swa",
            attention_value_length_swa,
        )?;
        validate_positive("gemma4.rope.dimension_count", rope_dimension_count)?;
        validate_positive("gemma4.rope.dimension_count_swa", rope_dimension_count_swa)?;
        validate_finite_positive("gemma4.rope.freq_base", rope_freq_base)?;
        validate_finite_positive("gemma4.rope.freq_base_swa", rope_freq_base_swa)?;
        validate_finite_positive("gemma4.attention.layer_norm_rms_epsilon", rms_norm_eps)?;

        if attention_head_count % attention_head_count_kv != 0 {
            return Err(invalid(
                "gemma4.attention.head_count",
                &format!(
                    "must be divisible by gemma4.attention.head_count_kv ({attention_head_count_kv}); got {attention_head_count}"
                ),
            ));
        }

        let tokenizer_token_count = tokenizer_token_count(manifest)?;
        let attention_sliding_window = optional_usize(manifest, "gemma4.attention.sliding_window")?;
        let attention_shared_kv_layers =
            optional_usize(manifest, "gemma4.attention.shared_kv_layers")?;
        let attention_sliding_window_pattern =
            optional_bool_array(manifest, "gemma4.attention.sliding_window_pattern")?;
        let final_logit_softcap = optional_f32(manifest, "gemma4.final_logit_softcapping")?;

        if let Some(value) = attention_sliding_window {
            validate_positive("gemma4.attention.sliding_window", value)?;
        }
        if let Some(value) = attention_shared_kv_layers {
            validate_positive("gemma4.attention.shared_kv_layers", value)?;
        }
        if let Some(pattern) = &attention_sliding_window_pattern {
            validate_sliding_window_pattern_len(pattern, block_count)?;
        }
        if let Some(value) = final_logit_softcap {
            validate_finite_positive("gemma4.final_logit_softcapping", value)?;
        }

        Ok(Self {
            context_length,
            block_count,
            embedding_length,
            embedding_length_per_layer_input,
            feed_forward_length,
            attention_head_count,
            attention_head_count_kv,
            attention_key_length,
            attention_value_length,
            attention_key_length_swa,
            attention_value_length_swa,
            rope_dimension_count,
            rope_dimension_count_swa,
            rope_freq_base,
            rope_freq_base_swa,
            rms_norm_eps,
            attention_sliding_window,
            attention_shared_kv_layers,
            attention_sliding_window_pattern,
            final_logit_softcap,
            tokenizer_model: optional_string(manifest, "tokenizer.ggml.model"),
            tokenizer_token_count,
            quantization,
            has_quantized_tensors: manifest
                .tensors
                .iter()
                .any(|tensor| is_quantized_tensor_type(tensor.tensor_type)),
            tensor_count: manifest.tensors.len(),
            multimodal: true,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Gemma4TensorKind {
    F32,
    BF16,
    /// A matmul weight: K-quantized (Q4_K/Q5_K/Q6_K, run by the native
    /// kernels) or dense float (F32/F16/BF16, run on its exact f32 values).
    /// Uploads differ in which projections they quantize, so the contract is
    /// the role, not one upload's quantization mix.
    Projection,
}

struct Gemma4TensorSpec {
    name: String,
    shape: Vec<usize>,
    kind: Gemma4TensorKind,
}

impl Gemma4TensorKind {
    fn is_dense(self) -> bool {
        matches!(self, Self::F32 | Self::BF16)
    }
}

/// Build the canonical, ordered list of GGUF tensor names required by the
/// selected Gemma4 E4B Q4_K_M artifact.
pub fn required_gemma4_tensor_names(config: &Gemma4Config) -> Vec<String> {
    required_gemma4_tensor_specs(config)
        .into_iter()
        .map(|spec| spec.name)
        .collect()
}

/// Build the subset of required Gemma4 tensor names whose GGUF payloads can be
/// loaded losslessly into `LoadedTensor` today.
pub fn required_gemma4_dense_tensor_names(config: &Gemma4Config) -> Vec<String> {
    required_gemma4_tensor_specs(config)
        .into_iter()
        .filter(|spec| spec.kind.is_dense())
        .map(|spec| spec.name)
        .collect()
}

/// Load the dense F32/BF16 Gemma4 tensors from a local GGUF artifact. This is
/// the first value-loading step toward Gemma4 execution; block-quantized matrix
/// tensors remain behind the explicit dequant policy gate.
pub fn load_gemma4_dense_tensors_from_gguf(
    path: impl AsRef<Path>,
) -> Result<(Gemma4Config, Vec<LoadedTensor>)> {
    let path = path.as_ref();
    let manifest = inspect_gguf(path)?;
    let config = Gemma4Config::try_from(&manifest)?;
    validate_gemma4_tensor_inventory(&manifest, &config, Some(path))?;

    let names = required_gemma4_dense_tensor_names(&config);
    let tensors = load_gguf_tensors_f32(path, &names)?;
    validate_gemma4_dense_tensors(&config, &tensors, Some(path))?;
    Ok((config, tensors))
}

/// Load all required Gemma4 GGUF tensors into F32 value space, dequantizing
/// Q4_K/Q5_K/Q6_K matrices through the explicit loader API.
///
/// This proves the artifact can be read as values; it does not make Gemma4
/// executable. `Gemma4Config::ensure_supported_for_execution` remains the
/// conservative full-artifact execution gate until multimodal and
/// real-artifact parity work land.
pub fn load_gemma4_dequantized_tensors_from_gguf(
    path: impl AsRef<Path>,
) -> Result<(Gemma4Config, Vec<LoadedTensor>)> {
    let path = path.as_ref();
    let manifest = inspect_gguf(path)?;
    let config = Gemma4Config::try_from(&manifest)?;
    validate_gemma4_tensor_inventory(&manifest, &config, Some(path))?;

    let names = required_gemma4_tensor_names(&config);
    let tensors = load_gguf_tensors_dequantized_f32(path, &names)?;
    validate_gemma4_dequantized_tensors(&config, &tensors, Some(path))?;
    Ok((config, tensors))
}

/// Build the Gemma4 text decoder from a GGUF file holding each projection
/// once: K-quant projections as native kernel sidecars over their raw blocks,
/// with no dequantized dense copy; only tensors without a native kernel are
/// dequantized to F32. Logits are identical to building from fully dequantized
/// tensors, because the forward pass never reads a dense copy of a native
/// projection.
///
/// `config` is passed in so the caller decides what to run: the text decoder
/// rejects a config that still requests multimodal execution.
pub fn load_gemma4_text_model_from_gguf(
    path: impl AsRef<Path>,
    config: Gemma4Config,
    kernels: Arc<dyn KernelBackend>,
) -> Result<Gemma4TextModel> {
    let path = path.as_ref();
    let manifest = inspect_gguf(path)?;
    validate_gemma4_tensor_inventory(&manifest, &config, Some(path))?;
    let mut native_text = load_gemma4_native_text_projections_from_gguf(path, &config)?;
    let mut native_names = native_projection_tensor_names(&native_text);
    // Embedding tables stay quantized when their type has a block layout.
    // token_embd only with a native lm_head, which is then its only other use.
    let quantized = |name: &str| {
        manifest
            .tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .is_some_and(|tensor| tensor.tensor_type.quant_layout().is_some())
    };
    let mut row_tables = Vec::new();
    if native_text.lm_head.is_some() && quantized("token_embd.weight") {
        row_tables.push("token_embd.weight");
    }
    if quantized("per_layer_token_embd.weight") {
        row_tables.push("per_layer_token_embd.weight");
    }
    for tensor in load_gguf_k_quant_tensors_bytes(path, &row_tables)? {
        let name = tensor.name.clone();
        let rows = Some(GgufQuantizedRows::new(tensor)?);
        if name == "token_embd.weight" {
            native_text.token_embd_rows = rows;
        } else {
            native_text.per_layer_token_embd_rows = rows;
        }
        native_names.insert(name);
    }
    let names: Vec<String> = required_gemma4_tensor_names(&config)
        .into_iter()
        .filter(|name| !native_names.contains(name))
        .collect();
    let tensors = load_gguf_tensors_dequantized_f32(path, &names)?;
    let weights =
        Gemma4TextWeights::from_loaded_tensors_with_native(&config, tensors, &native_text)?;
    Gemma4TextModel::with_kernel_backend_and_native_text_projections(
        config,
        weights,
        kernels,
        native_text,
    )
}

/// GGUF names of the per-layer projections a native kernel computes.
/// `token_embd.weight` is never listed: it is also the embedding lookup table.
fn native_projection_tensor_names(native_text: &Gemma4NativeTextProjections) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for (suffix, projections) in [
        ("attn_q.weight", &native_text.attention.attn_q),
        ("attn_k.weight", &native_text.attention.attn_k),
        ("attn_v.weight", &native_text.attention.attn_v),
        ("attn_output.weight", &native_text.attention.attn_o),
        ("ffn_gate.weight", &native_text.ffn_gate),
        ("ffn_up.weight", &native_text.ffn_up),
        ("ffn_down.weight", &native_text.ffn_down),
        ("inp_gate.weight", &native_text.per_layer_inp_gate),
        ("proj.weight", &native_text.per_layer_proj),
    ] {
        for (layer, projection) in projections.iter().enumerate() {
            if projection.is_some() {
                names.insert(format!("blk.{layer}.{suffix}"));
            }
        }
    }
    names
}

pub fn load_gemma4_native_attn_q_projections_from_gguf(
    path: impl AsRef<Path>,
    config: &Gemma4Config,
) -> Result<Vec<Option<Gemma4NativeProjection>>> {
    let path = path.as_ref();
    validate_gemma4_text_weight_config(config)?;
    let names: Vec<String> = (0..config.block_count)
        .map(|layer| format!("blk.{layer}.attn_q.weight"))
        .collect();
    load_native_k_quant_tensors_or_none(path, &names)?
        .into_iter()
        .enumerate()
        .map(|(layer, tensor)| {
            let attention = gemma4_layer_attention_dims(config, layer, Some(path))?;
            native_attention_projection_from_raw(
                path,
                layer,
                "attn_q.weight",
                config.embedding_length,
                attention.q_width,
                tensor,
            )
        })
        .collect()
}

pub fn load_gemma4_native_attention_projections_from_gguf(
    path: impl AsRef<Path>,
    config: &Gemma4Config,
) -> Result<Gemma4NativeAttentionProjections> {
    let path = path.as_ref();
    validate_gemma4_text_weight_config(config)?;
    let mut names = Vec::with_capacity(config.block_count * 4);
    for layer in 0..config.block_count {
        names.push(format!("blk.{layer}.attn_q.weight"));
        names.push(format!("blk.{layer}.attn_k.weight"));
        names.push(format!("blk.{layer}.attn_v.weight"));
        names.push(format!("blk.{layer}.attn_output.weight"));
    }
    let mut raw_tensors = load_native_k_quant_tensors_or_none(path, &names)?.into_iter();
    let mut attn_q = Vec::with_capacity(config.block_count);
    let mut attn_k = Vec::with_capacity(config.block_count);
    let mut attn_v = Vec::with_capacity(config.block_count);
    let mut attn_o = Vec::with_capacity(config.block_count);
    for layer in 0..config.block_count {
        let attention = gemma4_layer_attention_dims(config, layer, Some(path))?;
        attn_q.push(native_attention_projection_from_raw(
            path,
            layer,
            "attn_q.weight",
            config.embedding_length,
            attention.q_width,
            raw_tensors
                .next()
                .expect("raw attn_q tensor count must match requested names"),
        )?);
        attn_k.push(native_attention_projection_from_raw(
            path,
            layer,
            "attn_k.weight",
            config.embedding_length,
            attention.k_width,
            raw_tensors
                .next()
                .expect("raw attn_k tensor count must match requested names"),
        )?);
        attn_v.push(native_attention_projection_from_raw(
            path,
            layer,
            "attn_v.weight",
            config.embedding_length,
            attention.v_width,
            raw_tensors
                .next()
                .expect("raw attn_v tensor count must match requested names"),
        )?);
        attn_o.push(native_attention_projection_from_raw(
            path,
            layer,
            "attn_output.weight",
            attention.q_width,
            config.embedding_length,
            raw_tensors
                .next()
                .expect("raw attn_output tensor count must match requested names"),
        )?);
    }
    let native_attention = Gemma4NativeAttentionProjections {
        attn_q,
        attn_k,
        attn_v,
        attn_o,
    };
    validate_gemma4_native_attention(config, &native_attention)?;
    Ok(native_attention)
}

/// Load the quantized text-decoder matrices needed by the native Gemma4
/// execution path without first expanding them into F32 weights.
///
/// Dense weights remain available as a compatibility fallback on the model,
/// but every projection returned here is executed through the K-quant kernel.
pub fn load_gemma4_native_text_projections_from_gguf(
    path: impl AsRef<Path>,
    config: &Gemma4Config,
) -> Result<Gemma4NativeTextProjections> {
    let path = path.as_ref();
    validate_gemma4_text_weight_config(config)?;

    let mut names = Vec::with_capacity(config.block_count.saturating_mul(9).saturating_add(1));
    names.push("token_embd.weight".to_string());
    for layer in 0..config.block_count {
        names.push(format!("blk.{layer}.attn_q.weight"));
        names.push(format!("blk.{layer}.attn_k.weight"));
        names.push(format!("blk.{layer}.attn_v.weight"));
        names.push(format!("blk.{layer}.attn_output.weight"));
        names.push(format!("blk.{layer}.ffn_gate.weight"));
        names.push(format!("blk.{layer}.ffn_up.weight"));
        names.push(format!("blk.{layer}.ffn_down.weight"));
        names.push(format!("blk.{layer}.inp_gate.weight"));
        names.push(format!("blk.{layer}.proj.weight"));
    }

    let mut raw_tensors = load_native_k_quant_tensors_or_none(path, &names)?.into_iter();
    let lm_head = raw_tensors
        .next()
        .expect("raw token embedding tensor count must match requested names")
        .map(|tensor| {
            native_projection_from_raw(
                path,
                "token_embd.weight",
                config.embedding_length,
                config.tokenizer_token_count,
                tensor,
            )
        })
        .transpose()?;

    let mut attention = Gemma4NativeAttentionProjections {
        attn_q: Vec::with_capacity(config.block_count),
        attn_k: Vec::with_capacity(config.block_count),
        attn_v: Vec::with_capacity(config.block_count),
        attn_o: Vec::with_capacity(config.block_count),
    };
    let mut ffn_gate = Vec::with_capacity(config.block_count);
    let mut ffn_up = Vec::with_capacity(config.block_count);
    let mut ffn_down = Vec::with_capacity(config.block_count);
    let mut per_layer_inp_gate = Vec::with_capacity(config.block_count);
    let mut per_layer_proj = Vec::with_capacity(config.block_count);

    for layer in 0..config.block_count {
        let dimensions = gemma4_layer_attention_dims(config, layer, Some(path))?;
        attention.attn_q.push(native_attention_projection_from_raw(
            path,
            layer,
            "attn_q.weight",
            config.embedding_length,
            dimensions.q_width,
            raw_tensors
                .next()
                .expect("raw attn_q tensor count must match requested names"),
        )?);
        attention.attn_k.push(native_attention_projection_from_raw(
            path,
            layer,
            "attn_k.weight",
            config.embedding_length,
            dimensions.k_width,
            raw_tensors
                .next()
                .expect("raw attn_k tensor count must match requested names"),
        )?);
        attention.attn_v.push(native_attention_projection_from_raw(
            path,
            layer,
            "attn_v.weight",
            config.embedding_length,
            dimensions.v_width,
            raw_tensors
                .next()
                .expect("raw attn_v tensor count must match requested names"),
        )?);
        attention.attn_o.push(native_attention_projection_from_raw(
            path,
            layer,
            "attn_output.weight",
            dimensions.q_width,
            config.embedding_length,
            raw_tensors
                .next()
                .expect("raw attn_output tensor count must match requested names"),
        )?);

        for (target, suffix, input_features, output_features, count_message) in [
            (
                &mut ffn_gate,
                "ffn_gate.weight",
                config.embedding_length,
                config.feed_forward_length,
                "raw ffn_gate tensor count must match requested names",
            ),
            (
                &mut ffn_up,
                "ffn_up.weight",
                config.embedding_length,
                config.feed_forward_length,
                "raw ffn_up tensor count must match requested names",
            ),
            (
                &mut ffn_down,
                "ffn_down.weight",
                config.feed_forward_length,
                config.embedding_length,
                "raw ffn_down tensor count must match requested names",
            ),
            (
                &mut per_layer_inp_gate,
                "inp_gate.weight",
                config.embedding_length,
                config.embedding_length_per_layer_input,
                "raw inp_gate tensor count must match requested names",
            ),
            (
                &mut per_layer_proj,
                "proj.weight",
                config.embedding_length_per_layer_input,
                config.embedding_length,
                "raw proj tensor count must match requested names",
            ),
        ] {
            let field = format!("blk.{layer}.{suffix}");
            target.push(
                raw_tensors
                    .next()
                    .expect(count_message)
                    .map(|tensor| {
                        native_projection_from_raw(
                            path,
                            &field,
                            input_features,
                            output_features,
                            tensor,
                        )
                    })
                    .transpose()?,
            );
        }
    }

    debug_assert!(raw_tensors.next().is_none());
    let native_text = Gemma4NativeTextProjections {
        attention,
        ffn_gate,
        ffn_up,
        ffn_down,
        per_layer_inp_gate,
        per_layer_proj,
        lm_head,
        token_embd_rows: None,
        per_layer_token_embd_rows: None,
    };
    validate_gemma4_native_text_projections(config, &native_text)?;
    Ok(native_text)
}

/// Validate the selected Gemma4 GGUF header's required tensor inventory without
/// claiming those tensors can execute yet.
pub fn validate_gemma4_tensor_inventory(
    manifest: &GgufManifest,
    config: &Gemma4Config,
    path: Option<&Path>,
) -> Result<()> {
    validate_gemma4_tensor_dimensions(config, path)?;
    for spec in required_gemma4_tensor_specs(config) {
        check_gguf_tensor(manifest, &spec, path)?;
    }
    Ok(())
}

/// Validate loaded dense Gemma4 values against the same model-family contract
/// used for GGUF header inspection.
pub fn validate_gemma4_dense_tensors(
    config: &Gemma4Config,
    tensors: &[LoadedTensor],
    path: Option<&Path>,
) -> Result<()> {
    validate_gemma4_tensor_dimensions(config, path)?;

    let mut by_name = BTreeMap::new();
    for tensor in tensors {
        match by_name.entry(tensor.name.clone()) {
            Entry::Vacant(entry) => {
                entry.insert(tensor);
            }
            Entry::Occupied(_) => {
                return Err(invalid_at(
                    path,
                    &tensor.name,
                    "duplicate Gemma4 dense tensor supplied",
                ));
            }
        }
    }

    for spec in required_gemma4_tensor_specs(config)
        .into_iter()
        .filter(|spec| spec.kind.is_dense())
    {
        let tensor = by_name.remove(&spec.name).ok_or_else(|| {
            invalid_at(path, &spec.name, "required Gemma4 dense tensor is missing")
        })?;
        check_loaded_dense_tensor(tensor, &spec, path)?;
    }

    Ok(())
}

/// Validate all loaded Gemma4 values after explicit K-quant dequantization.
pub fn validate_gemma4_dequantized_tensors(
    config: &Gemma4Config,
    tensors: &[LoadedTensor],
    path: Option<&Path>,
) -> Result<()> {
    validate_gemma4_tensor_dimensions(config, path)?;

    let mut by_name = BTreeMap::new();
    for tensor in tensors {
        match by_name.entry(tensor.name.clone()) {
            Entry::Vacant(entry) => {
                entry.insert(tensor);
            }
            Entry::Occupied(_) => {
                return Err(invalid_at(
                    path,
                    &tensor.name,
                    "duplicate Gemma4 tensor supplied",
                ));
            }
        }
    }

    for spec in required_gemma4_tensor_specs(config) {
        let tensor = by_name
            .remove(&spec.name)
            .ok_or_else(|| invalid_at(path, &spec.name, "required Gemma4 tensor is missing"))?;
        check_loaded_dequantized_tensor(tensor, &spec, path)?;
    }

    Ok(())
}

/// Validate tensors for execution. This is intentionally stricter than
/// inventory validation: Q4_K_M carries quantized block tensors, and Ocelotl
/// does not have a Gemma4 dequant policy yet.
pub fn validate_gemma4_tensors(
    manifest: &GgufManifest,
    config: &Gemma4Config,
    path: Option<&Path>,
) -> Result<()> {
    validate_gemma4_tensor_inventory(manifest, config, path)?;
    if required_gemma4_tensor_specs(config)
        .into_iter()
        .any(|spec| spec.kind == Gemma4TensorKind::Projection)
    {
        return Err(OcelotlError::from(UnsupportedError {
            feature: "gemma4.quantized_tensors".to_string(),
            requested: Some(config.quantization.label()),
            supported: vec!["no Gemma4 dequant policy yet".to_string()],
        }));
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct Gemma4TextLayerWeights {
    /// `[hidden]`.
    pub attn_norm_w: Vec<f32>,
    /// `[hidden, num_attention_heads * attention_key_length]`.
    pub attn_q_w: Vec<f32>,
    /// `[hidden, num_key_value_heads * attention_key_length]`.
    pub attn_k_w: Vec<f32>,
    /// `[hidden, num_key_value_heads * attention_value_length]`.
    pub attn_v_w: Vec<f32>,
    /// `[num_attention_heads * attention_key_length, hidden]`.
    pub attn_o_w: Vec<f32>,
    /// `[attention_key_length]`.
    pub attn_q_norm_w: Vec<f32>,
    /// `[attention_key_length]`.
    pub attn_k_norm_w: Vec<f32>,
    /// `[hidden]`.
    pub ffn_norm_w: Vec<f32>,
    /// `[hidden, feed_forward_length]`.
    pub ffn_gate_w: Vec<f32>,
    /// `[hidden, feed_forward_length]`.
    pub ffn_up_w: Vec<f32>,
    /// `[feed_forward_length, hidden]`.
    pub ffn_down_w: Vec<f32>,
    /// `[hidden]`.
    pub attn_post_norm_w: Vec<f32>,
    /// `[hidden]`.
    pub ffn_post_norm_w: Vec<f32>,
    /// `[hidden, embedding_length_per_layer_input]`.
    pub per_layer_inp_gate_w: Vec<f32>,
    /// `[embedding_length_per_layer_input, hidden]`.
    pub per_layer_proj_w: Vec<f32>,
    /// `[hidden]`.
    pub per_layer_post_norm_w: Vec<f32>,
    /// Scalar applied after the layer residual tail.
    pub layer_output_scale: f32,
}

#[derive(Debug, Clone)]
pub struct Gemma4TextWeights {
    /// `[vocab, hidden]`. `from_loaded_tensors` transposes GGUF's
    /// `[hidden, vocab]` embedding table into this lookup layout.
    pub token_embd: Vec<f32>,
    /// `[vocab, block_count * embedding_length_per_layer_input]`.
    pub per_layer_token_embd: Vec<f32>,
    /// Raw BF16 bits (the only type the loader accepts for it), in GGUF
    /// order: `[block_count * embedding_length_per_layer_input][hidden]`.
    pub per_layer_model_proj_bf16: Vec<u16>,
    /// `[embedding_length_per_layer_input]`.
    pub per_layer_proj_norm_w: Vec<f32>,
    /// `[rope_dimension_count / 2]`.
    pub rope_freqs: Vec<f32>,
    pub layers: Vec<Gemma4TextLayerWeights>,
    /// `[hidden]`.
    pub output_norm_w: Vec<f32>,
    /// `[hidden, vocab]`. For the MF.7 subset this is tied to
    /// `token_embd.weight`; no separate Gemma4 output projection is claimed.
    pub lm_head_w: Vec<f32>,
    pub tie_word_embeddings: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Gemma4NativeProjectionKind {
    Q4K,
    Q5K,
    Q6K,
    /// ggml `block_q8_0`: 32 int8 quants and an f16 scale per block.
    Q8_0,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4NativeProjection {
    pub kind: Gemma4NativeProjectionKind,
    /// GGUF logical input width.
    pub input_features: usize,
    /// GGUF logical output width.
    pub output_features: usize,
    /// Raw GGUF quantized bytes (K-quant or Q8_0) in output-row order.
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4NativeAttentionProjections {
    pub attn_q: Vec<Option<Gemma4NativeProjection>>,
    pub attn_k: Vec<Option<Gemma4NativeProjection>>,
    pub attn_v: Vec<Option<Gemma4NativeProjection>>,
    pub attn_o: Vec<Option<Gemma4NativeProjection>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4NativeTextProjections {
    pub attention: Gemma4NativeAttentionProjections,
    pub ffn_gate: Vec<Option<Gemma4NativeProjection>>,
    pub ffn_up: Vec<Option<Gemma4NativeProjection>>,
    pub ffn_down: Vec<Option<Gemma4NativeProjection>>,
    pub per_layer_inp_gate: Vec<Option<Gemma4NativeProjection>>,
    pub per_layer_proj: Vec<Option<Gemma4NativeProjection>>,
    pub lm_head: Option<Gemma4NativeProjection>,
    /// `token_embd.weight` kept quantized and dequantized one token row at a
    /// time; the dense lookup table is then empty.
    pub token_embd_rows: Option<GgufQuantizedRows>,
    /// `per_layer_token_embd.weight`, likewise.
    pub per_layer_token_embd_rows: Option<GgufQuantizedRows>,
}

impl Gemma4NativeAttentionProjections {
    fn none(block_count: usize) -> Self {
        Self {
            attn_q: vec![None; block_count],
            attn_k: vec![None; block_count],
            attn_v: vec![None; block_count],
            attn_o: vec![None; block_count],
        }
    }
}

impl Gemma4NativeTextProjections {
    fn none(block_count: usize) -> Self {
        Self {
            attention: Gemma4NativeAttentionProjections::none(block_count),
            ffn_gate: vec![None; block_count],
            ffn_up: vec![None; block_count],
            ffn_down: vec![None; block_count],
            per_layer_inp_gate: vec![None; block_count],
            per_layer_proj: vec![None; block_count],
            lm_head: None,
            token_embd_rows: None,
            per_layer_token_embd_rows: None,
        }
    }

    fn with_attention(attention: Gemma4NativeAttentionProjections) -> Self {
        let block_count = attention.attn_q.len();
        Self {
            attention,
            ffn_gate: vec![None; block_count],
            ffn_up: vec![None; block_count],
            ffn_down: vec![None; block_count],
            per_layer_inp_gate: vec![None; block_count],
            per_layer_proj: vec![None; block_count],
            lm_head: None,
            token_embd_rows: None,
            per_layer_token_embd_rows: None,
        }
    }
}

impl Gemma4NativeProjection {
    /// `out = x W` with the weights kept quantized: K-quants against Q8_K
    /// activations, Q8_0 through the backend's Q8_0 linear.
    fn project(
        &self,
        kernels: &dyn KernelBackend,
        x: &[f32],
        rows: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let k_quant = |kind| GgmlKQuantMatrixRef {
            input_features: self.input_features,
            output_features: self.output_features,
            kind,
            data: &self.data,
        };
        match self.kind {
            Gemma4NativeProjectionKind::Q4K => {
                kernels.linear_q8_k_k_quant(x, rows, k_quant(GgmlKQuantKind::Q4K), out)
            }
            Gemma4NativeProjectionKind::Q5K => {
                kernels.linear_q8_k_k_quant(x, rows, k_quant(GgmlKQuantKind::Q5K), out)
            }
            Gemma4NativeProjectionKind::Q6K => {
                kernels.linear_q8_k_k_quant(x, rows, k_quant(GgmlKQuantKind::Q6K), out)
            }
            Gemma4NativeProjectionKind::Q8_0 => kernels.linear_q8_0(
                x,
                rows,
                Q8_0MatrixRef {
                    input_features: self.input_features,
                    output_features: self.output_features,
                    data: &self.data,
                },
                Q8_0Activations::QuantizedQ8_0,
                None,
                out,
            ),
        }
    }
}

struct Gemma4Projection<'a> {
    native: Option<&'a Gemma4NativeProjection>,
    output_width: usize,
    dense_w: &'a [f32],
}

impl Gemma4TextWeights {
    /// Build the MF.7 text-forward weight bundle from loader-owned tensor
    /// values. This intentionally consumes only the text decoder subset:
    /// multimodal encoders and MoE-only tensors remain outside the executable
    /// subset.
    pub fn from_loaded_tensors(config: &Gemma4Config, tensors: Vec<LoadedTensor>) -> Result<Self> {
        Self::from_loaded_tensors_with_native(
            config,
            tensors,
            &Gemma4NativeTextProjections::none(config.block_count),
        )
    }

    /// Like [`Self::from_loaded_tensors`], but a projection that `native_text`
    /// computes natively must not be supplied and gets no dense copy (an empty
    /// buffer). This is what keeps a quantized model at its quantized size.
    pub fn from_loaded_tensors_with_native(
        config: &Gemma4Config,
        tensors: Vec<LoadedTensor>,
        native_text: &Gemma4NativeTextProjections,
    ) -> Result<Self> {
        validate_gemma4_text_weight_config(config)?;
        validate_gemma4_native_text_projections(config, native_text)?;

        let mut by_name = BTreeMap::new();
        for tensor in tensors {
            match by_name.entry(tensor.name.clone()) {
                Entry::Vacant(entry) => {
                    entry.insert(tensor);
                }
                Entry::Occupied(_) => {
                    return Err(invalid_at(
                        None,
                        &tensor.name,
                        "duplicate Gemma4 text tensor supplied",
                    ));
                }
            }
        }

        let h = config.embedding_length;
        let v = config.tokenizer_token_count;
        let f = config.feed_forward_length;
        let epl = config.embedding_length_per_layer_input;
        let per_layer_width = checked_dim_product(
            "gemma4.block_count * embedding_length_per_layer_input",
            config.block_count,
            epl,
            None,
        )?;

        let token_embd_gguf = take_embedding_table(
            &mut by_name,
            "token_embd.weight",
            h,
            v,
            native_text.token_embd_rows.is_some(),
        )?;
        let lm_head_w = if native_text.lm_head.is_some() {
            Vec::new()
        } else {
            gguf_matrix_to_ocelotl_weight(&token_embd_gguf, h, v)
        };
        let token_embd = token_embd_gguf;
        let per_layer_token_embd_gguf = take_embedding_table(
            &mut by_name,
            "per_layer_token_embd.weight",
            per_layer_width,
            v,
            native_text.per_layer_token_embd_rows.is_some(),
        )?;
        let per_layer_token_embd = per_layer_token_embd_gguf;
        let per_layer_model_proj_gguf = take_text_tensor(
            &mut by_name,
            tensor_spec(
                "per_layer_model_proj.weight",
                &[h, per_layer_width],
                Gemma4TensorKind::BF16,
            ),
        )?;
        let per_layer_model_proj_bf16 =
            bf16_bits_of_exact_values("per_layer_model_proj.weight", &per_layer_model_proj_gguf)?;
        let per_layer_proj_norm_w = take_text_tensor(
            &mut by_name,
            tensor_spec("per_layer_proj_norm.weight", &[epl], Gemma4TensorKind::F32),
        )?;
        let rope_freqs = take_text_tensor(
            &mut by_name,
            tensor_spec(
                "rope_freqs.weight",
                &[config.rope_dimension_count / 2],
                Gemma4TensorKind::F32,
            ),
        )?;
        let output_norm_w = take_text_tensor(
            &mut by_name,
            tensor_spec("output_norm.weight", &[h], Gemma4TensorKind::F32),
        )?;

        let mut layers = Vec::with_capacity(config.block_count);
        for layer in 0..config.block_count {
            let prefix = format!("blk.{layer}");
            let name = |suffix: &str| format!("{prefix}.{suffix}");
            let attention = gemma4_layer_attention_dims(config, layer, None)?;
            layers.push(Gemma4TextLayerWeights {
                attn_norm_w: take_text_tensor(
                    &mut by_name,
                    tensor_spec(&name("attn_norm.weight"), &[h], Gemma4TensorKind::F32),
                )?,
                attn_q_w: take_projection(
                    &mut by_name,
                    &name("attn_q.weight"),
                    h,
                    attention.q_width,
                    native_text.attention.attn_q[layer].is_some(),
                )?,
                attn_k_w: take_projection(
                    &mut by_name,
                    &name("attn_k.weight"),
                    h,
                    attention.k_width,
                    native_text.attention.attn_k[layer].is_some(),
                )?,
                attn_v_w: take_projection(
                    &mut by_name,
                    &name("attn_v.weight"),
                    h,
                    attention.v_width,
                    native_text.attention.attn_v[layer].is_some(),
                )?,
                attn_o_w: take_projection(
                    &mut by_name,
                    &name("attn_output.weight"),
                    attention.q_width,
                    h,
                    native_text.attention.attn_o[layer].is_some(),
                )?,
                attn_q_norm_w: take_text_tensor(
                    &mut by_name,
                    tensor_spec(
                        &name("attn_q_norm.weight"),
                        &[attention.key_length],
                        Gemma4TensorKind::F32,
                    ),
                )?,
                attn_k_norm_w: take_text_tensor(
                    &mut by_name,
                    tensor_spec(
                        &name("attn_k_norm.weight"),
                        &[attention.key_length],
                        Gemma4TensorKind::F32,
                    ),
                )?,
                ffn_norm_w: take_text_tensor(
                    &mut by_name,
                    tensor_spec(&name("ffn_norm.weight"), &[h], Gemma4TensorKind::F32),
                )?,
                ffn_gate_w: take_projection(
                    &mut by_name,
                    &name("ffn_gate.weight"),
                    h,
                    f,
                    native_text.ffn_gate[layer].is_some(),
                )?,
                ffn_up_w: take_projection(
                    &mut by_name,
                    &name("ffn_up.weight"),
                    h,
                    f,
                    native_text.ffn_up[layer].is_some(),
                )?,
                ffn_down_w: take_projection(
                    &mut by_name,
                    &name("ffn_down.weight"),
                    f,
                    h,
                    native_text.ffn_down[layer].is_some(),
                )?,
                attn_post_norm_w: take_text_tensor(
                    &mut by_name,
                    tensor_spec(
                        &name("post_attention_norm.weight"),
                        &[h],
                        Gemma4TensorKind::F32,
                    ),
                )?,
                ffn_post_norm_w: take_text_tensor(
                    &mut by_name,
                    tensor_spec(&name("post_ffw_norm.weight"), &[h], Gemma4TensorKind::F32),
                )?,
                per_layer_inp_gate_w: take_projection(
                    &mut by_name,
                    &name("inp_gate.weight"),
                    h,
                    epl,
                    native_text.per_layer_inp_gate[layer].is_some(),
                )?,
                per_layer_proj_w: take_projection(
                    &mut by_name,
                    &name("proj.weight"),
                    epl,
                    h,
                    native_text.per_layer_proj[layer].is_some(),
                )?,
                per_layer_post_norm_w: take_text_tensor(
                    &mut by_name,
                    tensor_spec(&name("post_norm.weight"), &[h], Gemma4TensorKind::F32),
                )?,
                layer_output_scale: take_text_tensor(
                    &mut by_name,
                    tensor_spec(
                        &name("layer_output_scale.weight"),
                        &[1],
                        Gemma4TensorKind::F32,
                    ),
                )?[0],
            });
        }

        Ok(Self {
            token_embd,
            per_layer_token_embd,
            per_layer_model_proj_bf16,
            per_layer_proj_norm_w,
            rope_freqs,
            layers,
            output_norm_w,
            lm_head_w,
            tie_word_embeddings: true,
        })
    }
}

/// An embedding table in GGUF row layout (one contiguous row per token), or
/// none when it is kept as quantized rows.
fn take_embedding_table(
    by_name: &mut BTreeMap<String, LoadedTensor>,
    name: &str,
    row_len: usize,
    rows: usize,
    quantized: bool,
) -> Result<Vec<f32>> {
    if quantized {
        if by_name.contains_key(name) {
            return Err(invalid_at(
                None,
                name,
                "dense copy supplied for an embedding table kept as quantized rows",
            ));
        }
        return Ok(Vec::new());
    }
    take_text_tensor(
        by_name,
        tensor_spec(name, &[row_len, rows], Gemma4TensorKind::Projection),
    )
}

/// A projection's dense weights in Ocelotl layout, or none when a native
/// kernel computes it. A dense copy supplied for a native projection is an
/// error: it would be dead memory the size of the dequantized matrix.
fn take_projection(
    by_name: &mut BTreeMap<String, LoadedTensor>,
    name: &str,
    rows: usize,
    cols: usize,
    has_native: bool,
) -> Result<Vec<f32>> {
    if has_native {
        if by_name.contains_key(name) {
            return Err(invalid_at(
                None,
                name,
                "dense copy supplied for a projection a native kernel computes",
            ));
        }
        return Ok(Vec::new());
    }
    let values = take_text_tensor(
        by_name,
        tensor_spec(name, &[rows, cols], Gemma4TensorKind::Projection),
    )?;
    Ok(gguf_matrix_to_ocelotl_weight(&values, rows, cols))
}

#[derive(Debug)]
pub struct Gemma4TextModel {
    config: Gemma4Config,
    weights: Gemma4TextWeights,
    kernels: Arc<dyn KernelBackend>,
    native_text: Gemma4NativeTextProjections,
}

#[doc(hidden)]
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4TextPrefillTrace {
    pub logits: Vec<f32>,
    pub named_tensors: BTreeMap<String, Vec<f32>>,
    pub layer_outputs: Vec<Vec<f32>>,
    pub result_norm: Vec<f32>,
    pub result_output: Vec<f32>,
}

impl Gemma4TextModel {
    pub fn new(config: Gemma4Config, weights: Gemma4TextWeights) -> Result<Self> {
        Self::with_kernel_backend(config, weights, default_kernel_backend())
    }

    pub fn with_kernel_backend(
        config: Gemma4Config,
        weights: Gemma4TextWeights,
        kernels: Arc<dyn KernelBackend>,
    ) -> Result<Self> {
        let native_text = Gemma4NativeTextProjections::none(config.block_count);
        Self::with_kernel_backend_and_native_text_projections(config, weights, kernels, native_text)
    }

    pub fn with_kernel_backend_and_native_attn_q(
        config: Gemma4Config,
        weights: Gemma4TextWeights,
        kernels: Arc<dyn KernelBackend>,
        native_attn_q: Vec<Option<Gemma4NativeProjection>>,
    ) -> Result<Self> {
        let mut native_attention = Gemma4NativeAttentionProjections::none(config.block_count);
        native_attention.attn_q = native_attn_q;
        Self::with_kernel_backend_and_native_attention(config, weights, kernels, native_attention)
    }

    pub fn with_kernel_backend_and_native_attention(
        config: Gemma4Config,
        weights: Gemma4TextWeights,
        kernels: Arc<dyn KernelBackend>,
        native_attention: Gemma4NativeAttentionProjections,
    ) -> Result<Self> {
        Self::with_kernel_backend_and_native_text_projections(
            config,
            weights,
            kernels,
            Gemma4NativeTextProjections::with_attention(native_attention),
        )
    }

    pub fn with_kernel_backend_and_native_text_projections(
        config: Gemma4Config,
        weights: Gemma4TextWeights,
        kernels: Arc<dyn KernelBackend>,
        native_text: Gemma4NativeTextProjections,
    ) -> Result<Self> {
        validate_gemma4_text_config_for_model(&config)?;
        validate_gemma4_native_text_projections(&config, &native_text)?;
        validate_gemma4_text_weight_lengths(&config, &weights, &native_text)?;
        Ok(Self {
            config,
            weights,
            kernels,
            native_text,
        })
    }

    pub fn config(&self) -> &Gemma4Config {
        &self.config
    }

    pub fn kernel_backend(&self) -> &dyn KernelBackend {
        self.kernels.as_ref()
    }

    pub fn execution_backend(&self) -> &dyn KernelBackend {
        self.kernels.as_ref()
    }

    fn build_per_layer_inputs(
        &self,
        tokens: &[TokenId],
        scaled_hidden: &[f32],
        eps: f32,
        named_tensors: &mut Option<BTreeMap<String, Vec<f32>>>,
    ) -> Result<Vec<f32>> {
        let seq = tokens.len();
        let h = self.config.embedding_length;
        let epl = self.config.embedding_length_per_layer_input;
        let per_layer_width = checked_dim_product(
            "gemma4.block_count * embedding_length_per_layer_input",
            self.config.block_count,
            epl,
            None,
        )?;
        let mut token_inputs = vec![0.0_f32; seq * per_layer_width];
        let token_scale = (epl as f32).sqrt();
        let mut row = Vec::with_capacity(per_layer_width);
        for (pos, token) in tokens.iter().enumerate() {
            let values = embedding_row(
                &self.weights.per_layer_token_embd,
                self.native_text.per_layer_token_embd_rows.as_ref(),
                token.0 as usize,
                per_layer_width,
                &mut row,
            )?;
            let dst = pos * per_layer_width;
            for (out, value) in token_inputs[dst..dst + per_layer_width]
                .iter_mut()
                .zip(values)
            {
                *out = value * token_scale;
            }
        }

        let mut projected = vec![0.0_f32; seq * per_layer_width];
        self.kernels.linear_bf16(
            scaled_hidden,
            seq,
            Bf16MatrixRef {
                input_features: h,
                output_features: per_layer_width,
                data: &self.weights.per_layer_model_proj_bf16,
            },
            Bf16Activations::RoundedBf16,
            &mut projected,
        )?;
        let projection_scale = 1.0_f32 / (h as f32).sqrt();
        for value in &mut projected {
            *value *= projection_scale;
        }

        let mut projected_norm = vec![0.0_f32; seq * per_layer_width];
        self.kernels.rmsnorm(
            &projected,
            seq * self.config.block_count,
            epl,
            &self.weights.per_layer_proj_norm_w,
            eps,
            &mut projected_norm,
        )?;
        trace_named_tensor(named_tensors, "per_layer_proj", &projected_norm);

        let input_scale = 1.0_f32 / 2.0_f32.sqrt();
        for (dst, projected) in token_inputs.iter_mut().zip(projected_norm.iter()) {
            *dst = (*dst + *projected) * input_scale;
        }

        Ok(token_inputs)
    }

    fn project_linear(
        &self,
        projection: Gemma4Projection<'_>,
        x: &[f32],
        seq: usize,
        input_width: usize,
        out: &mut [f32],
    ) -> Result<()> {
        if let Some(native) = projection.native {
            native.project(self.kernels.as_ref(), x, seq, out)
        } else {
            self.kernels.matmul(
                x,
                (seq, input_width),
                projection.dense_w,
                (input_width, projection.output_width),
                out,
            )
        }
    }

    pub fn prefill(&self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        let (logits, _) = self.prefill_inner(tokens, false, None, LogitRows::Last)?;
        Ok(logits)
    }

    /// Logits for every position from `first_position` to the last one,
    /// row-major `[tokens.len() - first_position, vocab]`. Row `i` is the
    /// distribution over the token at `first_position + i + 1`. Used to score
    /// a whole window against a reference, as llama.cpp's perplexity tool does.
    pub fn prefill_logits_from(
        &self,
        tokens: &[TokenId],
        first_position: usize,
    ) -> Result<Vec<f32>> {
        validate_first_position(tokens, first_position)?;
        let (logits, _) =
            self.prefill_inner(tokens, false, None, LogitRows::From(first_position))?;
        Ok(logits)
    }

    #[doc(hidden)]
    pub fn prefill_with_trace(&self, tokens: &[TokenId]) -> Result<Gemma4TextPrefillTrace> {
        let (logits, trace) = self.prefill_inner(tokens, true, None, LogitRows::Last)?;
        let Some(mut trace) = trace else {
            unreachable!("trace collection was requested");
        };
        trace.logits = logits;
        Ok(trace)
    }

    /// Collect trace tensors through the requested layer prefix without
    /// computing later layers or final logits. This is intended for bounded
    /// local parity diagnostics against external reference implementations.
    #[doc(hidden)]
    pub fn prefill_prefix_with_trace(
        &self,
        tokens: &[TokenId],
        layer_count: usize,
    ) -> Result<Gemma4TextPrefillTrace> {
        if layer_count == 0 || layer_count > self.config.block_count {
            return Err(OcelotlError::InvalidRequest(InvalidRequestError {
                field: "layer_count".to_string(),
                message: format!(
                    "must be between 1 and block_count {} (got {layer_count})",
                    self.config.block_count
                ),
            }));
        }
        let (_, trace) = self.prefill_inner(tokens, true, Some(layer_count), LogitRows::Last)?;
        let Some(trace) = trace else {
            unreachable!("prefix trace collection was requested");
        };
        Ok(trace)
    }

    fn prefill_inner(
        &self,
        tokens: &[TokenId],
        collect_trace: bool,
        layer_limit: Option<usize>,
        logit_rows: LogitRows,
    ) -> Result<(Vec<f32>, Option<Gemma4TextPrefillTrace>)> {
        let cfg = &self.config;
        validate_prompt_tokens(cfg, tokens)?;

        let seq = tokens.len();
        let h = cfg.embedding_length;
        let q_heads = cfg.attention_head_count;
        let kv_heads = cfg.attention_head_count_kv;
        let f = cfg.feed_forward_length;
        let epl = cfg.embedding_length_per_layer_input;
        let per_layer_width = checked_dim_product(
            "gemma4.block_count * embedding_length_per_layer_input",
            cfg.block_count,
            epl,
            None,
        )?;
        let vocab = cfg.tokenizer_token_count;
        let eps = cfg.rms_norm_eps;

        let mut hidden = vec![0.0_f32; seq * h];
        let mut row = Vec::with_capacity(h);
        for (pos, token) in tokens.iter().enumerate() {
            let values = embedding_row(
                &self.weights.token_embd,
                self.native_text.token_embd_rows.as_ref(),
                token.0 as usize,
                h,
                &mut row,
            )?;
            hidden[pos * h..(pos + 1) * h].copy_from_slice(values);
        }
        let embedding_scale = (h as f32).sqrt();
        for value in &mut hidden {
            *value *= embedding_scale;
        }
        let mut named_tensors = collect_trace.then(BTreeMap::new);
        trace_named_tensor(&mut named_tensors, "inp_scaled", &hidden);
        let per_layer_inputs =
            self.build_per_layer_inputs(tokens, &hidden, eps, &mut named_tensors)?;
        trace_named_tensor(&mut named_tensors, "inp_per_layer", &per_layer_inputs);

        let mut norm_buf = vec![0.0_f32; seq * h];
        let mut o_buf = vec![0.0_f32; seq * h];
        let mut post_norm_buf = vec![0.0_f32; seq * h];
        let mut residual_buf = vec![0.0_f32; seq * h];
        let mut gate_buf = vec![0.0_f32; seq * f];
        let mut up_buf = vec![0.0_f32; seq * f];
        let mut mlp_out = vec![0.0_f32; seq * h];
        let mut ple_gate_buf = vec![0.0_f32; seq * epl];
        let mut ple_proj_buf = vec![0.0_f32; seq * h];
        let mut layer_outputs = collect_trace.then(Vec::new);
        let mut layer_kv_activations: Vec<Option<Gemma4LayerKvActivations>> =
            (0..cfg.block_count).map(|_| None).collect();

        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            let attention = gemma4_layer_attention_dims(cfg, layer_idx, None)?;
            let head_dim = attention.key_length;
            let q_out = attention.q_width;
            let k_out = attention.k_width;
            let v_out = attention.v_width;
            let shared_kv_source_layer = gemma4_shared_kv_source_layer(cfg, layer_idx)?;
            let is_global_attention = gemma4_uses_global_attention(cfg, layer_idx);
            let theta = if is_global_attention {
                cfg.rope_freq_base
            } else {
                cfg.rope_freq_base_swa
            };
            let mut q_buf = vec![0.0_f32; seq * q_out];
            let mut q_norm_buf = vec![0.0_f32; seq * q_out];
            let mut attn_out = vec![0.0_f32; seq * q_out];

            residual_buf.copy_from_slice(&hidden);

            self.kernels
                .rmsnorm(&hidden, seq, h, &layer.attn_norm_w, eps, &mut norm_buf)?;
            trace_named_tensor(
                &mut named_tensors,
                &format!("attn_norm-{layer_idx}"),
                &norm_buf,
            );
            self.project_linear(
                Gemma4Projection {
                    native: self
                        .native_text
                        .attention
                        .attn_q
                        .get(layer_idx)
                        .and_then(Option::as_ref),
                    output_width: q_out,
                    dense_w: &layer.attn_q_w,
                },
                &norm_buf,
                seq,
                h,
                &mut q_buf,
            )?;
            trace_named_tensor(&mut named_tensors, &format!("Qcur-{layer_idx}"), &q_buf);

            self.kernels.rmsnorm(
                &q_buf,
                seq * q_heads,
                head_dim,
                &layer.attn_q_norm_w,
                eps,
                &mut q_norm_buf,
            )?;
            trace_named_tensor(
                &mut named_tensors,
                &format!("Qcur_normed-{layer_idx}"),
                &q_norm_buf,
            );

            for pos in 0..seq {
                let q_start = pos * q_out;
                // Global layers use rope_freqs, SWA layers none, as llama.cpp does.
                self.kernels.rope_apply_inplace_with_arithmetic(
                    &mut q_norm_buf[q_start..q_start + q_out],
                    head_dim,
                    pos,
                    theta,
                    is_global_attention.then_some(self.weights.rope_freqs.as_slice()),
                    RopeArithmetic::GgmlX86,
                )?;
            }
            trace_named_tensor(
                &mut named_tensors,
                &format!("Qcur_pos-{layer_idx}"),
                &q_norm_buf,
            );

            let mut produced_kv = None;
            let (k_for_attention, v_for_attention) = if let Some(source_layer) =
                shared_kv_source_layer
            {
                let source_kv = match layer_kv_activations
                    .get(source_layer)
                    .and_then(Option::as_ref)
                {
                    Some(source_kv) => source_kv,
                    None => {
                        return Err(invalid(
                            "gemma4.attention.shared_kv_layers",
                            &format!(
                                "shared KV source layer {source_layer} for layer {layer_idx} has not been computed"
                            ),
                        ));
                    }
                };
                if source_kv.attention != attention {
                    return Err(invalid(
                        "gemma4.attention.shared_kv_layers",
                        &format!(
                            "shared KV source layer {source_layer} dimensions do not match layer {layer_idx}"
                        ),
                    ));
                }
                (&source_kv.k[..], &source_kv.v[..])
            } else {
                let mut k_buf = vec![0.0_f32; seq * k_out];
                let mut k_norm_buf = vec![0.0_f32; seq * k_out];
                let mut v_buf = vec![0.0_f32; seq * v_out];
                let mut v_norm_buf = vec![0.0_f32; seq * v_out];
                self.project_linear(
                    Gemma4Projection {
                        native: self
                            .native_text
                            .attention
                            .attn_k
                            .get(layer_idx)
                            .and_then(Option::as_ref),
                        output_width: k_out,
                        dense_w: &layer.attn_k_w,
                    },
                    &norm_buf,
                    seq,
                    h,
                    &mut k_buf,
                )?;
                trace_named_tensor(&mut named_tensors, &format!("Kcur-{layer_idx}"), &k_buf);
                self.project_linear(
                    Gemma4Projection {
                        native: self
                            .native_text
                            .attention
                            .attn_v
                            .get(layer_idx)
                            .and_then(Option::as_ref),
                        output_width: v_out,
                        dense_w: &layer.attn_v_w,
                    },
                    &norm_buf,
                    seq,
                    h,
                    &mut v_buf,
                )?;
                trace_named_tensor(&mut named_tensors, &format!("Vcur-{layer_idx}"), &v_buf);
                self.kernels.rmsnorm(
                    &k_buf,
                    seq * kv_heads,
                    head_dim,
                    &layer.attn_k_norm_w,
                    eps,
                    &mut k_norm_buf,
                )?;
                trace_named_tensor(
                    &mut named_tensors,
                    &format!("Kcur_normed-{layer_idx}"),
                    &k_norm_buf,
                );
                for pos in 0..seq {
                    let k_start = pos * k_out;
                    // Global layers use rope_freqs, SWA layers none, as llama.cpp does.
                    self.kernels.rope_apply_inplace_with_arithmetic(
                        &mut k_norm_buf[k_start..k_start + k_out],
                        head_dim,
                        pos,
                        theta,
                        is_global_attention.then_some(self.weights.rope_freqs.as_slice()),
                        RopeArithmetic::GgmlX86,
                    )?;
                }
                trace_named_tensor(
                    &mut named_tensors,
                    &format!("Kcur_pos-{layer_idx}"),
                    &k_norm_buf,
                );
                let v_norm_w = vec![1.0_f32; head_dim];
                self.kernels.rmsnorm(
                    &v_buf,
                    seq * kv_heads,
                    head_dim,
                    &v_norm_w,
                    eps,
                    &mut v_norm_buf,
                )?;
                trace_named_tensor(
                    &mut named_tensors,
                    &format!("Vcur_normed-{layer_idx}"),
                    &v_norm_buf,
                );
                produced_kv = Some(Gemma4LayerKvActivations {
                    attention,
                    k: k_norm_buf,
                    v: v_norm_buf,
                });
                let produced = produced_kv
                    .as_ref()
                    .expect("current layer KV activations were just produced");
                (&produced.k[..], &produced.v[..])
            };

            if let Some(sliding_window) = cfg
                .attention_sliding_window
                .filter(|_| !is_global_attention)
            {
                self.kernels
                    .scaled_dot_product_attention_windowed_with_scale(
                        &q_norm_buf,
                        k_for_attention,
                        v_for_attention,
                        seq,
                        q_heads,
                        kv_heads,
                        head_dim,
                        sliding_window,
                        GEMMA4_TEXT_ATTENTION_SCALE,
                        &mut attn_out,
                    )?;
            } else {
                self.kernels.scaled_dot_product_attention_with_scale(
                    &q_norm_buf,
                    k_for_attention,
                    v_for_attention,
                    seq,
                    q_heads,
                    kv_heads,
                    head_dim,
                    GEMMA4_TEXT_ATTENTION_SCALE,
                    &mut attn_out,
                )?;
            }
            if shared_kv_source_layer.is_none() {
                layer_kv_activations[layer_idx] = produced_kv;
            }
            trace_named_tensor(
                &mut named_tensors,
                &format!("kqv_out-{layer_idx}"),
                &attn_out,
            );

            self.project_linear(
                Gemma4Projection {
                    native: self
                        .native_text
                        .attention
                        .attn_o
                        .get(layer_idx)
                        .and_then(Option::as_ref),
                    output_width: h,
                    dense_w: &layer.attn_o_w,
                },
                &attn_out,
                seq,
                q_out,
                &mut o_buf,
            )?;
            trace_named_tensor(
                &mut named_tensors,
                &format!("attn_output_proj-{layer_idx}"),
                &o_buf,
            );
            self.kernels.rmsnorm(
                &o_buf,
                seq,
                h,
                &layer.attn_post_norm_w,
                eps,
                &mut post_norm_buf,
            )?;
            trace_named_tensor(
                &mut named_tensors,
                &format!("attn_post_norm-{layer_idx}"),
                &post_norm_buf,
            );
            self.kernels
                .vec_add(&residual_buf, &post_norm_buf, &mut hidden)?;
            trace_named_tensor(
                &mut named_tensors,
                &format!("attn_out-{layer_idx}"),
                &hidden,
            );

            residual_buf.copy_from_slice(&hidden);
            self.kernels
                .rmsnorm(&hidden, seq, h, &layer.ffn_norm_w, eps, &mut norm_buf)?;
            trace_named_tensor(
                &mut named_tensors,
                &format!("ffn_norm-{layer_idx}"),
                &norm_buf,
            );
            self.project_linear(
                Gemma4Projection {
                    native: self.native_text.ffn_gate[layer_idx].as_ref(),
                    output_width: f,
                    dense_w: &layer.ffn_gate_w,
                },
                &norm_buf,
                seq,
                h,
                &mut gate_buf,
            )?;
            self.project_linear(
                Gemma4Projection {
                    native: self.native_text.ffn_up[layer_idx].as_ref(),
                    output_width: f,
                    dense_w: &layer.ffn_up_w,
                },
                &norm_buf,
                seq,
                h,
                &mut up_buf,
            )?;
            ocelotl_kernels::mlp::gelu_tanh_inplace(&mut gate_buf);
            for (gate, up) in gate_buf.iter_mut().zip(&up_buf) {
                *gate *= up;
            }
            self.project_linear(
                Gemma4Projection {
                    native: self.native_text.ffn_down[layer_idx].as_ref(),
                    output_width: h,
                    dense_w: &layer.ffn_down_w,
                },
                &gate_buf,
                seq,
                f,
                &mut mlp_out,
            )?;
            trace_named_tensor(
                &mut named_tensors,
                &format!("ffn_out-{layer_idx}"),
                &mlp_out,
            );
            self.kernels.rmsnorm(
                &mlp_out,
                seq,
                h,
                &layer.ffn_post_norm_w,
                eps,
                &mut post_norm_buf,
            )?;
            trace_named_tensor(
                &mut named_tensors,
                &format!("ffn_post_norm-{layer_idx}"),
                &post_norm_buf,
            );
            self.kernels
                .vec_add(&residual_buf, &post_norm_buf, &mut hidden)?;
            trace_named_tensor(&mut named_tensors, &format!("pe_in-{layer_idx}"), &hidden);

            residual_buf.copy_from_slice(&hidden);
            self.project_linear(
                Gemma4Projection {
                    native: self.native_text.per_layer_inp_gate[layer_idx].as_ref(),
                    output_width: epl,
                    dense_w: &layer.per_layer_inp_gate_w,
                },
                &hidden,
                seq,
                h,
                &mut ple_gate_buf,
            )?;
            ocelotl_kernels::mlp::gelu_tanh_inplace(&mut ple_gate_buf);
            for pos in 0..seq {
                let gate_start = pos * epl;
                let input_start = pos * per_layer_width + layer_idx * epl;
                for offset in 0..epl {
                    ple_gate_buf[gate_start + offset] *= per_layer_inputs[input_start + offset];
                }
            }
            self.project_linear(
                Gemma4Projection {
                    native: self.native_text.per_layer_proj[layer_idx].as_ref(),
                    output_width: h,
                    dense_w: &layer.per_layer_proj_w,
                },
                &ple_gate_buf,
                seq,
                epl,
                &mut ple_proj_buf,
            )?;
            self.kernels.rmsnorm(
                &ple_proj_buf,
                seq,
                h,
                &layer.per_layer_post_norm_w,
                eps,
                &mut post_norm_buf,
            )?;
            trace_named_tensor(
                &mut named_tensors,
                &format!("per_layer_embd_out-{layer_idx}"),
                &post_norm_buf,
            );
            self.kernels
                .vec_add(&residual_buf, &post_norm_buf, &mut hidden)?;
            for value in &mut hidden {
                *value *= layer.layer_output_scale;
            }
            trace_named_tensor(
                &mut named_tensors,
                &format!("out_scaled-{layer_idx}"),
                &hidden,
            );
            trace_named_tensor(&mut named_tensors, &format!("l_out-{layer_idx}"), &hidden);
            if let Some(outputs) = &mut layer_outputs {
                outputs.push(hidden.clone());
            }
            if layer_limit == Some(layer_idx + 1) {
                let trace = Gemma4TextPrefillTrace {
                    logits: Vec::new(),
                    named_tensors: named_tensors
                        .take()
                        .expect("layer-limited prefill always collects named tensors"),
                    layer_outputs: layer_outputs
                        .take()
                        .expect("layer-limited prefill always collects layer outputs"),
                    result_norm: Vec::new(),
                    result_output: Vec::new(),
                };
                return Ok((Vec::new(), Some(trace)));
            }
        }

        self.kernels.rmsnorm(
            &hidden,
            seq,
            h,
            &self.weights.output_norm_w,
            eps,
            &mut norm_buf,
        )?;
        let result_norm = collect_trace.then(|| norm_buf.clone());

        let first_row = match logit_rows {
            LogitRows::Last => seq - 1,
            LogitRows::From(first) => first,
        };
        let rows = seq - first_row;
        let mut logits = vec![0.0_f32; rows * vocab];
        self.project_linear(
            Gemma4Projection {
                native: self.native_text.lm_head.as_ref(),
                output_width: vocab,
                dense_w: &self.weights.lm_head_w,
            },
            &norm_buf[first_row * h..],
            rows,
            h,
            &mut logits,
        )?;
        if let Some(cap) = cfg.final_logit_softcap {
            for logit in &mut logits {
                *logit = cap * (*logit / cap).tanh();
            }
        }
        let result_output = collect_trace.then(|| logits.clone());

        let trace = if let (
            Some(named_tensors),
            Some(layer_outputs),
            Some(result_norm),
            Some(result_output),
        ) = (named_tensors, layer_outputs, result_norm, result_output)
        {
            Some(Gemma4TextPrefillTrace {
                logits: logits.clone(),
                named_tensors,
                layer_outputs,
                result_norm,
                result_output,
            })
        } else {
            None
        };

        Ok((logits, trace))
    }
}

fn validate_prompt_tokens(cfg: &Gemma4Config, tokens: &[TokenId]) -> Result<()> {
    if tokens.is_empty() {
        return Err(OcelotlError::InvalidRequest(InvalidRequestError {
            field: "tokens".to_string(),
            message: "Gemma4TextModel::prefill requires at least one token".to_string(),
        }));
    }

    if tokens.len() > cfg.context_length {
        return Err(OcelotlError::InvalidRequest(InvalidRequestError {
            field: "tokens".to_string(),
            message: format!(
                "prompt length {} exceeds context_length {}",
                tokens.len(),
                cfg.context_length,
            ),
        }));
    }
    for (idx, token) in tokens.iter().enumerate() {
        if (token.0 as usize) >= cfg.tokenizer_token_count {
            return Err(OcelotlError::InvalidRequest(InvalidRequestError {
                field: "tokens".to_string(),
                message: format!(
                    "token id {} at position {} is out of range for tokenizer_token_count {}",
                    token.0, idx, cfg.tokenizer_token_count,
                ),
            }));
        }
    }
    Ok(())
}

fn validate_first_position(tokens: &[TokenId], first_position: usize) -> Result<()> {
    if first_position >= tokens.len() {
        return Err(OcelotlError::InvalidRequest(InvalidRequestError {
            field: "first_position".to_string(),
            message: format!(
                "must be below the token count {} (got {first_position})",
                tokens.len()
            ),
        }));
    }
    Ok(())
}

/// Which positions `prefill_inner` projects to logits.
#[derive(Debug, Clone, Copy)]
enum LogitRows {
    Last,
    From(usize),
}

/// Token `token`'s row of an embedding table: dequantized from its quantized
/// rows when the table is kept quantized, else a slice of the dense table.
fn embedding_row<'a>(
    dense: &'a [f32],
    rows: Option<&GgufQuantizedRows>,
    token: usize,
    width: usize,
    scratch: &'a mut Vec<f32>,
) -> Result<&'a [f32]> {
    match rows {
        Some(rows) => {
            scratch.clear();
            rows.dequantize_row_into(token, scratch)?;
            Ok(scratch.as_slice())
        }
        None => Ok(&dense[token * width..(token + 1) * width]),
    }
}

fn trace_named_tensor(
    named_tensors: &mut Option<BTreeMap<String, Vec<f32>>>,
    name: &str,
    values: &[f32],
) {
    if let Some(named_tensors) = named_tensors {
        named_tensors.insert(name.to_string(), values.to_vec());
    }
}

fn validate_gemma4_text_config_for_model(config: &Gemma4Config) -> Result<()> {
    config.ensure_supported_for_text_forward()?;
    validate_gemma4_text_weight_config(config)
}

fn validate_gemma4_text_weight_config(config: &Gemma4Config) -> Result<()> {
    validate_positive("gemma4.context_length", config.context_length)?;
    validate_positive("gemma4.block_count", config.block_count)?;
    validate_positive("gemma4.embedding_length", config.embedding_length)?;
    validate_positive(
        "gemma4.embedding_length_per_layer_input",
        config.embedding_length_per_layer_input,
    )?;
    validate_positive("gemma4.feed_forward_length", config.feed_forward_length)?;
    validate_positive("gemma4.attention.head_count", config.attention_head_count)?;
    validate_positive(
        "gemma4.attention.head_count_kv",
        config.attention_head_count_kv,
    )?;
    validate_positive("gemma4.attention.key_length", config.attention_key_length)?;
    validate_positive(
        "gemma4.attention.value_length",
        config.attention_value_length,
    )?;
    validate_positive(
        "gemma4.attention.key_length_swa",
        config.attention_key_length_swa,
    )?;
    validate_positive(
        "gemma4.attention.value_length_swa",
        config.attention_value_length_swa,
    )?;
    if let Some(value) = config.attention_sliding_window {
        validate_positive("gemma4.attention.sliding_window", value)?;
    }
    if let Some(pattern) = &config.attention_sliding_window_pattern {
        validate_sliding_window_pattern_len(pattern, config.block_count)?;
    }
    validate_shared_kv_layers(config)?;
    validate_positive("gemma4.rope.dimension_count", config.rope_dimension_count)?;
    validate_positive(
        "gemma4.rope.dimension_count_swa",
        config.rope_dimension_count_swa,
    )?;
    validate_even("gemma4.rope.dimension_count", config.rope_dimension_count)?;
    validate_even(
        "gemma4.rope.dimension_count_swa",
        config.rope_dimension_count_swa,
    )?;
    validate_positive("tokenizer.ggml.tokens", config.tokenizer_token_count)?;
    validate_finite_positive("gemma4.rope.freq_base", config.rope_freq_base)?;
    validate_finite_positive("gemma4.rope.freq_base_swa", config.rope_freq_base_swa)?;
    validate_finite_positive(
        "gemma4.attention.layer_norm_rms_epsilon",
        config.rms_norm_eps,
    )?;
    if let Some(value) = config.final_logit_softcap {
        validate_finite_positive("gemma4.final_logit_softcapping", value)?;
    }

    if config.attention_head_count % config.attention_head_count_kv != 0 {
        return Err(invalid(
            "gemma4.attention.head_count",
            &format!(
                "must be divisible by gemma4.attention.head_count_kv ({})",
                config.attention_head_count_kv
            ),
        ));
    }

    checked_dim_product(
        "gemma4.attention.head_count * gemma4.attention.key_length",
        config.attention_head_count,
        config.attention_key_length,
        None,
    )?;
    checked_dim_product(
        "gemma4.attention.head_count_kv * gemma4.attention.key_length",
        config.attention_head_count_kv,
        config.attention_key_length,
        None,
    )?;
    checked_dim_product(
        "gemma4.attention.head_count * gemma4.attention.key_length_swa",
        config.attention_head_count,
        config.attention_key_length_swa,
        None,
    )?;
    checked_dim_product(
        "gemma4.attention.head_count_kv * gemma4.attention.key_length_swa",
        config.attention_head_count_kv,
        config.attention_key_length_swa,
        None,
    )?;
    checked_dim_product(
        "gemma4.attention.head_count_kv * gemma4.attention.value_length",
        config.attention_head_count_kv,
        config.attention_value_length,
        None,
    )?;
    checked_dim_product(
        "gemma4.attention.head_count_kv * gemma4.attention.value_length_swa",
        config.attention_head_count_kv,
        config.attention_value_length_swa,
        None,
    )?;
    checked_dim_product(
        "gemma4.embedding_length * tokenizer.ggml.tokens",
        config.embedding_length,
        config.tokenizer_token_count,
        None,
    )?;
    Ok(())
}

fn validate_gemma4_text_weight_lengths(
    config: &Gemma4Config,
    weights: &Gemma4TextWeights,
    native_text: &Gemma4NativeTextProjections,
) -> Result<()> {
    let h = config.embedding_length;
    let vocab = config.tokenizer_token_count;
    let f = config.feed_forward_length;
    let epl = config.embedding_length_per_layer_input;
    let per_layer_width = checked_dim_product(
        "gemma4.block_count * embedding_length_per_layer_input",
        config.block_count,
        epl,
        None,
    )?;

    check_projection_len(
        native_text.token_embd_rows.is_some(),
        "token_embd.weight",
        weights.token_embd.len(),
        checked_dim_product("token_embd.weight", vocab, h, None)?,
    )?;
    check_text_len("output_norm.weight", weights.output_norm_w.len(), h)?;
    check_projection_len(
        native_text.lm_head.is_some(),
        "lm_head.weight",
        weights.lm_head_w.len(),
        checked_dim_product("lm_head.weight", h, vocab, None)?,
    )?;
    check_projection_len(
        native_text.per_layer_token_embd_rows.is_some(),
        "per_layer_token_embd.weight",
        weights.per_layer_token_embd.len(),
        checked_dim_product("per_layer_token_embd.weight", vocab, per_layer_width, None)?,
    )?;
    check_text_len(
        "per_layer_model_proj.weight",
        weights.per_layer_model_proj_bf16.len(),
        checked_dim_product("per_layer_model_proj.weight", h, per_layer_width, None)?,
    )?;
    check_text_len(
        "per_layer_proj_norm.weight",
        weights.per_layer_proj_norm_w.len(),
        epl,
    )?;
    check_text_len(
        "rope_freqs.weight",
        weights.rope_freqs.len(),
        config.rope_dimension_count / 2,
    )?;
    for (idx, factor) in weights.rope_freqs.iter().enumerate() {
        if !factor.is_finite() || *factor <= 0.0 {
            return Err(invalid(
                "rope_freqs.weight",
                &format!("factor {idx} must be finite and > 0, got {factor}"),
            ));
        }
    }
    if weights.layers.len() != config.block_count {
        return Err(invalid(
            "layers",
            &format!(
                "expected {} Gemma4 text layer weight bundles, got {}",
                config.block_count,
                weights.layers.len()
            ),
        ));
    }

    for (idx, layer) in weights.layers.iter().enumerate() {
        let prefix = format!("layers[{idx}]");
        let attention = gemma4_layer_attention_dims(config, idx, None)?;
        check_text_len(&format!("{prefix}.attn_norm_w"), layer.attn_norm_w.len(), h)?;
        check_projection_len(
            native_text.attention.attn_q[idx].is_some(),
            &format!("{prefix}.attn_q_w"),
            layer.attn_q_w.len(),
            checked_dim_product("attn_q_w", h, attention.q_width, None)?,
        )?;
        check_projection_len(
            native_text.attention.attn_k[idx].is_some(),
            &format!("{prefix}.attn_k_w"),
            layer.attn_k_w.len(),
            checked_dim_product("attn_k_w", h, attention.k_width, None)?,
        )?;
        check_projection_len(
            native_text.attention.attn_v[idx].is_some(),
            &format!("{prefix}.attn_v_w"),
            layer.attn_v_w.len(),
            checked_dim_product("attn_v_w", h, attention.v_width, None)?,
        )?;
        check_projection_len(
            native_text.attention.attn_o[idx].is_some(),
            &format!("{prefix}.attn_o_w"),
            layer.attn_o_w.len(),
            checked_dim_product("attn_o_w", attention.q_width, h, None)?,
        )?;
        check_text_len(
            &format!("{prefix}.attn_q_norm_w"),
            layer.attn_q_norm_w.len(),
            attention.key_length,
        )?;
        check_text_len(
            &format!("{prefix}.attn_k_norm_w"),
            layer.attn_k_norm_w.len(),
            attention.key_length,
        )?;
        check_text_len(&format!("{prefix}.ffn_norm_w"), layer.ffn_norm_w.len(), h)?;
        check_projection_len(
            native_text.ffn_gate[idx].is_some(),
            &format!("{prefix}.ffn_gate_w"),
            layer.ffn_gate_w.len(),
            checked_dim_product("ffn_gate_w", h, f, None)?,
        )?;
        check_projection_len(
            native_text.ffn_up[idx].is_some(),
            &format!("{prefix}.ffn_up_w"),
            layer.ffn_up_w.len(),
            checked_dim_product("ffn_up_w", h, f, None)?,
        )?;
        check_projection_len(
            native_text.ffn_down[idx].is_some(),
            &format!("{prefix}.ffn_down_w"),
            layer.ffn_down_w.len(),
            checked_dim_product("ffn_down_w", f, h, None)?,
        )?;
        check_text_len(
            &format!("{prefix}.attn_post_norm_w"),
            layer.attn_post_norm_w.len(),
            h,
        )?;
        check_text_len(
            &format!("{prefix}.ffn_post_norm_w"),
            layer.ffn_post_norm_w.len(),
            h,
        )?;
        check_projection_len(
            native_text.per_layer_inp_gate[idx].is_some(),
            &format!("{prefix}.per_layer_inp_gate_w"),
            layer.per_layer_inp_gate_w.len(),
            checked_dim_product("per_layer_inp_gate_w", h, epl, None)?,
        )?;
        check_projection_len(
            native_text.per_layer_proj[idx].is_some(),
            &format!("{prefix}.per_layer_proj_w"),
            layer.per_layer_proj_w.len(),
            checked_dim_product("per_layer_proj_w", epl, h, None)?,
        )?;
        check_text_len(
            &format!("{prefix}.per_layer_post_norm_w"),
            layer.per_layer_post_norm_w.len(),
            h,
        )?;
        if !layer.layer_output_scale.is_finite() {
            return Err(invalid(
                &format!("{prefix}.layer_output_scale"),
                &format!("must be finite, got {}", layer.layer_output_scale),
            ));
        }
    }

    Ok(())
}

fn validate_gemma4_native_text_projections(
    config: &Gemma4Config,
    native_text: &Gemma4NativeTextProjections,
) -> Result<()> {
    validate_gemma4_native_attention(config, &native_text.attention)?;
    for (field, projections) in [
        ("native_ffn_gate", native_text.ffn_gate.as_slice()),
        ("native_ffn_up", native_text.ffn_up.as_slice()),
        ("native_ffn_down", native_text.ffn_down.as_slice()),
        (
            "native_per_layer_inp_gate",
            native_text.per_layer_inp_gate.as_slice(),
        ),
        (
            "native_per_layer_proj",
            native_text.per_layer_proj.as_slice(),
        ),
    ] {
        validate_native_projection_vec_len(field, config, projections)?;
    }
    for layer in 0..config.block_count {
        for (suffix, projection, input, output) in [
            (
                "ffn_gate.weight",
                native_text.ffn_gate[layer].as_ref(),
                config.embedding_length,
                config.feed_forward_length,
            ),
            (
                "ffn_up.weight",
                native_text.ffn_up[layer].as_ref(),
                config.embedding_length,
                config.feed_forward_length,
            ),
            (
                "ffn_down.weight",
                native_text.ffn_down[layer].as_ref(),
                config.feed_forward_length,
                config.embedding_length,
            ),
            (
                "inp_gate.weight",
                native_text.per_layer_inp_gate[layer].as_ref(),
                config.embedding_length,
                config.embedding_length_per_layer_input,
            ),
            (
                "proj.weight",
                native_text.per_layer_proj[layer].as_ref(),
                config.embedding_length_per_layer_input,
                config.embedding_length,
            ),
        ] {
            if let Some(projection) = projection {
                validate_native_attention_projection(
                    None, layer, suffix, projection, input, output,
                )?;
            }
        }
    }
    let per_layer_width = checked_dim_product(
        "gemma4.block_count * embedding_length_per_layer_input",
        config.block_count,
        config.embedding_length_per_layer_input,
        None,
    )?;
    for (name, rows, row_len) in [
        (
            "token_embd.weight",
            &native_text.token_embd_rows,
            config.embedding_length,
        ),
        (
            "per_layer_token_embd.weight",
            &native_text.per_layer_token_embd_rows,
            per_layer_width,
        ),
    ] {
        if let Some(rows) = rows {
            if rows.row_len() != row_len || rows.row_count() != config.tokenizer_token_count {
                return Err(invalid_at(
                    None,
                    name,
                    &format!(
                        "quantized rows are {} x {}, expected {} x {}",
                        rows.row_count(),
                        rows.row_len(),
                        config.tokenizer_token_count,
                        row_len
                    ),
                ));
            }
        }
    }
    if native_text.token_embd_rows.is_some() && native_text.lm_head.is_none() {
        return Err(invalid_at(
            None,
            "token_embd.weight",
            "quantized token rows need a native lm_head: the dense lm_head is built from the dense table",
        ));
    }
    if let Some(projection) = &native_text.lm_head {
        validate_native_projection(
            None,
            "token_embd.weight",
            projection,
            config.embedding_length,
            config.tokenizer_token_count,
        )?;
    }
    Ok(())
}

fn validate_gemma4_native_attention(
    config: &Gemma4Config,
    native_attention: &Gemma4NativeAttentionProjections,
) -> Result<()> {
    validate_native_projection_vec_len("native_attn_q", config, &native_attention.attn_q)?;
    validate_native_projection_vec_len("native_attn_k", config, &native_attention.attn_k)?;
    validate_native_projection_vec_len("native_attn_v", config, &native_attention.attn_v)?;
    validate_native_projection_vec_len("native_attn_o", config, &native_attention.attn_o)?;
    for layer in 0..config.block_count {
        let attention = gemma4_layer_attention_dims(config, layer, None)?;
        if let Some(projection) = &native_attention.attn_q[layer] {
            validate_native_attention_projection(
                None,
                layer,
                "attn_q.weight",
                projection,
                config.embedding_length,
                attention.q_width,
            )?;
        }
        if let Some(projection) = &native_attention.attn_k[layer] {
            validate_native_attention_projection(
                None,
                layer,
                "attn_k.weight",
                projection,
                config.embedding_length,
                attention.k_width,
            )?;
        }
        if let Some(projection) = &native_attention.attn_v[layer] {
            validate_native_attention_projection(
                None,
                layer,
                "attn_v.weight",
                projection,
                config.embedding_length,
                attention.v_width,
            )?;
        }
        if let Some(projection) = &native_attention.attn_o[layer] {
            validate_native_attention_projection(
                None,
                layer,
                "attn_output.weight",
                projection,
                attention.q_width,
                config.embedding_length,
            )?;
        }
    }
    Ok(())
}

fn validate_native_projection_vec_len(
    field: &str,
    config: &Gemma4Config,
    projections: &[Option<Gemma4NativeProjection>],
) -> Result<()> {
    if projections.len() != config.block_count {
        return Err(invalid(
            field,
            &format!(
                "expected {} native projection entries, got {}",
                config.block_count,
                projections.len()
            ),
        ));
    }
    Ok(())
}

fn native_attention_projection_from_raw(
    path: &Path,
    layer: usize,
    suffix: &str,
    input_features: usize,
    output_features: usize,
    tensor: Option<LoadedGgufKQuantTensorBytes>,
) -> Result<Option<Gemma4NativeProjection>> {
    let field = format!("blk.{layer}.{suffix}");
    tensor
        .map(|tensor| {
            native_projection_from_raw(path, &field, input_features, output_features, tensor)
        })
        .transpose()
}

/// Raw bytes of every requested tensor the file stores in a native K-quant
/// type, in request order; `None` for a dense float tensor, which runs on its
/// exact f32 values instead of a native sidecar.
fn load_native_k_quant_tensors_or_none(
    path: &Path,
    names: &[String],
) -> Result<Vec<Option<LoadedGgufKQuantTensorBytes>>> {
    let manifest = inspect_gguf(path)?;
    let native: Vec<bool> = names
        .iter()
        .map(|name| {
            manifest
                .tensors
                .iter()
                .find(|tensor| &tensor.name == name)
                .map(|tensor| is_native_quantized(tensor.tensor_type))
                .ok_or_else(|| {
                    invalid_at(
                        Some(path),
                        name,
                        &format!("tensor `{name}` not found in GGUF header"),
                    )
                })
        })
        .collect::<Result<_>>()?;
    let quantized: Vec<&String> = names
        .iter()
        .zip(&native)
        .filter_map(|(name, native)| native.then_some(name))
        .collect();
    let mut loaded = load_gguf_k_quant_tensors_bytes(path, &quantized)?.into_iter();
    Ok(native
        .into_iter()
        .map(|native| {
            native.then(|| {
                loaded
                    .next()
                    .expect("one raw tensor per requested native name")
            })
        })
        .collect())
}

fn native_projection_from_raw(
    path: &Path,
    field: &str,
    input_features: usize,
    output_features: usize,
    tensor: LoadedGgufKQuantTensorBytes,
) -> Result<Gemma4NativeProjection> {
    if tensor.name != field {
        return Err(invalid_at(
            Some(path),
            field,
            &format!("expected raw tensor `{field}`, got `{}`", tensor.name),
        ));
    }
    if tensor.shape != [input_features, output_features] {
        return Err(invalid_at(
            Some(path),
            field,
            &format!(
                "expected shape [{}, {}], got {:?}",
                input_features, output_features, tensor.shape
            ),
        ));
    }

    let projection = match tensor.tensor_type {
        GgmlTensorType::Q4K | GgmlTensorType::Q5K | GgmlTensorType::Q6K | GgmlTensorType::Q8_0 => {
            Gemma4NativeProjection {
                kind: match tensor.tensor_type {
                    GgmlTensorType::Q4K => Gemma4NativeProjectionKind::Q4K,
                    GgmlTensorType::Q5K => Gemma4NativeProjectionKind::Q5K,
                    GgmlTensorType::Q6K => Gemma4NativeProjectionKind::Q6K,
                    GgmlTensorType::Q8_0 => Gemma4NativeProjectionKind::Q8_0,
                    _ => unreachable!("only Q4_K, Q5_K, Q6_K and Q8_0 are matched here"),
                },
                input_features,
                output_features,
                data: tensor.data,
            }
        }
        other => {
            return Err(OcelotlError::from(UnsupportedError {
                feature: "gemma4.native_projection_tensor_type".to_string(),
                requested: Some(format!("{other:?} (tensor `{field}`)")),
                supported: vec![
                    "Q4K".to_string(),
                    "Q5K".to_string(),
                    "Q6K".to_string(),
                    "Q8_0".to_string(),
                ],
            }));
        }
    };

    validate_native_projection(
        Some(path),
        field,
        &projection,
        input_features,
        output_features,
    )?;
    Ok(projection)
}

fn validate_native_attention_projection(
    path: Option<&Path>,
    layer: usize,
    suffix: &str,
    projection: &Gemma4NativeProjection,
    expected_input: usize,
    expected_output: usize,
) -> Result<()> {
    let field = format!("blk.{layer}.{suffix}");
    validate_native_projection(path, &field, projection, expected_input, expected_output)
}

fn validate_native_projection(
    path: Option<&Path>,
    field: &str,
    projection: &Gemma4NativeProjection,
    expected_input: usize,
    expected_output: usize,
) -> Result<()> {
    if projection.input_features != expected_input || projection.output_features != expected_output
    {
        return Err(invalid_at(
            path,
            field,
            &format!(
                "expected native projection shape [{expected_input}, {expected_output}], got [{}, {}]",
                projection.input_features, projection.output_features
            ),
        ));
    }
    let (block_elements, block_bytes) = match projection.kind {
        Gemma4NativeProjectionKind::Q4K => (GGML_K_QUANT_BLOCK_ELEMENTS, GGML_Q4_K_BLOCK_BYTES),
        Gemma4NativeProjectionKind::Q5K => (GGML_K_QUANT_BLOCK_ELEMENTS, GGML_Q5_K_BLOCK_BYTES),
        Gemma4NativeProjectionKind::Q6K => (GGML_K_QUANT_BLOCK_ELEMENTS, GGML_Q6_K_BLOCK_BYTES),
        Gemma4NativeProjectionKind::Q8_0 => (QK8_0, Q8_0_BLOCK_BYTES),
    };
    if projection.input_features % block_elements != 0 {
        return Err(invalid_at(
            path,
            field,
            &format!(
                "input_features {} is not divisible by the {:?} block size {block_elements}",
                projection.input_features, projection.kind
            ),
        ));
    }
    let blocks_per_output = projection.input_features / block_elements;
    let expected_len = projection
        .output_features
        .checked_mul(blocks_per_output)
        .and_then(|blocks| blocks.checked_mul(block_bytes))
        .ok_or_else(|| invalid_at(path, field, "native projection byte length overflows usize"))?;
    if projection.data.len() != expected_len {
        return Err(invalid_at(
            path,
            field,
            &format!(
                "expected {expected_len} raw native projection bytes, got {}",
                projection.data.len()
            ),
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Gemma4LayerAttentionDims {
    key_length: usize,
    q_width: usize,
    k_width: usize,
    v_width: usize,
}

struct Gemma4LayerKvActivations {
    attention: Gemma4LayerAttentionDims,
    k: Vec<f32>,
    v: Vec<f32>,
}

fn gemma4_layer_attention_dims(
    config: &Gemma4Config,
    layer: usize,
    path: Option<&Path>,
) -> Result<Gemma4LayerAttentionDims> {
    let is_global_attention = gemma4_uses_global_attention(config, layer);
    let (key_length, value_length) = if is_global_attention {
        (config.attention_key_length, config.attention_value_length)
    } else {
        (
            config.attention_key_length_swa,
            config.attention_value_length_swa,
        )
    };
    let q_width = checked_dim_product(
        "gemma4.attention.head_count * layer_attention.key_length",
        config.attention_head_count,
        key_length,
        path,
    )?;
    let k_width = checked_dim_product(
        "gemma4.attention.head_count_kv * layer_attention.key_length",
        config.attention_head_count_kv,
        key_length,
        path,
    )?;
    let v_width = checked_dim_product(
        "gemma4.attention.head_count_kv * layer_attention.value_length",
        config.attention_head_count_kv,
        value_length,
        path,
    )?;

    Ok(Gemma4LayerAttentionDims {
        key_length,
        q_width,
        k_width,
        v_width,
    })
}

fn take_text_tensor(
    by_name: &mut BTreeMap<String, LoadedTensor>,
    spec: Gemma4TensorSpec,
) -> Result<Vec<f32>> {
    let tensor = by_name
        .remove(&spec.name)
        .ok_or_else(|| invalid_at(None, &spec.name, "required Gemma4 text tensor is missing"))?;
    check_loaded_dequantized_tensor(&tensor, &spec, None)?;
    Ok(tensor.values)
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    debug_assert_eq!(src.len(), rows * cols);
    let mut dst = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

/// The BF16 bits of values dequantized from a BF16 tensor. Each must be
/// exactly representable (low 16 bits zero), or the tensor was not BF16.
fn bf16_bits_of_exact_values(name: &str, values: &[f32]) -> Result<Vec<u16>> {
    values
        .iter()
        .map(|v| {
            let bits = v.to_bits();
            if bits & 0xffff == 0 {
                Ok((bits >> 16) as u16)
            } else {
                Err(invalid_at(
                    None,
                    name,
                    "value is not exactly representable in BF16",
                ))
            }
        })
        .collect()
}

fn gguf_matrix_to_ocelotl_weight(src: &[f32], input_dim: usize, output_dim: usize) -> Vec<f32> {
    transpose_2d(src, output_dim, input_dim)
}

/// A projection computed by a native kernel may hold no dense copy (length
/// 0); otherwise its dense weights must have the full length.
fn check_projection_len(has_native: bool, field: &str, got: usize, expected: usize) -> Result<()> {
    if has_native && got == 0 {
        return Ok(());
    }
    check_text_len(field, got, expected)
}

fn check_text_len(field: &str, got: usize, expected: usize) -> Result<()> {
    if got == expected {
        Ok(())
    } else {
        Err(invalid(
            field,
            &format!("expected length {expected}, got {got}"),
        ))
    }
}

fn required_gemma4_tensor_specs(config: &Gemma4Config) -> Vec<Gemma4TensorSpec> {
    let per_layer_width = config
        .block_count
        .saturating_mul(config.embedding_length_per_layer_input);
    let mut specs =
        Vec::with_capacity(6usize.saturating_add(config.block_count.saturating_mul(17)));

    specs.push(tensor_spec(
        "token_embd.weight",
        &[config.embedding_length, config.tokenizer_token_count],
        Gemma4TensorKind::Projection,
    ));
    specs.push(tensor_spec(
        "output_norm.weight",
        &[config.embedding_length],
        Gemma4TensorKind::F32,
    ));
    specs.push(tensor_spec(
        "rope_freqs.weight",
        &[config.rope_dimension_count / 2],
        Gemma4TensorKind::F32,
    ));
    specs.push(tensor_spec(
        "per_layer_model_proj.weight",
        &[config.embedding_length, per_layer_width],
        Gemma4TensorKind::BF16,
    ));
    specs.push(tensor_spec(
        "per_layer_proj_norm.weight",
        &[config.embedding_length_per_layer_input],
        Gemma4TensorKind::F32,
    ));
    specs.push(tensor_spec(
        "per_layer_token_embd.weight",
        &[per_layer_width, config.tokenizer_token_count],
        Gemma4TensorKind::Projection,
    ));

    for layer in 0..config.block_count {
        let is_global_attention = gemma4_uses_global_attention(config, layer);
        let (key_length, value_length) = if is_global_attention {
            (config.attention_key_length, config.attention_value_length)
        } else {
            (
                config.attention_key_length_swa,
                config.attention_value_length_swa,
            )
        };
        let q_width = config.attention_head_count.saturating_mul(key_length);
        let k_width = config.attention_head_count_kv.saturating_mul(key_length);
        let v_width = config.attention_head_count_kv.saturating_mul(value_length);

        specs.push(tensor_spec(
            &format!("blk.{layer}.attn_norm.weight"),
            &[config.embedding_length],
            Gemma4TensorKind::F32,
        ));
        specs.push(tensor_spec(
            &format!("blk.{layer}.attn_q.weight"),
            &[config.embedding_length, q_width],
            Gemma4TensorKind::Projection,
        ));
        specs.push(tensor_spec(
            &format!("blk.{layer}.attn_k.weight"),
            &[config.embedding_length, k_width],
            Gemma4TensorKind::Projection,
        ));
        specs.push(tensor_spec(
            &format!("blk.{layer}.attn_v.weight"),
            &[config.embedding_length, v_width],
            Gemma4TensorKind::Projection,
        ));
        specs.push(tensor_spec(
            &format!("blk.{layer}.attn_output.weight"),
            &[q_width, config.embedding_length],
            Gemma4TensorKind::Projection,
        ));
        specs.push(tensor_spec(
            &format!("blk.{layer}.attn_q_norm.weight"),
            &[key_length],
            Gemma4TensorKind::F32,
        ));
        specs.push(tensor_spec(
            &format!("blk.{layer}.attn_k_norm.weight"),
            &[key_length],
            Gemma4TensorKind::F32,
        ));
        specs.push(tensor_spec(
            &format!("blk.{layer}.ffn_norm.weight"),
            &[config.embedding_length],
            Gemma4TensorKind::F32,
        ));
        specs.push(tensor_spec(
            &format!("blk.{layer}.ffn_gate.weight"),
            &[config.embedding_length, config.feed_forward_length],
            Gemma4TensorKind::Projection,
        ));
        specs.push(tensor_spec(
            &format!("blk.{layer}.ffn_up.weight"),
            &[config.embedding_length, config.feed_forward_length],
            Gemma4TensorKind::Projection,
        ));
        specs.push(tensor_spec(
            &format!("blk.{layer}.ffn_down.weight"),
            &[config.feed_forward_length, config.embedding_length],
            Gemma4TensorKind::Projection,
        ));
        specs.push(tensor_spec(
            &format!("blk.{layer}.inp_gate.weight"),
            &[
                config.embedding_length,
                config.embedding_length_per_layer_input,
            ],
            Gemma4TensorKind::Projection,
        ));
        specs.push(tensor_spec(
            &format!("blk.{layer}.proj.weight"),
            &[
                config.embedding_length_per_layer_input,
                config.embedding_length,
            ],
            Gemma4TensorKind::Projection,
        ));
        specs.push(tensor_spec(
            &format!("blk.{layer}.layer_output_scale.weight"),
            &[1],
            Gemma4TensorKind::F32,
        ));
        specs.push(tensor_spec(
            &format!("blk.{layer}.post_attention_norm.weight"),
            &[config.embedding_length],
            Gemma4TensorKind::F32,
        ));
        specs.push(tensor_spec(
            &format!("blk.{layer}.post_ffw_norm.weight"),
            &[config.embedding_length],
            Gemma4TensorKind::F32,
        ));
        specs.push(tensor_spec(
            &format!("blk.{layer}.post_norm.weight"),
            &[config.embedding_length],
            Gemma4TensorKind::F32,
        ));
    }

    specs
}

fn tensor_spec(name: &str, shape: &[usize], kind: Gemma4TensorKind) -> Gemma4TensorSpec {
    Gemma4TensorSpec {
        name: name.to_string(),
        shape: shape.to_vec(),
        kind,
    }
}

fn gemma4_uses_global_attention(config: &Gemma4Config, layer: usize) -> bool {
    !gemma4_uses_swa_attention(config, layer)
}

fn gemma4_uses_swa_attention(config: &Gemma4Config, layer: usize) -> bool {
    config
        .attention_sliding_window_pattern
        .as_ref()
        .and_then(|pattern| pattern.get(layer).copied())
        .unwrap_or(layer % 6 != 5)
}

fn gemma4_shared_kv_source_layer(config: &Gemma4Config, layer: usize) -> Result<Option<usize>> {
    if layer >= config.block_count {
        return Err(invalid(
            "gemma4.attention.shared_kv_layers",
            &format!(
                "layer index {layer} is out of range for block_count {}",
                config.block_count
            ),
        ));
    }

    let Some(shared_layers) = config.attention_shared_kv_layers else {
        return Ok(None);
    };
    validate_positive("gemma4.attention.shared_kv_layers", shared_layers)?;

    let kv_from_start = config
        .block_count
        .checked_sub(shared_layers)
        .ok_or_else(|| {
            invalid(
                "gemma4.attention.shared_kv_layers",
                &format!(
                    "shared layer count {shared_layers} exceeds block_count {}",
                    config.block_count
                ),
            )
        })?;
    if layer < kv_from_start {
        return Ok(None);
    }

    let (source_layer, target_kind) = if gemma4_uses_swa_attention(config, layer) {
        (kv_from_start.checked_sub(2), "SWA/windowed attention")
    } else {
        (kv_from_start.checked_sub(1), "global/dense attention")
    };
    source_layer
        .filter(|source| *source < layer)
        .ok_or_else(|| {
            invalid(
                "gemma4.attention.shared_kv_layers",
                &format!(
                    "shared KV layer {layer} requires an earlier {target_kind} source layer before first shared layer {kv_from_start}"
                ),
            )
        })
        .map(Some)
}

fn validate_shared_kv_layers(config: &Gemma4Config) -> Result<()> {
    let Some(shared_layers) = config.attention_shared_kv_layers else {
        return Ok(());
    };
    validate_positive("gemma4.attention.shared_kv_layers", shared_layers)?;

    let kv_from_start = config
        .block_count
        .checked_sub(shared_layers)
        .ok_or_else(|| {
            invalid(
                "gemma4.attention.shared_kv_layers",
                &format!(
                    "shared layer count {shared_layers} exceeds block_count {}",
                    config.block_count
                ),
            )
        })?;
    for layer in kv_from_start..config.block_count {
        let source = gemma4_shared_kv_source_layer(config, layer)?.ok_or_else(|| {
            invalid(
                "gemma4.attention.shared_kv_layers",
                &format!("shared layer {layer} did not resolve to a source layer"),
            )
        })?;
        if gemma4_uses_swa_attention(config, source) != gemma4_uses_swa_attention(config, layer) {
            let target_kind = if gemma4_uses_swa_attention(config, layer) {
                "SWA/windowed"
            } else {
                "global/dense"
            };
            let source_kind = if gemma4_uses_swa_attention(config, source) {
                "SWA/windowed"
            } else {
                "global/dense"
            };
            return Err(invalid(
                "gemma4.attention.shared_kv_layers",
                &format!(
                    "shared KV source layer {source} is {source_kind}, but layer {layer} is {target_kind}"
                ),
            ));
        }
    }

    Ok(())
}

fn validate_gemma4_tensor_dimensions(config: &Gemma4Config, path: Option<&Path>) -> Result<()> {
    checked_dim_product(
        "gemma4.block_count * gemma4.embedding_length_per_layer_input",
        config.block_count,
        config.embedding_length_per_layer_input,
        path,
    )?;
    checked_dim_product(
        "gemma4.attention.head_count * gemma4.attention.key_length",
        config.attention_head_count,
        config.attention_key_length,
        path,
    )?;
    checked_dim_product(
        "gemma4.attention.head_count_kv * gemma4.attention.key_length",
        config.attention_head_count_kv,
        config.attention_key_length,
        path,
    )?;
    checked_dim_product(
        "gemma4.attention.head_count_kv * gemma4.attention.value_length",
        config.attention_head_count_kv,
        config.attention_value_length,
        path,
    )?;
    checked_dim_product(
        "gemma4.attention.head_count * gemma4.attention.key_length_swa",
        config.attention_head_count,
        config.attention_key_length_swa,
        path,
    )?;
    checked_dim_product(
        "gemma4.attention.head_count_kv * gemma4.attention.key_length_swa",
        config.attention_head_count_kv,
        config.attention_key_length_swa,
        path,
    )?;
    checked_dim_product(
        "gemma4.attention.head_count_kv * gemma4.attention.value_length_swa",
        config.attention_head_count_kv,
        config.attention_value_length_swa,
        path,
    )?;
    Ok(())
}

fn checked_dim_product(
    field: &str,
    left: usize,
    right: usize,
    path: Option<&Path>,
) -> Result<usize> {
    left.checked_mul(right)
        .ok_or_else(|| invalid_at(path, field, &format!("{left} * {right} overflows usize")))
}

fn check_gguf_tensor(
    manifest: &GgufManifest,
    spec: &Gemma4TensorSpec,
    path: Option<&Path>,
) -> Result<()> {
    let tensor = manifest
        .tensors
        .iter()
        .find(|tensor| tensor.name == spec.name)
        .ok_or_else(|| {
            OcelotlError::from(InvalidModelError {
                path: path.map(|p| p.to_path_buf()),
                field: Some(spec.name.clone()),
                message: format!("tensor `{}` not found in GGUF header", spec.name),
            })
        })?;
    if tensor.shape != spec.shape {
        return Err(OcelotlError::from(InvalidModelError {
            path: path.map(|p| p.to_path_buf()),
            field: Some(spec.name.clone()),
            message: format!(
                "tensor `{}` has shape {:?}, expected {:?}",
                spec.name, tensor.shape, spec.shape,
            ),
        }));
    }
    if !tensor_kind_matches(tensor, spec.kind) {
        return Err(OcelotlError::from(InvalidModelError {
            path: path.map(|p| p.to_path_buf()),
            field: Some(spec.name.clone()),
            message: format!(
                "tensor `{}` has type {:?}, expected {}",
                spec.name,
                tensor.tensor_type,
                tensor_kind_label(spec.kind),
            ),
        }));
    }
    Ok(())
}

fn check_loaded_dense_tensor(
    tensor: &LoadedTensor,
    spec: &Gemma4TensorSpec,
    path: Option<&Path>,
) -> Result<()> {
    if tensor.shape != spec.shape {
        return Err(invalid_at(
            path,
            &spec.name,
            &format!(
                "tensor `{}` has shape {:?}, expected {:?}",
                spec.name, tensor.shape, spec.shape,
            ),
        ));
    }
    if !loaded_dense_kind_matches(tensor.dtype, spec.kind) {
        return Err(invalid_at(
            path,
            &spec.name,
            &format!(
                "tensor `{}` has dtype {:?}, expected {}",
                spec.name,
                tensor.dtype,
                tensor_kind_label(spec.kind),
            ),
        ));
    }

    let expected_len = checked_shape_len(&spec.name, &spec.shape, path)?;
    if tensor.values.len() != expected_len {
        return Err(invalid_at(
            path,
            &spec.name,
            &format!(
                "tensor `{}` has {} values, expected {expected_len}",
                spec.name,
                tensor.values.len(),
            ),
        ));
    }
    Ok(())
}

fn check_loaded_dequantized_tensor(
    tensor: &LoadedTensor,
    spec: &Gemma4TensorSpec,
    path: Option<&Path>,
) -> Result<()> {
    if tensor.shape != spec.shape {
        return Err(invalid_at(
            path,
            &spec.name,
            &format!(
                "tensor `{}` has shape {:?}, expected {:?}",
                spec.name, tensor.shape, spec.shape,
            ),
        ));
    }
    if !loaded_dequantized_kind_matches(tensor.dtype, spec.kind) {
        return Err(invalid_at(
            path,
            &spec.name,
            &format!(
                "tensor `{}` has dtype {:?}, expected {}",
                spec.name,
                tensor.dtype,
                tensor_dequantized_kind_label(spec.kind),
            ),
        ));
    }

    let expected_len = checked_shape_len(&spec.name, &spec.shape, path)?;
    if tensor.values.len() != expected_len {
        return Err(invalid_at(
            path,
            &spec.name,
            &format!(
                "tensor `{}` has {} values, expected {expected_len}",
                spec.name,
                tensor.values.len(),
            ),
        ));
    }
    Ok(())
}

fn checked_shape_len(field: &str, shape: &[usize], path: Option<&Path>) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, dim| {
        acc.checked_mul(*dim)
            .ok_or_else(|| invalid_at(path, field, "tensor shape product overflows usize"))
    })
}

fn loaded_dense_kind_matches(dtype: SupportedDtype, expected: Gemma4TensorKind) -> bool {
    matches!(
        (dtype, expected),
        (SupportedDtype::F32, Gemma4TensorKind::F32)
            | (SupportedDtype::BF16, Gemma4TensorKind::BF16)
    )
}

fn loaded_dequantized_kind_matches(dtype: SupportedDtype, expected: Gemma4TensorKind) -> bool {
    matches!(
        (dtype, expected),
        (SupportedDtype::F32, Gemma4TensorKind::F32)
            | (SupportedDtype::BF16, Gemma4TensorKind::BF16)
            | (SupportedDtype::F32, Gemma4TensorKind::Projection)
            | (SupportedDtype::F16, Gemma4TensorKind::Projection)
            | (SupportedDtype::BF16, Gemma4TensorKind::Projection)
    )
}

/// Tensor types the native projection kernels run directly.
fn is_native_quantized(tensor_type: GgmlTensorType) -> bool {
    matches!(
        tensor_type,
        GgmlTensorType::Q4K | GgmlTensorType::Q5K | GgmlTensorType::Q6K | GgmlTensorType::Q8_0
    )
}

fn tensor_kind_matches(tensor: &GgufTensorEntry, expected: Gemma4TensorKind) -> bool {
    match expected {
        Gemma4TensorKind::F32 => tensor.tensor_type == GgmlTensorType::F32,
        Gemma4TensorKind::BF16 => tensor.tensor_type == GgmlTensorType::BF16,
        Gemma4TensorKind::Projection => {
            is_native_quantized(tensor.tensor_type)
                || matches!(
                    tensor.tensor_type,
                    GgmlTensorType::F32 | GgmlTensorType::F16 | GgmlTensorType::BF16
                )
        }
    }
}

fn tensor_kind_label(kind: Gemma4TensorKind) -> &'static str {
    match kind {
        Gemma4TensorKind::F32 => "F32",
        Gemma4TensorKind::BF16 => "BF16",
        Gemma4TensorKind::Projection => "one of Q4K, Q5K, Q6K, Q8_0, F32, F16, BF16",
    }
}

fn tensor_dequantized_kind_label(kind: Gemma4TensorKind) -> &'static str {
    match kind {
        Gemma4TensorKind::F32 => "F32",
        Gemma4TensorKind::BF16 => "BF16",
        Gemma4TensorKind::Projection => {
            "F32, or F32 dequantized from one of Q4K, Q5K, Q6K, F16, BF16"
        }
    }
}

fn metadata_string(manifest: &GgufManifest, key: &str) -> Result<String> {
    match manifest.metadata_value(key) {
        Some(GgufMetadataValue::String(value)) => Ok(value.clone()),
        Some(other) => Err(invalid(
            key,
            &format!("must be a GGUF string metadata value, got {other:?}"),
        )),
        None => Err(missing(key)),
    }
}

fn optional_string(manifest: &GgufManifest, key: &str) -> Option<String> {
    match manifest.metadata_value(key) {
        Some(GgufMetadataValue::String(value)) => Some(value.clone()),
        _ => None,
    }
}

fn required_usize(manifest: &GgufManifest, key: &str) -> Result<usize> {
    match manifest.metadata_value(key) {
        Some(GgufMetadataValue::U32(value)) => Ok(*value as usize),
        Some(GgufMetadataValue::U64(value)) => (*value)
            .try_into()
            .map_err(|_| invalid(key, &format!("{value} does not fit in usize"))),
        Some(other) => Err(invalid(
            key,
            &format!("must be a GGUF unsigned integer metadata value, got {other:?}"),
        )),
        None => Err(missing(key)),
    }
}

fn optional_usize(manifest: &GgufManifest, key: &str) -> Result<Option<usize>> {
    if manifest.metadata_value(key).is_none() {
        return Ok(None);
    }
    required_usize(manifest, key).map(Some)
}

fn required_u32(manifest: &GgufManifest, key: &str) -> Result<u32> {
    match manifest.metadata_value(key) {
        Some(GgufMetadataValue::U32(value)) => Ok(*value),
        Some(GgufMetadataValue::U64(value)) => (*value)
            .try_into()
            .map_err(|_| invalid(key, &format!("{value} does not fit in u32"))),
        Some(other) => Err(invalid(
            key,
            &format!("must be a GGUF unsigned integer metadata value, got {other:?}"),
        )),
        None => Err(missing(key)),
    }
}

fn required_f32(manifest: &GgufManifest, key: &str) -> Result<f32> {
    match manifest.metadata_value(key) {
        Some(GgufMetadataValue::F32(value)) => Ok(*value),
        Some(GgufMetadataValue::F64(value)) => Ok(*value as f32),
        Some(GgufMetadataValue::U32(value)) => Ok(*value as f32),
        Some(GgufMetadataValue::U64(value)) => Ok(*value as f32),
        Some(other) => Err(invalid(
            key,
            &format!("must be a GGUF numeric metadata value, got {other:?}"),
        )),
        None => Err(missing(key)),
    }
}

fn optional_f32(manifest: &GgufManifest, key: &str) -> Result<Option<f32>> {
    if manifest.metadata_value(key).is_none() {
        return Ok(None);
    }
    required_f32(manifest, key).map(Some)
}

fn optional_bool_array(manifest: &GgufManifest, key: &str) -> Result<Option<Vec<bool>>> {
    match manifest.metadata_value(key) {
        None => Ok(None),
        Some(GgufMetadataValue::BoolArray(values)) => Ok(Some(values.clone())),
        Some(GgufMetadataValue::Array {
            element_type: GgufMetadataType::Bool,
            len,
        }) => Err(invalid(
            key,
            &format!(
                "must preserve GGUF bool array values, got summarized bool array of length {len}",
            ),
        )),
        Some(GgufMetadataValue::Array { element_type, .. }) => Err(invalid(
            key,
            &format!("must be a GGUF Bool array metadata value, got {element_type:?} array"),
        )),
        Some(other) => Err(invalid(
            key,
            &format!("must be a GGUF bool array metadata value, got {other:?}"),
        )),
    }
}

fn tokenizer_token_count(manifest: &GgufManifest) -> Result<usize> {
    match manifest.metadata_value("tokenizer.ggml.tokens") {
        Some(GgufMetadataValue::Array {
            element_type: GgufMetadataType::String,
            len,
        }) if *len > 0 => (*len).try_into().map_err(|_| {
            invalid(
                "tokenizer.ggml.tokens",
                &format!("token count {len} does not fit in usize"),
            )
        }),
        Some(GgufMetadataValue::Array { len: 0, .. }) => Err(invalid(
            "tokenizer.ggml.tokens",
            "must contain at least one tokenizer token",
        )),
        Some(other) => Err(invalid(
            "tokenizer.ggml.tokens",
            &format!("must be a GGUF string array metadata value, got {other:?}"),
        )),
        None => Err(missing("tokenizer.ggml.tokens")),
    }
}

fn validate_positive(field: &str, value: usize) -> Result<()> {
    if value == 0 {
        Err(invalid(field, "must be > 0"))
    } else {
        Ok(())
    }
}

fn validate_even(field: &str, value: usize) -> Result<()> {
    if value % 2 != 0 {
        Err(invalid(field, &format!("must be even; got {value}")))
    } else {
        Ok(())
    }
}

fn validate_finite_positive(field: &str, value: f32) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        Err(invalid(
            field,
            &format!("must be finite and > 0; got {value}"),
        ))
    } else {
        Ok(())
    }
}

fn validate_sliding_window_pattern_len(pattern: &[bool], block_count: usize) -> Result<()> {
    if pattern.len() != block_count {
        Err(invalid(
            "gemma4.attention.sliding_window_pattern",
            &format!(
                "must contain exactly one bool per block_count layer; got {}, expected {block_count}",
                pattern.len()
            ),
        ))
    } else {
        Ok(())
    }
}

fn is_quantized_tensor_type(tensor_type: GgmlTensorType) -> bool {
    !matches!(
        tensor_type,
        GgmlTensorType::F32
            | GgmlTensorType::F16
            | GgmlTensorType::BF16
            | GgmlTensorType::I8
            | GgmlTensorType::I16
            | GgmlTensorType::I32
            | GgmlTensorType::I64
            | GgmlTensorType::F64
    )
}

fn missing(field: &str) -> OcelotlError {
    invalid(field, "missing required Gemma4 GGUF metadata field")
}

fn invalid(field: &str, message: &str) -> OcelotlError {
    invalid_at(None, field, message)
}

fn invalid_at(path: Option<&Path>, field: &str, message: &str) -> OcelotlError {
    OcelotlError::from(InvalidModelError {
        path: path.map(|p| p.to_path_buf()),
        field: Some(field.to_string()),
        message: message.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ocelotl_loader::{GgufMetadataEntry, GgufTensorEntry};
    use serde::Deserialize;
    use std::path::{Path, PathBuf};

    #[derive(Debug)]
    struct CaptureFirstRmsnormBackend {
        context: ocelotl_kernels::KernelContext,
        first_input: std::sync::Mutex<Option<Vec<f32>>>,
    }

    impl CaptureFirstRmsnormBackend {
        fn new() -> Self {
            Self {
                context: ocelotl_kernels::KernelContext {
                    device: ocelotl_core::Device::Cpu,
                },
                first_input: std::sync::Mutex::new(None),
            }
        }

        fn captured_input(&self) -> Option<Vec<f32>> {
            self.first_input.lock().unwrap().clone()
        }
    }

    impl KernelBackend for CaptureFirstRmsnormBackend {
        fn name(&self) -> &'static str {
            "capture-first-rmsnorm"
        }

        fn context(&self) -> &ocelotl_kernels::KernelContext {
            &self.context
        }

        fn matmul(
            &self,
            a: &[f32],
            _a_shape: (usize, usize),
            _b: &[f32],
            _b_shape: (usize, usize),
            _out: &mut [f32],
        ) -> Result<()> {
            let mut first_input = self.first_input.lock().unwrap();
            if first_input.is_none() {
                *first_input = Some(a.to_vec());
            }
            Err(capture_backend_error("captured first matmul input"))
        }

        /// The per-layer input projection is the model's first product.
        fn linear_bf16(
            &self,
            x: &[f32],
            _rows: usize,
            _matrix: ocelotl_kernels::Bf16MatrixRef<'_>,
            _activations: ocelotl_kernels::Bf16Activations,
            _out: &mut [f32],
        ) -> Result<()> {
            let mut first_input = self.first_input.lock().unwrap();
            if first_input.is_none() {
                *first_input = Some(x.to_vec());
            }
            Err(capture_backend_error("captured first projection input"))
        }

        #[allow(clippy::too_many_arguments)]
        fn linear_out_by_in(
            &self,
            _x: &[f32],
            _rows: usize,
            _in_features: usize,
            _weight_out_by_in: &[f32],
            _out_features: usize,
            _bias: Option<&[f32]>,
            _out: &mut [f32],
        ) -> Result<()> {
            Err(capture_backend_error(
                "linear_out_by_in should not run in this test",
            ))
        }

        #[allow(clippy::too_many_arguments)]
        fn scaled_dot_product_attention(
            &self,
            _q: &[f32],
            _k: &[f32],
            _v: &[f32],
            _seq_len: usize,
            _num_q_heads: usize,
            _num_kv_heads: usize,
            _head_dim: usize,
            _out: &mut [f32],
        ) -> Result<()> {
            Err(capture_backend_error(
                "attention should not run in this test",
            ))
        }

        fn rope_apply_inplace(
            &self,
            _x: &mut [f32],
            _head_dim: usize,
            _position: usize,
            _theta: f32,
        ) -> Result<()> {
            Err(capture_backend_error("rope should not run in this test"))
        }

        fn rmsnorm(
            &self,
            x: &[f32],
            _rows: usize,
            _hidden: usize,
            _weight: &[f32],
            _epsilon: f32,
            _out: &mut [f32],
        ) -> Result<()> {
            let mut first_input = self.first_input.lock().unwrap();
            if first_input.is_none() {
                *first_input = Some(x.to_vec());
            }
            Err(capture_backend_error("captured first rmsnorm input"))
        }

        #[allow(clippy::too_many_arguments)]
        fn mlp_gated_silu(
            &self,
            _x: &[f32],
            _rows: usize,
            _hidden: usize,
            _intermediate: usize,
            _gate_w: &[f32],
            _up_w: &[f32],
            _down_w: &[f32],
            _gate_buf: &mut [f32],
            _up_buf: &mut [f32],
            _out: &mut [f32],
        ) -> Result<()> {
            Err(capture_backend_error("mlp should not run in this test"))
        }

        fn vec_add(&self, _a: &[f32], _b: &[f32], _out: &mut [f32]) -> Result<()> {
            Err(capture_backend_error("vec_add should not run in this test"))
        }
    }

    #[derive(Debug, Clone)]
    struct CapturedAttentionCall {
        scale: f32,
        v: Vec<f32>,
        windowed: bool,
    }

    #[derive(Debug, Clone, Default)]
    struct CapturedRopeCalls {
        plain: usize,
        factored: usize,
        first_factors: Option<Vec<f32>>,
        /// Calls that asked for llama.cpp's arithmetic.
        ggml_x86: usize,
    }

    #[derive(Debug)]
    struct CaptureAttentionBackend {
        context: ocelotl_kernels::KernelContext,
        cpu: ocelotl_kernels::CpuKernelBackend,
        captured: std::sync::Mutex<Option<CapturedAttentionCall>>,
        rope_calls: std::sync::Mutex<CapturedRopeCalls>,
    }

    impl CaptureAttentionBackend {
        fn new() -> Self {
            Self {
                context: ocelotl_kernels::KernelContext {
                    device: ocelotl_core::Device::Cpu,
                },
                cpu: ocelotl_kernels::CpuKernelBackend::scalar(),
                captured: std::sync::Mutex::new(None),
                rope_calls: std::sync::Mutex::new(CapturedRopeCalls::default()),
            }
        }

        fn captured_attention(&self) -> Option<CapturedAttentionCall> {
            self.captured.lock().unwrap().clone()
        }

        fn captured_rope_calls(&self) -> CapturedRopeCalls {
            self.rope_calls.lock().unwrap().clone()
        }

        fn capture_attention(&self, v: &[f32], scale: f32, windowed: bool) -> Result<()> {
            *self.captured.lock().unwrap() = Some(CapturedAttentionCall {
                scale,
                v: v.to_vec(),
                windowed,
            });
            Err(capture_attention_backend_error("captured attention input"))
        }
    }

    impl KernelBackend for CaptureAttentionBackend {
        fn name(&self) -> &'static str {
            "capture-attention"
        }

        fn context(&self) -> &ocelotl_kernels::KernelContext {
            &self.context
        }

        fn matmul(
            &self,
            a: &[f32],
            a_shape: (usize, usize),
            b: &[f32],
            b_shape: (usize, usize),
            out: &mut [f32],
        ) -> Result<()> {
            self.cpu.matmul(a, a_shape, b, b_shape, out)
        }

        #[allow(clippy::too_many_arguments)]
        fn linear_out_by_in(
            &self,
            x: &[f32],
            rows: usize,
            in_features: usize,
            weight_out_by_in: &[f32],
            out_features: usize,
            bias: Option<&[f32]>,
            out: &mut [f32],
        ) -> Result<()> {
            self.cpu.linear_out_by_in(
                x,
                rows,
                in_features,
                weight_out_by_in,
                out_features,
                bias,
                out,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn scaled_dot_product_attention(
            &self,
            _q: &[f32],
            _k: &[f32],
            _v: &[f32],
            _seq_len: usize,
            _num_q_heads: usize,
            _num_kv_heads: usize,
            _head_dim: usize,
            _out: &mut [f32],
        ) -> Result<()> {
            Err(capture_attention_backend_error(
                "Gemma4 must use explicit-scale attention",
            ))
        }

        #[allow(clippy::too_many_arguments)]
        fn scaled_dot_product_attention_with_scale(
            &self,
            _q: &[f32],
            _k: &[f32],
            v: &[f32],
            _seq_len: usize,
            _num_q_heads: usize,
            _num_kv_heads: usize,
            _head_dim: usize,
            scale: f32,
            _out: &mut [f32],
        ) -> Result<()> {
            self.capture_attention(v, scale, false)
        }

        #[allow(clippy::too_many_arguments)]
        fn scaled_dot_product_attention_windowed_with_scale(
            &self,
            _q: &[f32],
            _k: &[f32],
            v: &[f32],
            _seq_len: usize,
            _num_q_heads: usize,
            _num_kv_heads: usize,
            _head_dim: usize,
            _sliding_window: usize,
            scale: f32,
            _out: &mut [f32],
        ) -> Result<()> {
            self.capture_attention(v, scale, true)
        }

        fn rope_apply_inplace(
            &self,
            x: &mut [f32],
            head_dim: usize,
            position: usize,
            theta: f32,
        ) -> Result<()> {
            self.rope_calls.lock().unwrap().plain += 1;
            self.cpu.rope_apply_inplace(x, head_dim, position, theta)
        }

        fn rope_apply_inplace_with_factors(
            &self,
            x: &mut [f32],
            head_dim: usize,
            position: usize,
            theta: f32,
            freq_factors: &[f32],
        ) -> Result<()> {
            let mut calls = self.rope_calls.lock().unwrap();
            calls.factored += 1;
            if calls.first_factors.is_none() {
                calls.first_factors = Some(freq_factors[..head_dim / 2].to_vec());
            }
            drop(calls);
            self.cpu
                .rope_apply_inplace_with_factors(x, head_dim, position, theta, freq_factors)
        }

        fn rope_apply_inplace_with_arithmetic(
            &self,
            x: &mut [f32],
            head_dim: usize,
            position: usize,
            theta: f32,
            freq_factors: Option<&[f32]>,
            arithmetic: RopeArithmetic,
        ) -> Result<()> {
            let mut calls = self.rope_calls.lock().unwrap();
            match freq_factors {
                Some(factors) => {
                    calls.factored += 1;
                    if calls.first_factors.is_none() {
                        calls.first_factors = Some(factors[..head_dim / 2].to_vec());
                    }
                }
                None => calls.plain += 1,
            }
            if arithmetic == RopeArithmetic::GgmlX86 {
                calls.ggml_x86 += 1;
            }
            drop(calls);
            self.cpu.rope_apply_inplace_with_arithmetic(
                x,
                head_dim,
                position,
                theta,
                freq_factors,
                arithmetic,
            )
        }

        fn rmsnorm(
            &self,
            x: &[f32],
            rows: usize,
            hidden: usize,
            weight: &[f32],
            epsilon: f32,
            out: &mut [f32],
        ) -> Result<()> {
            self.cpu.rmsnorm(x, rows, hidden, weight, epsilon, out)
        }

        #[allow(clippy::too_many_arguments)]
        fn mlp_gated_silu(
            &self,
            _x: &[f32],
            _rows: usize,
            _hidden: usize,
            _intermediate: usize,
            _gate_w: &[f32],
            _up_w: &[f32],
            _down_w: &[f32],
            _gate_buf: &mut [f32],
            _up_buf: &mut [f32],
            _out: &mut [f32],
        ) -> Result<()> {
            Err(capture_attention_backend_error(
                "mlp should not run in this test",
            ))
        }

        fn vec_add(&self, _a: &[f32], _b: &[f32], _out: &mut [f32]) -> Result<()> {
            Err(capture_attention_backend_error(
                "vec_add should not run in this test",
            ))
        }
    }

    fn capture_backend_error(message: &str) -> OcelotlError {
        OcelotlError::Kernel(ocelotl_core::KernelError {
            backend: "capture-first-rmsnorm".to_string(),
            message: message.to_string(),
        })
    }

    fn capture_attention_backend_error(message: &str) -> OcelotlError {
        OcelotlError::Kernel(ocelotl_core::KernelError {
            backend: "capture-attention".to_string(),
            message: message.to_string(),
        })
    }

    #[derive(Debug, Deserialize)]
    struct Gemma4Fixture {
        gguf: Gemma4FixtureGguf,
    }

    #[derive(Debug, Deserialize)]
    struct Gemma4FixtureGguf {
        version: u32,
        metadata: Vec<FixtureMetadataEntry>,
        tensors: Vec<FixtureTensor>,
    }

    #[derive(Debug, Deserialize)]
    struct FixtureMetadataEntry {
        key: String,
        value: FixtureMetadataValue,
    }

    #[derive(Debug, Deserialize)]
    #[serde(tag = "type", rename_all = "snake_case")]
    enum FixtureMetadataValue {
        U32 {
            value: u32,
        },
        F32 {
            value: f32,
        },
        String {
            value: String,
        },
        Array {
            element_type: String,
            len: u64,
            #[serde(default)]
            values: Option<Vec<bool>>,
        },
    }

    #[derive(Debug, Deserialize)]
    struct FixtureTensor {
        name: String,
        shape: Vec<usize>,
        tensor_type: String,
    }

    fn fixture_path(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/metadata")
            .join(name)
    }

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn local_gemma4_gguf_path() -> PathBuf {
        if let Ok(path) = std::env::var("OCELOTL_GEMMA4_GGUF_PATH") {
            return PathBuf::from(path);
        }
        repo_root()
            .join("local-artifacts")
            .join("gemma4_e4b_it_q4_k_m")
            .join("google_gemma-4-E4B-it-Q4_K_M.gguf")
    }

    fn fixture_manifest() -> GgufManifest {
        let raw = std::fs::read_to_string(fixture_path("gemma4_e4b_it_q4_k_m_gguf_metadata.json"))
            .expect("Gemma4 metadata fixture must be readable");
        let fixture: Gemma4Fixture =
            serde_json::from_str(&raw).expect("Gemma4 metadata fixture must parse");

        GgufManifest {
            version: fixture.gguf.version,
            metadata: fixture
                .gguf
                .metadata
                .into_iter()
                .map(|entry| GgufMetadataEntry {
                    key: entry.key,
                    value: match entry.value {
                        FixtureMetadataValue::U32 { value } => GgufMetadataValue::U32(value),
                        FixtureMetadataValue::F32 { value } => GgufMetadataValue::F32(value),
                        FixtureMetadataValue::String { value } => GgufMetadataValue::String(value),
                        FixtureMetadataValue::Array {
                            element_type,
                            len,
                            values,
                        } => {
                            let element_type = match element_type.as_str() {
                                "bool" => GgufMetadataType::Bool,
                                "string" => GgufMetadataType::String,
                                other => panic!(
                                    "unexpected metadata array element type in fixture: {other}"
                                ),
                            };
                            match (element_type, values) {
                                (GgufMetadataType::Bool, Some(values)) => {
                                    assert_eq!(values.len() as u64, len);
                                    GgufMetadataValue::BoolArray(values)
                                }
                                (element_type, None) => {
                                    GgufMetadataValue::Array { element_type, len }
                                }
                                (element_type, Some(_)) => {
                                    panic!(
                                        "fixture values are only supported for bool arrays, got {element_type:?}"
                                    )
                                }
                            }
                        }
                    },
                })
                .collect(),
            tensors: fixture
                .gguf
                .tensors
                .into_iter()
                .map(|tensor| GgufTensorEntry {
                    name: tensor.name,
                    shape: tensor.shape,
                    tensor_type: match tensor.tensor_type.as_str() {
                        "bf16" => GgmlTensorType::BF16,
                        "q4_k" => GgmlTensorType::Q4K,
                        "q5_k" => GgmlTensorType::Q5K,
                        "q6_k" => GgmlTensorType::Q6K,
                        "f32" => GgmlTensorType::F32,
                        other => panic!("unexpected tensor type in fixture: {other}"),
                    },
                    offset: 0,
                    file_offset: 0,
                    byte_len: None,
                })
                .collect(),
            alignment: 32,
            data_start: 0,
            file_len: 0,
        }
    }

    fn fixture_config() -> Gemma4Config {
        Gemma4Config::try_from(&fixture_manifest()).expect("Gemma4 GGUF fixture must convert")
    }

    fn tiny_config() -> Gemma4Config {
        Gemma4Config {
            context_length: 16,
            block_count: 1,
            embedding_length: 16,
            embedding_length_per_layer_input: 16,
            feed_forward_length: 16,
            attention_head_count: 2,
            attention_head_count_kv: 1,
            attention_key_length: 16,
            attention_value_length: 16,
            attention_key_length_swa: 16,
            attention_value_length_swa: 16,
            rope_dimension_count: 16,
            rope_dimension_count_swa: 16,
            rope_freq_base: 1_000_000.0,
            rope_freq_base_swa: 10_000.0,
            rms_norm_eps: 1e-6,
            attention_sliding_window: Some(4),
            attention_shared_kv_layers: Some(1),
            attention_sliding_window_pattern: Some(vec![true]),
            final_logit_softcap: Some(30.0),
            tokenizer_model: Some("gemma4".to_string()),
            tokenizer_token_count: 16,
            quantization: Gemma4Quantization::Q4KM,
            has_quantized_tensors: true,
            tensor_count: 23,
            multimodal: true,
        }
    }

    #[test]
    fn only_validated_quantizations_run_on_the_gpu() {
        assert!(ensure_gpu_validated(&Gemma4Quantization::Q4KM).is_ok());
        assert!(ensure_gpu_validated(&Gemma4Quantization::Q8_0).is_ok());
        for refused in [
            Gemma4Quantization::Unquantized,
            Gemma4Quantization::FileType(17),
        ] {
            let err = ensure_gpu_validated(&refused).unwrap_err().to_string();
            assert!(err.contains(&refused.label()), "{err}");
        }
    }

    fn row_valid_tiny_gguf_config() -> Gemma4Config {
        let mut config = tiny_config();
        config.embedding_length = 256;
        config.embedding_length_per_layer_input = 256;
        config.feed_forward_length = 256;
        config.attention_head_count = 4;
        config.attention_head_count_kv = 1;
        config.attention_key_length = 64;
        config.attention_value_length = 64;
        config.attention_key_length_swa = 64;
        config.attention_value_length_swa = 64;
        config.rope_dimension_count = 64;
        config.rope_dimension_count_swa = 64;
        config
    }

    fn tiny_text_config() -> Gemma4Config {
        Gemma4Config {
            context_length: 16,
            block_count: 1,
            embedding_length: 4,
            embedding_length_per_layer_input: 4,
            feed_forward_length: 8,
            attention_head_count: 2,
            attention_head_count_kv: 1,
            attention_key_length: 2,
            attention_value_length: 2,
            attention_key_length_swa: 2,
            attention_value_length_swa: 2,
            rope_dimension_count: 2,
            rope_dimension_count_swa: 2,
            rope_freq_base: 10_000.0,
            rope_freq_base_swa: 10_000.0,
            rms_norm_eps: 1e-6,
            attention_sliding_window: None,
            attention_shared_kv_layers: None,
            attention_sliding_window_pattern: None,
            final_logit_softcap: None,
            tokenizer_model: Some("gemma4".to_string()),
            tokenizer_token_count: 8,
            quantization: Gemma4Quantization::Unquantized,
            has_quantized_tensors: false,
            tensor_count: 23,
            multimodal: false,
        }
    }

    fn tiny_real_shaped_text_config() -> Gemma4Config {
        Gemma4Config {
            context_length: 16,
            block_count: 6,
            embedding_length: 16,
            embedding_length_per_layer_input: 16,
            feed_forward_length: 16,
            attention_head_count: 4,
            attention_head_count_kv: 2,
            attention_key_length: 16,
            attention_value_length: 16,
            attention_key_length_swa: 8,
            attention_value_length_swa: 8,
            rope_dimension_count: 16,
            rope_dimension_count_swa: 8,
            rope_freq_base: 1_000_000.0,
            rope_freq_base_swa: 10_000.0,
            rms_norm_eps: 1e-6,
            attention_sliding_window: Some(4),
            attention_shared_kv_layers: Some(2),
            attention_sliding_window_pattern: Some(vec![true, true, true, false, true, false]),
            final_logit_softcap: Some(30.0),
            tokenizer_model: Some("gemma4".to_string()),
            tokenizer_token_count: 16,
            quantization: Gemma4Quantization::Q4KM,
            has_quantized_tensors: true,
            tensor_count: 108,
            multimodal: true,
        }
    }

    fn row_valid_tiny_real_shaped_gguf_config() -> Gemma4Config {
        let mut config = tiny_real_shaped_text_config();
        config.embedding_length = 256;
        config.embedding_length_per_layer_input = 256;
        config.feed_forward_length = 256;
        config.attention_head_count = 4;
        config.attention_head_count_kv = 2;
        config.attention_key_length = 128;
        config.attention_value_length = 128;
        config.attention_key_length_swa = 64;
        config.attention_value_length_swa = 64;
        config.rope_dimension_count = 128;
        config.rope_dimension_count_swa = 64;
        config
    }

    fn tiny_mixed_attention_text_config() -> Gemma4Config {
        Gemma4Config {
            context_length: 16,
            block_count: 6,
            embedding_length: 8,
            embedding_length_per_layer_input: 8,
            feed_forward_length: 16,
            attention_head_count: 4,
            attention_head_count_kv: 2,
            attention_key_length: 4,
            attention_value_length: 4,
            attention_key_length_swa: 2,
            attention_value_length_swa: 2,
            rope_dimension_count: 4,
            rope_dimension_count_swa: 2,
            rope_freq_base: 1_000_000.0,
            rope_freq_base_swa: 10_000.0,
            rms_norm_eps: 1e-6,
            attention_sliding_window: None,
            attention_shared_kv_layers: None,
            attention_sliding_window_pattern: None,
            final_logit_softcap: None,
            tokenizer_model: Some("gemma4".to_string()),
            tokenizer_token_count: 12,
            quantization: Gemma4Quantization::Unquantized,
            has_quantized_tensors: false,
            tensor_count: 108,
            multimodal: false,
        }
    }

    fn complete_inventory_manifest(config: &Gemma4Config) -> GgufManifest {
        let mut manifest = fixture_manifest();
        manifest.tensors = required_gemma4_tensor_specs(config)
            .into_iter()
            .enumerate()
            .map(|(index, spec)| GgufTensorEntry {
                name: spec.name,
                shape: spec.shape,
                tensor_type: tensor_type_for_spec(spec.kind, index),
                offset: 0,
                file_offset: 0,
                byte_len: None,
            })
            .collect();
        manifest
    }

    fn tensor_type_for_spec(kind: Gemma4TensorKind, index: usize) -> GgmlTensorType {
        match kind {
            Gemma4TensorKind::F32 => GgmlTensorType::F32,
            Gemma4TensorKind::BF16 => GgmlTensorType::BF16,
            Gemma4TensorKind::Projection => match index % 3 {
                0 => GgmlTensorType::Q4K,
                1 => GgmlTensorType::Q5K,
                _ => GgmlTensorType::Q6K,
            },
        }
    }

    fn complete_dense_loaded_tensors(config: &Gemma4Config) -> Vec<LoadedTensor> {
        required_gemma4_tensor_specs(config)
            .into_iter()
            .filter(|spec| spec.kind.is_dense())
            .map(|spec| loaded_tensor_for_dense_spec(&spec))
            .collect()
    }

    fn complete_dequantized_loaded_tensors(config: &Gemma4Config) -> Vec<LoadedTensor> {
        required_gemma4_tensor_specs(config)
            .into_iter()
            .map(|spec| loaded_tensor_for_dequantized_spec(&spec))
            .collect()
    }

    fn complete_text_loaded_tensors(config: &Gemma4Config) -> Vec<LoadedTensor> {
        let h = config.embedding_length;
        let vocab = config.tokenizer_token_count;
        let f = config.feed_forward_length;
        let epl = config.embedding_length_per_layer_input;
        let per_layer_width = config.block_count * epl;
        let mut tensors = vec![
            text_loaded_tensor("token_embd.weight", &[h, vocab], 0.01),
            text_loaded_tensor(
                "per_layer_token_embd.weight",
                &[per_layer_width, vocab],
                0.015,
            ),
            text_loaded_tensor_with_dtype(
                "per_layer_model_proj.weight",
                &[h, per_layer_width],
                0.025,
                SupportedDtype::BF16,
            ),
            text_loaded_tensor("per_layer_proj_norm.weight", &[epl], 1.0),
            text_loaded_tensor("rope_freqs.weight", &[config.rope_dimension_count / 2], 1.0),
            text_loaded_tensor("output_norm.weight", &[h], 1.0),
        ];
        for layer in 0..config.block_count {
            let prefix = format!("blk.{layer}");
            let name = |suffix: &str| format!("{prefix}.{suffix}");
            let attention = gemma4_layer_attention_dims(config, layer, None).unwrap();
            tensors.extend([
                text_loaded_tensor(&name("attn_norm.weight"), &[h], 1.0),
                text_loaded_tensor(&name("attn_q.weight"), &[h, attention.q_width], 0.02),
                text_loaded_tensor(&name("attn_k.weight"), &[h, attention.k_width], 0.03),
                text_loaded_tensor(&name("attn_v.weight"), &[h, attention.v_width], 0.04),
                text_loaded_tensor(&name("attn_output.weight"), &[attention.q_width, h], 0.05),
                text_loaded_tensor(&name("attn_q_norm.weight"), &[attention.key_length], 1.0),
                text_loaded_tensor(&name("attn_k_norm.weight"), &[attention.key_length], 1.0),
                text_loaded_tensor(&name("ffn_norm.weight"), &[h], 1.0),
                text_loaded_tensor(&name("ffn_gate.weight"), &[h, f], 0.06),
                text_loaded_tensor(&name("ffn_up.weight"), &[h, f], 0.07),
                text_loaded_tensor(&name("ffn_down.weight"), &[f, h], 0.08),
                text_loaded_tensor(&name("post_attention_norm.weight"), &[h], 1.0),
                text_loaded_tensor(&name("post_ffw_norm.weight"), &[h], 1.0),
                text_loaded_tensor(&name("inp_gate.weight"), &[h, epl], 0.09),
                text_loaded_tensor(&name("proj.weight"), &[epl, h], 0.10),
                text_loaded_tensor(&name("post_norm.weight"), &[h], 1.0),
                text_loaded_tensor(&name("layer_output_scale.weight"), &[1], 1.0),
            ]);
        }
        tensors
    }

    fn fill_text_tensor(tensors: &mut [LoadedTensor], name: &str, value: f32) {
        let tensor = tensors
            .iter_mut()
            .find(|tensor| tensor.name == name)
            .unwrap_or_else(|| panic!("expected test tensor `{name}` to exist"));
        tensor.values.fill(value);
    }

    fn poison_text_tensor(tensors: &mut [LoadedTensor], name: &str) {
        let tensor = tensors
            .iter_mut()
            .find(|tensor| tensor.name == name)
            .unwrap_or_else(|| panic!("expected test tensor `{name}` to exist"));
        tensor.values.fill(f32::NAN);
    }

    fn loaded_tensor_for_dense_spec(spec: &Gemma4TensorSpec) -> LoadedTensor {
        let len = checked_shape_len(&spec.name, &spec.shape, None).unwrap();
        LoadedTensor {
            name: spec.name.clone(),
            shape: spec.shape.clone(),
            dtype: match spec.kind {
                Gemma4TensorKind::F32 => SupportedDtype::F32,
                Gemma4TensorKind::BF16 => SupportedDtype::BF16,
                Gemma4TensorKind::Projection => panic!("dense helper received quantized spec"),
            },
            values: vec![1.0; len],
        }
    }

    fn text_loaded_tensor(name: &str, shape: &[usize], scale: f32) -> LoadedTensor {
        text_loaded_tensor_with_dtype(name, shape, scale, SupportedDtype::F32)
    }

    fn text_loaded_tensor_with_dtype(
        name: &str,
        shape: &[usize],
        scale: f32,
        dtype: SupportedDtype,
    ) -> LoadedTensor {
        let len = checked_shape_len(name, shape, None).unwrap();
        LoadedTensor {
            name: name.to_string(),
            shape: shape.to_vec(),
            dtype,
            values: (0..len)
                .map(|idx| as_stored(dtype, scale + idx as f32 * 0.01))
                .collect(),
        }
    }

    /// A value as a tensor of `dtype` can hold it: a BF16 tensor dequantizes
    /// only to BF16-exact values.
    fn as_stored(dtype: SupportedDtype, value: f32) -> f32 {
        match dtype {
            SupportedDtype::BF16 => {
                f32::from_bits(u32::from(ocelotl_kernels::bf16::round_to_bf16(value)) << 16)
            }
            _ => value,
        }
    }

    fn loaded_tensor_for_dequantized_spec(spec: &Gemma4TensorSpec) -> LoadedTensor {
        let len = checked_shape_len(&spec.name, &spec.shape, None).unwrap();
        LoadedTensor {
            name: spec.name.clone(),
            shape: spec.shape.clone(),
            dtype: match spec.kind {
                Gemma4TensorKind::F32 | Gemma4TensorKind::Projection => SupportedDtype::F32,
                Gemma4TensorKind::BF16 => SupportedDtype::BF16,
            },
            values: vec![
                match spec.kind {
                    Gemma4TensorKind::Projection => 0.0,
                    _ => 1.0,
                };
                len
            ],
        }
    }

    fn tmp_path(name: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "ocelotl_gemma4_{}_{}.gguf",
            std::process::id(),
            name
        ));
        path
    }

    fn write_u32(out: &mut Vec<u8>, value: u32) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn write_u64(out: &mut Vec<u8>, value: u64) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn write_f32(out: &mut Vec<u8>, value: f32) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn write_string(out: &mut Vec<u8>, value: &str) {
        write_u64(out, value.len() as u64);
        out.extend_from_slice(value.as_bytes());
    }

    fn write_string_metadata(out: &mut Vec<u8>, key: &str, value: &str) {
        write_string(out, key);
        write_u32(out, 8);
        write_string(out, value);
    }

    fn write_u32_metadata(out: &mut Vec<u8>, key: &str, value: u32) {
        write_string(out, key);
        write_u32(out, 4);
        write_u32(out, value);
    }

    fn write_f32_metadata(out: &mut Vec<u8>, key: &str, value: f32) {
        write_string(out, key);
        write_u32(out, 6);
        write_f32(out, value);
    }

    fn write_bool_array_metadata(out: &mut Vec<u8>, key: &str, values: &[bool]) {
        write_string(out, key);
        write_u32(out, 9);
        write_u32(out, 7);
        write_u64(out, values.len() as u64);
        for value in values {
            out.push(u8::from(*value));
        }
    }

    fn write_string_array_metadata(out: &mut Vec<u8>, key: &str, len: usize) {
        write_string(out, key);
        write_u32(out, 9);
        write_u32(out, 8);
        write_u64(out, len as u64);
        for token in 0..len {
            write_string(out, &format!("<tok{token}>"));
        }
    }

    fn align_len(len: usize) -> usize {
        len.next_multiple_of(32)
    }

    fn k_quant_block_bytes(raw_type: u32) -> usize {
        match raw_type {
            12 => 144,
            13 => 176,
            14 => 210,
            other => panic!("unsupported K-quant fixture raw type {other}"),
        }
    }

    fn q6_single_weight_block() -> Vec<u8> {
        let mut block = vec![0_u8; 210];
        block[0] = 0x01;
        block[128] = 0x02;
        block[192] = 1;
        block[208..210].copy_from_slice(&0x3c00_u16.to_le_bytes());
        block
    }

    fn q5_single_weight_block() -> Vec<u8> {
        let mut block = vec![0_u8; 176];
        block[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        block[4] = 1;
        block[48] = 0x01;
        block
    }

    fn varied_payload_with_raw_type(spec: &Gemma4TensorSpec, raw_type: u32) -> Vec<u8> {
        if spec.kind != Gemma4TensorKind::Projection {
            return dense_payload_with_raw_type(spec, raw_type);
        }
        let len = checked_shape_len(&spec.name, &spec.shape, None).unwrap();
        let mut state = spec.name.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        if raw_type == 0 {
            return (0..len)
                .flat_map(|_| (((next() % 2001) as f32 - 1000.0) * 1.0e-4).to_le_bytes())
                .collect();
        }
        let scale = 0x1c00_u16.to_le_bytes(); // f16 2^-8
        if raw_type == 8 {
            // Q8_0: per 32 values, an f16 scale then 32 int8 quants.
            let mut out = Vec::with_capacity((len / 32) * 34);
            for _ in 0..len / 32 {
                out.extend_from_slice(&scale);
                out.extend((0..32).map(|_| next() as u8));
            }
            return out;
        }
        let block_bytes = k_quant_block_bytes(raw_type);
        let mut out = Vec::with_capacity((len / 256) * block_bytes);
        for _ in 0..len / 256 {
            let mut block: Vec<u8> = (0..block_bytes).map(|_| next() as u8).collect();
            match raw_type {
                12 | 13 => {
                    block[0..2].copy_from_slice(&scale);
                    block[2..4].copy_from_slice(&scale);
                }
                14 => block[208..210].copy_from_slice(&scale),
                other => panic!("unsupported K-quant fixture raw type {other}"),
            }
            out.extend(block);
        }
        out
    }

    fn dense_payload_with_raw_type(spec: &Gemma4TensorSpec, raw_type: u32) -> Vec<u8> {
        let len = checked_shape_len(&spec.name, &spec.shape, None).unwrap();
        match spec.kind {
            Gemma4TensorKind::F32 => (0..len).flat_map(|_| 1.0f32.to_le_bytes()).collect(),
            Gemma4TensorKind::BF16 => (0..len).flat_map(|_| 0x3f80u16.to_le_bytes()).collect(),
            Gemma4TensorKind::Projection => {
                if raw_type == 0 {
                    return vec![0; len * std::mem::size_of::<f32>()];
                }
                if raw_type == 8 {
                    return vec![0; (len / 32) * 34];
                }
                assert_eq!(
                    len % 256,
                    0,
                    "tiny Gemma4 GGUF fixture K-quant tensor `{}` must use whole K-quant blocks",
                    spec.name
                );
                vec![0; (len / 256) * k_quant_block_bytes(raw_type)]
            }
        }
    }

    fn write_tiny_gemma4_gguf(path: &Path, config: &Gemma4Config) {
        write_tiny_gemma4_gguf_with_attention_raw_type(path, config, 12)
    }

    fn write_tiny_gemma4_gguf_with_attention_raw_type(
        path: &Path,
        config: &Gemma4Config,
        attention_raw_type: u32,
    ) {
        write_tiny_gemma4_gguf_with_attention_raw_types(
            path,
            config,
            attention_raw_type,
            attention_raw_type,
            attention_raw_type,
            attention_raw_type,
        )
    }

    fn write_tiny_gemma4_gguf_with_attention_raw_types(
        path: &Path,
        config: &Gemma4Config,
        attn_q_raw_type: u32,
        attn_k_raw_type: u32,
        attn_v_raw_type: u32,
        attn_o_raw_type: u32,
    ) {
        write_tiny_gemma4_gguf_payloads(
            path,
            config,
            [
                attn_q_raw_type,
                attn_k_raw_type,
                attn_v_raw_type,
                attn_o_raw_type,
            ],
            false,
        )
    }

    /// `varied`: projection and embedding payloads are deterministic
    /// non-zero bytes (finite block scales) that differ per tensor and per
    /// block, so a test comparing values can tell rows and tensors apart.
    /// Otherwise they are all zeros.
    fn write_tiny_gemma4_gguf_payloads(
        path: &Path,
        config: &Gemma4Config,
        attention_raw_types: [u32; 4],
        varied: bool,
    ) {
        write_tiny_gemma4_gguf_typed(path, config, attention_raw_types, 12, 15, varied)
    }

    /// Like `write_tiny_gemma4_gguf_payloads`, choosing the type of every
    /// other projection and the `general.file_type` (15 = Q4_K_M, 7 = Q8_0).
    fn write_tiny_gemma4_gguf_typed(
        path: &Path,
        config: &Gemma4Config,
        [
            attn_q_raw_type,
            attn_k_raw_type,
            attn_v_raw_type,
            attn_o_raw_type,
        ]: [u32; 4],
        other_projection_raw_type: u32,
        file_type: u32,
        varied: bool,
    ) {
        let specs = required_gemma4_tensor_specs(config);
        let raw_types: Vec<u32> = specs
            .iter()
            .map(|spec| match spec.kind {
                Gemma4TensorKind::F32 => 0,
                Gemma4TensorKind::BF16 => 30,
                Gemma4TensorKind::Projection if spec.name.ends_with(".attn_q.weight") => {
                    attn_q_raw_type
                }
                Gemma4TensorKind::Projection if spec.name.ends_with(".attn_k.weight") => {
                    attn_k_raw_type
                }
                Gemma4TensorKind::Projection if spec.name.ends_with(".attn_v.weight") => {
                    attn_v_raw_type
                }
                Gemma4TensorKind::Projection if spec.name.ends_with(".attn_output.weight") => {
                    attn_o_raw_type
                }
                Gemma4TensorKind::Projection => other_projection_raw_type,
            })
            .collect();
        let payloads: Vec<Vec<u8>> = specs
            .iter()
            .zip(raw_types.iter())
            .map(|(spec, raw_type)| {
                if varied {
                    varied_payload_with_raw_type(spec, *raw_type)
                } else {
                    dense_payload_with_raw_type(spec, *raw_type)
                }
            })
            .collect();
        let mut offsets = Vec::with_capacity(payloads.len());
        let mut next_offset = 0usize;
        for payload in &payloads {
            next_offset = align_len(next_offset);
            offsets.push(next_offset);
            next_offset += payload.len();
        }

        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        write_u32(&mut bytes, 3);
        write_u64(&mut bytes, specs.len() as u64);
        write_u64(&mut bytes, 24);

        write_string_metadata(&mut bytes, "general.architecture", "gemma4");
        write_u32_metadata(&mut bytes, "general.file_type", file_type);
        write_u32_metadata(&mut bytes, "gemma4.block_count", config.block_count as u32);
        write_u32_metadata(
            &mut bytes,
            "gemma4.context_length",
            config.context_length as u32,
        );
        write_u32_metadata(
            &mut bytes,
            "gemma4.embedding_length",
            config.embedding_length as u32,
        );
        write_u32_metadata(
            &mut bytes,
            "gemma4.embedding_length_per_layer_input",
            config.embedding_length_per_layer_input as u32,
        );
        write_u32_metadata(
            &mut bytes,
            "gemma4.feed_forward_length",
            config.feed_forward_length as u32,
        );
        write_u32_metadata(
            &mut bytes,
            "gemma4.attention.head_count",
            config.attention_head_count as u32,
        );
        write_u32_metadata(
            &mut bytes,
            "gemma4.attention.head_count_kv",
            config.attention_head_count_kv as u32,
        );
        write_u32_metadata(
            &mut bytes,
            "gemma4.attention.key_length",
            config.attention_key_length as u32,
        );
        write_u32_metadata(
            &mut bytes,
            "gemma4.attention.value_length",
            config.attention_value_length as u32,
        );
        write_u32_metadata(
            &mut bytes,
            "gemma4.attention.key_length_swa",
            config.attention_key_length_swa as u32,
        );
        write_u32_metadata(
            &mut bytes,
            "gemma4.attention.value_length_swa",
            config.attention_value_length_swa as u32,
        );
        write_u32_metadata(
            &mut bytes,
            "gemma4.rope.dimension_count",
            config.rope_dimension_count as u32,
        );
        write_u32_metadata(
            &mut bytes,
            "gemma4.rope.dimension_count_swa",
            config.rope_dimension_count_swa as u32,
        );
        write_f32_metadata(&mut bytes, "gemma4.rope.freq_base", config.rope_freq_base);
        write_f32_metadata(
            &mut bytes,
            "gemma4.rope.freq_base_swa",
            config.rope_freq_base_swa,
        );
        write_f32_metadata(
            &mut bytes,
            "gemma4.attention.layer_norm_rms_epsilon",
            config.rms_norm_eps,
        );
        write_u32_metadata(
            &mut bytes,
            "gemma4.attention.sliding_window",
            config.attention_sliding_window.unwrap() as u32,
        );
        write_u32_metadata(
            &mut bytes,
            "gemma4.attention.shared_kv_layers",
            config.attention_shared_kv_layers.unwrap() as u32,
        );
        write_bool_array_metadata(
            &mut bytes,
            "gemma4.attention.sliding_window_pattern",
            config.attention_sliding_window_pattern.as_deref().unwrap(),
        );
        write_f32_metadata(
            &mut bytes,
            "gemma4.final_logit_softcapping",
            config.final_logit_softcap.unwrap(),
        );
        write_string_metadata(&mut bytes, "tokenizer.ggml.model", "gemma4");
        write_string_array_metadata(
            &mut bytes,
            "tokenizer.ggml.tokens",
            config.tokenizer_token_count,
        );

        for ((spec, offset), raw_type) in specs.iter().zip(offsets.iter()).zip(raw_types.iter()) {
            write_string(&mut bytes, &spec.name);
            write_u32(&mut bytes, spec.shape.len() as u32);
            for dim in &spec.shape {
                write_u64(&mut bytes, *dim as u64);
            }
            write_u32(&mut bytes, *raw_type);
            write_u64(&mut bytes, *offset as u64);
        }

        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        let data_start = bytes.len();
        bytes.resize(data_start + next_offset, 0);
        for (offset, payload) in offsets.iter().zip(payloads.iter()) {
            let start = data_start + offset;
            bytes[start..start + payload.len()].copy_from_slice(payload);
        }

        std::fs::write(path, bytes).expect("write tiny Gemma4 GGUF fixture");
    }

    #[test]
    fn try_from_gguf_manifest_accepts_gemma4_fixture_and_preserves_features() {
        let manifest = fixture_manifest();

        let cfg = Gemma4Config::try_from(&manifest).expect("Gemma4 GGUF fixture must convert");

        assert_eq!(cfg.context_length, 131_072);
        assert_eq!(cfg.block_count, 42);
        assert_eq!(cfg.embedding_length, 2_560);
        assert_eq!(cfg.embedding_length_per_layer_input, 256);
        assert_eq!(cfg.feed_forward_length, 10_240);
        assert_eq!(cfg.attention_head_count, 8);
        assert_eq!(cfg.attention_head_count_kv, 2);
        assert_eq!(cfg.attention_key_length, 512);
        assert_eq!(cfg.attention_value_length, 512);
        assert_eq!(cfg.attention_key_length_swa, 256);
        assert_eq!(cfg.attention_value_length_swa, 256);
        assert_eq!(cfg.rope_dimension_count, 512);
        assert_eq!(cfg.rope_dimension_count_swa, 256);
        assert_eq!(cfg.rope_freq_base, 1_000_000.0);
        assert_eq!(cfg.rope_freq_base_swa, 10_000.0);
        assert_eq!(cfg.attention_sliding_window, Some(512));
        assert_eq!(cfg.attention_shared_kv_layers, Some(18));
        let expected_pattern: Vec<bool> = (0..42).map(|layer| layer % 6 != 5).collect();
        assert_eq!(
            cfg.attention_sliding_window_pattern.as_ref(),
            Some(&expected_pattern)
        );
        assert_eq!(cfg.final_logit_softcap, Some(30.0));
        assert_eq!(cfg.tokenizer_model.as_deref(), Some("gemma4"));
        assert_eq!(cfg.tokenizer_token_count, 262_144);
        assert_eq!(cfg.quantization, Gemma4Quantization::Q4KM);
        assert!(cfg.has_quantized_tensors);
        assert_eq!(cfg.tensor_count, 2);
        assert!(cfg.multimodal);
    }

    #[test]
    fn required_gemma4_tensor_names_enumerates_selected_q4_k_m_inventory() {
        let cfg = fixture_config();

        let names = required_gemma4_tensor_names(&cfg);

        assert_eq!(names.len(), 720);
        assert_eq!(names[0], "token_embd.weight");
        assert_eq!(names[1], "output_norm.weight");
        assert_eq!(names[2], "rope_freqs.weight");
        assert_eq!(names[3], "per_layer_model_proj.weight");
        assert_eq!(names[4], "per_layer_proj_norm.weight");
        assert_eq!(names[5], "per_layer_token_embd.weight");
        assert_eq!(names[7], "blk.0.attn_q.weight");
        assert!(names.contains(&"blk.5.attn_q.weight".to_string()));
        assert!(names.contains(&"blk.41.proj.weight".to_string()));
        assert_eq!(names[719], "blk.41.post_norm.weight");
    }

    #[test]
    fn required_gemma4_tensor_specs_model_swa_and_global_attention_widths() {
        let cfg = fixture_config();
        let specs = required_gemma4_tensor_specs(&cfg);

        let swa_q = specs
            .iter()
            .find(|spec| spec.name == "blk.0.attn_q.weight")
            .unwrap();
        let global_q = specs
            .iter()
            .find(|spec| spec.name == "blk.5.attn_q.weight")
            .unwrap();
        let swa_k_norm = specs
            .iter()
            .find(|spec| spec.name == "blk.0.attn_k_norm.weight")
            .unwrap();
        let global_k_norm = specs
            .iter()
            .find(|spec| spec.name == "blk.5.attn_k_norm.weight")
            .unwrap();

        assert_eq!(swa_q.shape, vec![2_560, 2_048]);
        assert_eq!(global_q.shape, vec![2_560, 4_096]);
        assert_eq!(swa_k_norm.shape, vec![256]);
        assert_eq!(global_k_norm.shape, vec![512]);
    }

    #[test]
    fn validate_gemma4_tensor_inventory_accepts_complete_synthetic_header() {
        let cfg = fixture_config();
        let manifest = complete_inventory_manifest(&cfg);

        validate_gemma4_tensor_inventory(&manifest, &cfg, None)
            .expect("complete synthetic Gemma4 inventory must validate");

        assert_eq!(manifest.tensors.len(), 720);
    }

    #[test]
    fn validate_gemma4_tensor_inventory_rejects_missing_tensor_with_field_name() {
        let cfg = fixture_config();
        let mut manifest = complete_inventory_manifest(&cfg);
        manifest
            .tensors
            .retain(|tensor| tensor.name != "blk.0.attn_q.weight");

        let err = validate_gemma4_tensor_inventory(&manifest, &cfg, None)
            .expect_err("missing tensor must fail inventory validation");

        match err {
            OcelotlError::InvalidModel(invalid) => {
                assert_eq!(invalid.field.as_deref(), Some("blk.0.attn_q.weight"));
                assert!(invalid.message.contains("not found"));
            }
            other => panic!("expected InvalidModel for missing tensor, got {other:?}"),
        }
    }

    #[test]
    fn validate_gemma4_tensor_inventory_rejects_wrong_shape_with_field_name() {
        let cfg = fixture_config();
        let mut manifest = complete_inventory_manifest(&cfg);
        let tensor = manifest
            .tensors
            .iter_mut()
            .find(|tensor| tensor.name == "blk.5.attn_q.weight")
            .unwrap();
        tensor.shape = vec![
            cfg.embedding_length,
            cfg.attention_head_count * cfg.attention_key_length_swa,
        ];

        let err = validate_gemma4_tensor_inventory(&manifest, &cfg, None)
            .expect_err("wrong tensor shape must fail inventory validation");

        match err {
            OcelotlError::InvalidModel(invalid) => {
                assert_eq!(invalid.field.as_deref(), Some("blk.5.attn_q.weight"));
                assert!(invalid.message.contains("expected"));
            }
            other => panic!("expected InvalidModel for wrong tensor shape, got {other:?}"),
        }
    }

    #[test]
    fn validate_gemma4_tensor_inventory_accepts_dense_float_projections() {
        // Uploads differ in which projections they quantize: unsloth's Q4_K_M
        // keeps every per-layer `inp_gate` and `proj` in F32. A projection may
        // be K-quantized (native kernel) or dense float (exact f32 values).
        let cfg = fixture_config();
        for dense in [
            GgmlTensorType::F32,
            GgmlTensorType::F16,
            GgmlTensorType::BF16,
        ] {
            let mut manifest = complete_inventory_manifest(&cfg);
            for name in [
                "blk.0.inp_gate.weight",
                "blk.0.proj.weight",
                "blk.3.attn_q.weight",
                "blk.1.ffn_down.weight",
            ] {
                manifest
                    .tensors
                    .iter_mut()
                    .find(|tensor| tensor.name == name)
                    .unwrap()
                    .tensor_type = dense;
            }
            validate_gemma4_tensor_inventory(&manifest, &cfg, None)
                .unwrap_or_else(|err| panic!("{dense:?} projections must validate: {err:?}"));
        }
    }

    #[test]
    fn validate_gemma4_tensor_inventory_rejects_wrong_tensor_type_with_field_name() {
        let cfg = fixture_config();
        let mut manifest = complete_inventory_manifest(&cfg);
        let tensor = manifest
            .tensors
            .iter_mut()
            .find(|tensor| tensor.name == "token_embd.weight")
            .unwrap();
        // Q4_0 is not a type Gemma4 accepts for this tensor.
        tensor.tensor_type = GgmlTensorType::Q4_0;

        let err = validate_gemma4_tensor_inventory(&manifest, &cfg, None)
            .expect_err("wrong tensor type must fail inventory validation");

        match err {
            OcelotlError::InvalidModel(invalid) => {
                assert_eq!(invalid.field.as_deref(), Some("token_embd.weight"));
                assert!(
                    invalid
                        .message
                        .contains("expected one of Q4K, Q5K, Q6K, Q8_0, F32, F16, BF16"),
                    "{}",
                    invalid.message
                );
            }
            other => panic!("expected InvalidModel for wrong tensor type, got {other:?}"),
        }
    }

    #[test]
    fn validate_gemma4_tensors_rejects_quantized_without_dequant_policy() {
        let cfg = fixture_config();
        let manifest = complete_inventory_manifest(&cfg);

        let err = validate_gemma4_tensors(&manifest, &cfg, None)
            .expect_err("Gemma4 quantized tensors must stay execution-rejected");

        match err {
            OcelotlError::Unsupported(unsupported) => {
                assert_eq!(unsupported.feature, "gemma4.quantized_tensors");
                assert_eq!(unsupported.requested.as_deref(), Some("q4_k_m"));
            }
            other => panic!("expected Unsupported for quantized tensors, got {other:?}"),
        }
    }

    #[test]
    fn required_gemma4_dense_tensor_names_enumerates_loadable_subset() {
        let cfg = fixture_config();

        let names = required_gemma4_dense_tensor_names(&cfg);

        assert_eq!(names.len(), 340);
        assert!(names.contains(&"output_norm.weight".to_string()));
        assert!(names.contains(&"per_layer_model_proj.weight".to_string()));
        assert!(names.contains(&"blk.0.attn_q_norm.weight".to_string()));
        assert!(names.contains(&"blk.41.post_norm.weight".to_string()));
        assert!(!names.contains(&"token_embd.weight".to_string()));
        assert!(!names.contains(&"blk.0.attn_q.weight".to_string()));
    }

    #[test]
    fn validate_gemma4_dense_tensors_accepts_complete_synthetic_values() {
        let cfg = tiny_config();
        let tensors = complete_dense_loaded_tensors(&cfg);

        validate_gemma4_dense_tensors(&cfg, &tensors, None)
            .expect("complete dense Gemma4 tensors must validate");
    }

    #[test]
    fn validate_gemma4_dequantized_tensors_accepts_complete_synthetic_values() {
        let cfg = tiny_config();
        let tensors = complete_dequantized_loaded_tensors(&cfg);

        validate_gemma4_dequantized_tensors(&cfg, &tensors, None)
            .expect("complete dequantized Gemma4 tensors must validate");
    }

    #[test]
    fn gemma4_text_weights_from_loaded_tensors_accepts_tiny_synthetic_subset() {
        let cfg = tiny_text_config();
        let tensors = complete_text_loaded_tensors(&cfg);
        let source_embedding = tensors
            .iter()
            .find(|tensor| tensor.name == "token_embd.weight")
            .unwrap()
            .values
            .clone();

        let weights = Gemma4TextWeights::from_loaded_tensors(&cfg, tensors)
            .expect("tiny Gemma4 text tensors must map into weights");

        assert_eq!(weights.layers.len(), cfg.block_count);
        assert_eq!(
            weights.token_embd.len(),
            cfg.tokenizer_token_count * cfg.embedding_length
        );
        assert_eq!(
            weights.lm_head_w.len(),
            cfg.embedding_length * cfg.tokenizer_token_count
        );
        assert_eq!(weights.rope_freqs.len(), cfg.rope_dimension_count / 2);
        assert_eq!(weights.token_embd, source_embedding);
        assert_eq!(
            weights.lm_head_w,
            gguf_matrix_to_ocelotl_weight(
                &source_embedding,
                cfg.embedding_length,
                cfg.tokenizer_token_count,
            )
        );
    }

    #[test]
    fn gemma4_text_weights_from_loaded_tensors_rejects_missing_tensor_with_field_name() {
        let cfg = tiny_text_config();
        let mut tensors = complete_text_loaded_tensors(&cfg);
        tensors.retain(|tensor| tensor.name != "blk.0.attn_q.weight");

        let err = Gemma4TextWeights::from_loaded_tensors(&cfg, tensors)
            .expect_err("missing Gemma4 text tensor must fail");

        match err {
            OcelotlError::InvalidModel(invalid) => {
                assert_eq!(invalid.field.as_deref(), Some("blk.0.attn_q.weight"));
                assert!(invalid.message.contains("missing"));
            }
            other => panic!("expected InvalidModel for missing text tensor, got {other:?}"),
        }
    }

    #[test]
    fn per_layer_projection_rounds_activations_to_bf16_as_ggml_does() {
        // llama.cpp multiplies the BF16 per_layer_model_proj by activations it
        // first rounds to BF16; the traced per_layer_proj must be exactly that
        // product (scaled, then RMS-normed), not the f32-activation product.
        let cfg = tiny_text_config();
        let weights =
            Gemma4TextWeights::from_loaded_tensors(&cfg, complete_text_loaded_tensors(&cfg))
                .expect("tiny Gemma4 text tensors must map into weights");
        let model = Gemma4TextModel::with_kernel_backend(
            cfg.clone(),
            weights.clone(),
            default_kernel_backend(),
        )
        .expect("tiny model");
        let tokens = [TokenId(1), TokenId(2), TokenId(3)];
        let trace = model.prefill_with_trace(&tokens).expect("traced prefill");
        let x = &trace.named_tensors["inp_scaled"];
        let traced = &trace.named_tensors["per_layer_proj"];

        let (h, epl) = (cfg.embedding_length, cfg.embedding_length_per_layer_input);
        let width = cfg.block_count * epl;
        let kernels = default_kernel_backend();
        let product = |activations| {
            let mut projected = vec![0.0_f32; tokens.len() * width];
            ocelotl_kernels::linear_bf16(
                x,
                tokens.len(),
                ocelotl_kernels::Bf16MatrixRef {
                    input_features: h,
                    output_features: width,
                    data: &weights.per_layer_model_proj_bf16,
                },
                activations,
                &mut projected,
            )
            .expect("linear_bf16");
            let scale = 1.0_f32 / (h as f32).sqrt();
            for v in &mut projected {
                *v *= scale;
            }
            let mut normed = vec![0.0_f32; projected.len()];
            kernels
                .rmsnorm(
                    &projected,
                    tokens.len() * cfg.block_count,
                    epl,
                    &weights.per_layer_proj_norm_w,
                    cfg.rms_norm_eps,
                    &mut normed,
                )
                .expect("rmsnorm");
            normed.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        let got: Vec<u32> = traced.iter().map(|v| v.to_bits()).collect();
        assert_ne!(
            product(ocelotl_kernels::Bf16Activations::F32),
            product(ocelotl_kernels::Bf16Activations::RoundedBf16),
            "test is blind: rounding the activations changes nothing here"
        );
        assert_eq!(
            got,
            product(ocelotl_kernels::Bf16Activations::RoundedBf16),
            "per_layer_proj is not the BF16-rounded-activation product"
        );
    }

    #[test]
    fn gemma4_text_prefill_scales_token_embeddings_before_first_block() {
        let cfg = tiny_text_config();
        let h = cfg.embedding_length;
        let weights =
            Gemma4TextWeights::from_loaded_tensors(&cfg, complete_text_loaded_tensors(&cfg))
                .expect("tiny Gemma4 text tensors must map into weights");
        let token = TokenId(2);
        let token_start = token.0 as usize * h;
        let expected: Vec<f32> = weights.token_embd[token_start..token_start + h]
            .iter()
            .map(|value| value * (h as f32).sqrt())
            .collect();
        let backend = std::sync::Arc::new(CaptureFirstRmsnormBackend::new());
        let model = Gemma4TextModel::with_kernel_backend(cfg, weights, backend.clone())
            .expect("capture-backed Gemma4 model must construct");

        let err = model
            .prefill(&[token])
            .expect_err("capture backend stops after the first RMSNorm input");

        match err {
            OcelotlError::Kernel(kernel) => {
                assert_eq!(kernel.backend, "capture-first-rmsnorm");
                assert!(kernel.message.contains("captured first projection input"));
            }
            other => panic!("expected capture backend Kernel error, got {other:?}"),
        }
        assert_eq!(
            backend
                .captured_input()
                .expect("first RMSNorm input must be captured"),
            expected
        );
    }

    #[test]
    fn gemma4_text_prefill_normalizes_v_and_uses_explicit_attention_scale() {
        let cfg = tiny_text_config();
        let h = cfg.embedding_length;
        let head_dim = cfg.attention_key_length;
        let q_out = cfg.attention_head_count * cfg.attention_key_length;
        let k_out = cfg.attention_head_count_kv * cfg.attention_key_length;
        let v_out = cfg.attention_head_count_kv * cfg.attention_value_length;
        let f = cfg.feed_forward_length;
        let epl = cfg.embedding_length_per_layer_input;
        let per_layer_width = cfg.block_count * epl;

        let mut token_embd = vec![0.0_f32; cfg.tokenizer_token_count * h];
        token_embd[0] = 1.0;
        let mut attn_v_w = vec![0.0_f32; h * v_out];
        attn_v_w[0] = 1.5;
        attn_v_w[1] = 2.0;
        let weights = Gemma4TextWeights {
            token_embd,
            layers: vec![Gemma4TextLayerWeights {
                attn_norm_w: vec![1.0; h],
                attn_q_w: vec![0.0; h * q_out],
                attn_k_w: vec![0.0; h * k_out],
                attn_v_w,
                attn_o_w: vec![0.0; q_out * h],
                attn_q_norm_w: vec![1.0; head_dim],
                attn_k_norm_w: vec![1.0; head_dim],
                ffn_norm_w: vec![1.0; h],
                ffn_gate_w: vec![0.0; h * f],
                ffn_up_w: vec![0.0; h * f],
                ffn_down_w: vec![0.0; f * h],
                attn_post_norm_w: vec![1.0; h],
                ffn_post_norm_w: vec![1.0; h],
                per_layer_inp_gate_w: vec![0.0; h * epl],
                per_layer_proj_w: vec![0.0; epl * h],
                per_layer_post_norm_w: vec![1.0; h],
                layer_output_scale: 1.0,
            }],
            per_layer_token_embd: vec![0.0; cfg.tokenizer_token_count * per_layer_width],
            per_layer_model_proj_bf16: vec![0; h * per_layer_width],
            per_layer_proj_norm_w: vec![1.0; epl],
            rope_freqs: vec![1.0; cfg.rope_dimension_count / 2],
            output_norm_w: vec![1.0; h],
            lm_head_w: vec![0.0; h * cfg.tokenizer_token_count],
            tie_word_embeddings: true,
        };
        let backend = std::sync::Arc::new(CaptureAttentionBackend::new());
        let model = Gemma4TextModel::with_kernel_backend(cfg.clone(), weights, backend.clone())
            .expect("capture-backed Gemma4 text model must construct");

        let err = model
            .prefill(&[TokenId(0)])
            .expect_err("capture backend stops at the first attention call");

        match err {
            OcelotlError::Kernel(kernel) => {
                assert_eq!(kernel.backend, "capture-attention");
                assert!(kernel.message.contains("captured attention input"));
            }
            other => panic!("expected capture backend Kernel error, got {other:?}"),
        }

        let mut scaled_embedding = vec![0.0_f32; h];
        scaled_embedding[0] = (h as f32).sqrt();
        let mut norm_hidden = vec![0.0_f32; h];
        ocelotl_kernels::rmsnorm::rmsnorm(
            &scaled_embedding,
            1,
            h,
            &vec![1.0; h],
            cfg.rms_norm_eps,
            &mut norm_hidden,
        )
        .expect("expected hidden RMSNorm must be well-formed");
        let raw_v = vec![norm_hidden[0] * 1.5, norm_hidden[0] * 2.0];
        let mut expected_v = vec![0.0_f32; v_out];
        ocelotl_kernels::rmsnorm::rmsnorm(
            &raw_v,
            1,
            head_dim,
            &vec![1.0; head_dim],
            cfg.rms_norm_eps,
            &mut expected_v,
        )
        .expect("expected V RMSNorm must be well-formed");

        let captured = backend
            .captured_attention()
            .expect("explicit-scale attention call must be captured");
        assert_eq!(captured.scale, GEMMA4_TEXT_ATTENTION_SCALE);
        assert!(!captured.windowed);
        for (idx, (got, want)) in captured.v.iter().zip(expected_v.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1.0e-6,
                "captured V mismatch at flat index {idx}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn prefill_logits_from_row_i_matches_a_prefill_ending_at_position_i() {
        let cfg = tiny_text_config();
        let mut tensors = complete_text_loaded_tensors(&cfg);
        // Distinct embeddings per token, so each position's logits differ and
        // a row taken from the wrong position cannot pass.
        let embd = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "token_embd.weight")
            .expect("token_embd.weight must exist");
        for (i, value) in embd.values.iter_mut().enumerate() {
            *value = 0.05 * ((i as f32) * 0.37).sin();
        }
        let weights = Gemma4TextWeights::from_loaded_tensors(&cfg, tensors)
            .expect("Gemma4 text tensors must map into weights");
        let model = Gemma4TextModel::new(cfg.clone(), weights).expect("model must construct");
        let tokens = [TokenId(1), TokenId(2), TokenId(3), TokenId(4)];
        let vocab = cfg.tokenizer_token_count;
        let first = 1;

        let rows = model
            .prefill_logits_from(&tokens, first)
            .expect("prefill_logits_from must execute");
        assert_eq!(rows.len(), (tokens.len() - first) * vocab);
        for (row, pos) in (first..tokens.len()).enumerate() {
            let expected = model
                .prefill(&tokens[..=pos])
                .expect("prefill must execute");
            let got = &rows[row * vocab..(row + 1) * vocab];
            let max_diff = got
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1.0e-5,
                "row {row} (position {pos}) differs by {max_diff}"
            );
        }
        let row0 = &rows[..vocab];
        let row1 = &rows[vocab..2 * vocab];
        assert!(
            row0.iter().zip(row1).any(|(a, b)| (a - b).abs() > 1.0e-4),
            "test is blind: rows for different positions must differ"
        );
        assert!(model.prefill_logits_from(&tokens, tokens.len()).is_err());
    }

    #[test]
    fn gemma4_text_prefill_uses_post_attention_and_ffn_norm_weights() {
        let cfg = tiny_text_config();
        let base_tensors = complete_text_loaded_tensors(&cfg);
        let mut changed_tensors = base_tensors.clone();
        fill_text_tensor(
            &mut changed_tensors,
            "blk.0.post_attention_norm.weight",
            1.5,
        );
        fill_text_tensor(&mut changed_tensors, "blk.0.post_ffw_norm.weight", 0.5);

        let base_weights = Gemma4TextWeights::from_loaded_tensors(&cfg, base_tensors)
            .expect("base Gemma4 text tensors must map into weights");
        let changed_weights = Gemma4TextWeights::from_loaded_tensors(&cfg, changed_tensors)
            .expect("changed Gemma4 text tensors must map into weights");

        let base_model = Gemma4TextModel::new(cfg.clone(), base_weights)
            .expect("base Gemma4 text model must construct");
        let changed_model = Gemma4TextModel::new(cfg, changed_weights)
            .expect("changed Gemma4 text model must construct");
        let base_logits = base_model
            .prefill(&[TokenId(1), TokenId(2), TokenId(3)])
            .expect("base Gemma4 text prefill must execute");
        let changed_logits = changed_model
            .prefill(&[TokenId(1), TokenId(2), TokenId(3)])
            .expect("changed Gemma4 text prefill must execute");

        assert!(
            base_logits
                .iter()
                .zip(changed_logits.iter())
                .any(|(base, changed)| (base - changed).abs() > 1.0e-4),
            "post attention/FFN norm weights must affect Gemma4 text logits"
        );
    }

    #[test]
    fn gemma4_text_prefill_uses_layer_output_scale_weight() {
        let mut cfg = tiny_text_config();
        cfg.block_count = 2;
        cfg.tensor_count = 40;
        let base_tensors = complete_text_loaded_tensors(&cfg);
        let mut changed_tensors = base_tensors.clone();
        fill_text_tensor(
            &mut changed_tensors,
            "blk.0.layer_output_scale.weight",
            0.25,
        );

        let base_weights = Gemma4TextWeights::from_loaded_tensors(&cfg, base_tensors)
            .expect("base Gemma4 text tensors must map into weights");
        let changed_weights = Gemma4TextWeights::from_loaded_tensors(&cfg, changed_tensors)
            .expect("changed Gemma4 text tensors must map into weights");

        let base_model = Gemma4TextModel::new(cfg.clone(), base_weights)
            .expect("base Gemma4 text model must construct");
        let changed_model = Gemma4TextModel::new(cfg, changed_weights)
            .expect("changed Gemma4 text model must construct");
        let base_logits = base_model
            .prefill(&[TokenId(1), TokenId(2), TokenId(3)])
            .expect("base Gemma4 text prefill must execute");
        let changed_logits = changed_model
            .prefill(&[TokenId(1), TokenId(2), TokenId(3)])
            .expect("changed Gemma4 text prefill must execute");

        assert!(
            base_logits
                .iter()
                .zip(changed_logits.iter())
                .any(|(base, changed)| (base - changed).abs() > 1.0e-4),
            "layer output scale weight must affect Gemma4 text logits"
        );
    }

    #[test]
    fn gemma4_text_prefill_uses_per_layer_embedding_block() {
        let mut cfg = tiny_text_config();
        cfg.block_count = 2;
        cfg.tensor_count = 40;
        let base_tensors = complete_text_loaded_tensors(&cfg);
        let mut changed_tensors = base_tensors.clone();
        fill_text_tensor(&mut changed_tensors, "blk.0.inp_gate.weight", 0.0);

        let base_weights = Gemma4TextWeights::from_loaded_tensors(&cfg, base_tensors)
            .expect("base Gemma4 text tensors must map into weights");
        let changed_weights = Gemma4TextWeights::from_loaded_tensors(&cfg, changed_tensors)
            .expect("changed Gemma4 text tensors must map into weights");

        let base_model = Gemma4TextModel::new(cfg.clone(), base_weights)
            .expect("base Gemma4 text model must construct");
        let changed_model = Gemma4TextModel::new(cfg, changed_weights)
            .expect("changed Gemma4 text model must construct");
        let base_logits = base_model
            .prefill(&[TokenId(1), TokenId(2), TokenId(3)])
            .expect("base Gemma4 text prefill must execute");
        let changed_logits = changed_model
            .prefill(&[TokenId(1), TokenId(2), TokenId(3)])
            .expect("changed Gemma4 text prefill must execute");

        assert!(
            base_logits
                .iter()
                .zip(changed_logits.iter())
                .any(|(base, changed)| (base - changed).abs() > 1.0e-4),
            "per-layer embedding block must affect Gemma4 text logits"
        );
    }

    #[test]
    fn gemma4_text_prefill_uses_rope_frequency_factors_for_global_attention() {
        let mut cfg = tiny_text_config();
        cfg.attention_sliding_window_pattern = Some(vec![false]);
        let mut tensors = complete_text_loaded_tensors(&cfg);
        fill_text_tensor(&mut tensors, "rope_freqs.weight", 2.0);

        let weights = Gemma4TextWeights::from_loaded_tensors(&cfg, tensors)
            .expect("changed Gemma4 text tensors must map into weights");
        let backend = std::sync::Arc::new(CaptureAttentionBackend::new());

        let model = Gemma4TextModel::with_kernel_backend(cfg, weights, backend.clone())
            .expect("changed Gemma4 text model must construct");

        let err = model
            .prefill(&[TokenId(1), TokenId(2), TokenId(3)])
            .expect_err("capture backend stops at the first attention call");

        match err {
            OcelotlError::Kernel(kernel) => {
                assert_eq!(kernel.backend, "capture-attention");
                assert!(kernel.message.contains("captured attention input"));
            }
            other => panic!("expected capture backend Kernel error, got {other:?}"),
        }
        let rope_calls = backend.captured_rope_calls();
        assert_eq!(rope_calls.plain, 0);
        assert_eq!(rope_calls.factored, 6);
        assert_eq!(rope_calls.first_factors, Some(vec![2.0]));
        assert_eq!(
            rope_calls.ggml_x86, 6,
            "every RoPE uses llama.cpp's arithmetic"
        );
    }

    #[test]
    fn gemma4_text_prefill_ignores_rope_frequency_factors_for_swa_attention() {
        let mut cfg = tiny_text_config();
        cfg.attention_sliding_window = Some(4);
        cfg.attention_sliding_window_pattern = Some(vec![true]);
        let mut tensors = complete_text_loaded_tensors(&cfg);
        fill_text_tensor(&mut tensors, "rope_freqs.weight", 2.0);

        let weights = Gemma4TextWeights::from_loaded_tensors(&cfg, tensors)
            .expect("changed Gemma4 text tensors must map into weights");
        let backend = std::sync::Arc::new(CaptureAttentionBackend::new());

        let model = Gemma4TextModel::with_kernel_backend(cfg, weights, backend.clone())
            .expect("changed Gemma4 text model must construct");

        let err = model
            .prefill(&[TokenId(1), TokenId(2), TokenId(3)])
            .expect_err("capture backend stops at the first attention call");

        match err {
            OcelotlError::Kernel(kernel) => {
                assert_eq!(kernel.backend, "capture-attention");
                assert!(kernel.message.contains("captured attention input"));
            }
            other => panic!("expected capture backend Kernel error, got {other:?}"),
        }
        let rope_calls = backend.captured_rope_calls();
        assert_eq!(rope_calls.plain, 6);
        assert_eq!(rope_calls.factored, 0);
        assert_eq!(rope_calls.first_factors, None);
        assert_eq!(
            rope_calls.ggml_x86, 6,
            "every RoPE uses llama.cpp's arithmetic"
        );
    }

    #[test]
    fn gemma4_text_weights_map_real_shaped_dequantized_subset_before_execution_support() {
        let cfg = row_valid_tiny_real_shaped_gguf_config();
        let path = tmp_path("real_shaped_text_weights");
        write_tiny_gemma4_gguf(&path, &cfg);

        let (loaded_cfg, tensors) = load_gemma4_dequantized_tensors_from_gguf(&path)
            .expect("tiny real-shaped Gemma4 GGUF dequantized tensors must load");

        let weights = Gemma4TextWeights::from_loaded_tensors(&loaded_cfg, tensors)
            .expect("real-shaped dequantized Gemma4 text tensors must map into weights");

        assert_eq!(weights.layers.len(), loaded_cfg.block_count);
        assert_eq!(
            weights.layers[0].attn_q_w.len(),
            loaded_cfg.embedding_length
                * loaded_cfg.attention_head_count
                * loaded_cfg.attention_key_length_swa
        );
        assert_eq!(
            weights.layers[5].attn_q_w.len(),
            loaded_cfg.embedding_length
                * loaded_cfg.attention_head_count
                * loaded_cfg.attention_key_length
        );

        let err = Gemma4TextModel::new(loaded_cfg, weights)
            .expect_err("real-shaped Gemma4 execution features must remain rejected");

        let _ = std::fs::remove_file(path);

        match err {
            OcelotlError::Unsupported(unsupported) => {
                assert_eq!(unsupported.feature, "gemma4.text_forward_features");
                let requested = unsupported.requested.unwrap();
                assert!(requested.contains("multimodal"));
            }
            other => panic!("expected Unsupported for real Gemma4 text forward, got {other:?}"),
        }
    }

    #[test]
    fn gemma4_text_prefill_accepts_dequantized_q4_k_m_origin_when_text_only() {
        let cfg = row_valid_tiny_real_shaped_gguf_config();
        let path = tmp_path("dequantized_q4_k_m_text_forward");
        write_tiny_gemma4_gguf(&path, &cfg);

        let (mut loaded_cfg, tensors) = load_gemma4_dequantized_tensors_from_gguf(&path)
            .expect("tiny real-shaped Gemma4 GGUF dequantized tensors must load");
        loaded_cfg.multimodal = false;
        let weights = Gemma4TextWeights::from_loaded_tensors(&loaded_cfg, tensors)
            .expect("dequantized Q4_K_M-origin Gemma4 tensors must map into text weights");
        let model = Gemma4TextModel::new(loaded_cfg.clone(), weights)
            .expect("text-only dequantized Q4_K_M-origin Gemma4 model must construct");
        let logits = model
            .prefill(&[TokenId(1), TokenId(2), TokenId(3)])
            .expect("text-only dequantized Q4_K_M-origin Gemma4 prefill must execute");

        let _ = std::fs::remove_file(path);

        assert_eq!(logits.len(), loaded_cfg.tokenizer_token_count);
        assert!(logits.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn load_gemma4_native_attention_projections_from_gguf_attaches_q5_q6_sidecars() {
        let cfg = row_valid_tiny_real_shaped_gguf_config();
        let path = tmp_path("native_q5_q6_attention");
        write_tiny_gemma4_gguf_with_attention_raw_types(&path, &cfg, 14, 13, 14, 13);

        let (loaded_cfg, _tensors) = load_gemma4_dequantized_tensors_from_gguf(&path)
            .expect("tiny Q5/Q6-attention Gemma4 GGUF tensors must load");
        let native = load_gemma4_native_attention_projections_from_gguf(&path, &loaded_cfg)
            .expect("native attention sidecars must load");

        let _ = std::fs::remove_file(path);

        assert_eq!(native.attn_q.len(), loaded_cfg.block_count);
        assert_eq!(native.attn_k.len(), loaded_cfg.block_count);
        assert_eq!(native.attn_v.len(), loaded_cfg.block_count);
        let projection = native.attn_q[0]
            .as_ref()
            .expect("Q6_K attn_q tensor must attach a native sidecar");
        assert_eq!(projection.kind, Gemma4NativeProjectionKind::Q6K);
        assert_eq!(projection.input_features, loaded_cfg.embedding_length);
        assert_eq!(
            projection.output_features,
            loaded_cfg.attention_head_count * loaded_cfg.attention_key_length_swa
        );
        assert_eq!(
            projection.data.len(),
            projection.output_features * (projection.input_features / 256) * 210
        );
        let projection = native.attn_k[0]
            .as_ref()
            .expect("Q5_K attn_k tensor must attach a native sidecar");
        assert_eq!(projection.kind, Gemma4NativeProjectionKind::Q5K);
        assert_eq!(
            projection.data.len(),
            projection.output_features * (projection.input_features / 256) * 176
        );
        assert!(
            native.attn_v[0].is_some(),
            "Q6_K attn_v tensor must attach a native sidecar"
        );
        let projection = native.attn_o[0]
            .as_ref()
            .expect("Q5_K attn_output tensor must attach a native sidecar");
        assert_eq!(projection.kind, Gemma4NativeProjectionKind::Q5K);
        assert_eq!(
            projection.data.len(),
            projection.output_features * (projection.input_features / 256) * 176
        );
    }

    #[test]
    fn load_gemma4_native_text_projections_from_gguf_attaches_all_text_sidecars() {
        let cfg = row_valid_tiny_real_shaped_gguf_config();
        let path = tmp_path("native_full_text");
        write_tiny_gemma4_gguf_with_attention_raw_types(&path, &cfg, 14, 13, 14, 13);

        let native = load_gemma4_native_text_projections_from_gguf(&path, &cfg)
            .expect("native text sidecars must load");

        let _ = std::fs::remove_file(path);

        assert_eq!(native.attention.attn_q.len(), cfg.block_count);
        assert_eq!(native.ffn_gate.len(), cfg.block_count);
        assert_eq!(native.ffn_up.len(), cfg.block_count);
        assert_eq!(native.ffn_down.len(), cfg.block_count);
        assert_eq!(native.per_layer_inp_gate.len(), cfg.block_count);
        assert_eq!(native.per_layer_proj.len(), cfg.block_count);
        assert_eq!(
            native.attention.attn_q[0]
                .as_ref()
                .expect("attn_q sidecar")
                .kind,
            Gemma4NativeProjectionKind::Q6K
        );
        assert_eq!(
            native.attention.attn_k[0]
                .as_ref()
                .expect("attn_k sidecar")
                .kind,
            Gemma4NativeProjectionKind::Q5K
        );
        for projection in [
            &native.ffn_gate[0],
            &native.ffn_up[0],
            &native.ffn_down[0],
            &native.per_layer_inp_gate[0],
            &native.per_layer_proj[0],
            &native.lm_head,
        ] {
            assert_eq!(
                projection.as_ref().expect("Q4_K text sidecar").kind,
                Gemma4NativeProjectionKind::Q4K
            );
        }
    }

    #[test]
    fn threaded_cpu_backend_gives_bit_identical_prefill_logits() {
        // 48 tokens: past the 32-row threshold for threaded attention and the
        // MAC threshold for threaded K-quant linears, so both parallel paths
        // run. Logits for every position must match the serial backend bit
        // for bit: the threads split outputs, never a single reduction.
        let mut cfg = row_valid_tiny_real_shaped_gguf_config();
        cfg.multimodal = false;
        cfg.context_length = 64;
        let path = tmp_path("threaded_prefill");
        write_tiny_gemma4_gguf_payloads(&path, &cfg, [14, 0, 14, 0], true);
        let serial = load_gemma4_text_model_from_gguf(&path, cfg.clone(), default_kernel_backend())
            .expect("serial model must load");
        let threaded_backend: Arc<dyn KernelBackend> = Arc::new(
            ocelotl_kernels::CpuKernelBackend::with_mode_and_threads(
                ocelotl_kernels::CpuKernelMode::Scalar,
                8,
            )
            .expect("threaded backend"),
        );
        let threaded = load_gemma4_text_model_from_gguf(&path, cfg.clone(), threaded_backend)
            .expect("threaded model must load");
        let _ = std::fs::remove_file(path);

        let tokens: Vec<TokenId> = (0..48)
            .map(|i| TokenId(((i * 7 + 3) % cfg.tokenizer_token_count) as u32))
            .collect();
        let want = serial
            .prefill_logits_from(&tokens, 0)
            .expect("serial prefill");
        let got = threaded
            .prefill_logits_from(&tokens, 0)
            .expect("threaded prefill");
        assert_eq!(want.len(), got.len());
        let differing = want
            .iter()
            .zip(&got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(differing, 0, "{differing} of {} logits differ", want.len());
    }

    #[test]
    fn q8_0_gguf_projections_are_ggml_q8_0_products_of_the_stored_weights() {
        // Every projection and both embedding tables Q8_0, file type 7 (the
        // unsloth Q8_0 upload's layout). The lean model must hold no dense
        // copy of a Q8_0 projection, and every native projection must be the
        // ggml quantized-activation product (bit for bit) of the right
        // weights (within the error activation quantization can introduce).
        let mut cfg = row_valid_tiny_real_shaped_gguf_config();
        cfg.multimodal = false;
        cfg.quantization = Gemma4Quantization::Q8_0;
        let path = tmp_path("q8_0_native");
        write_tiny_gemma4_gguf_typed(&path, &cfg, [8, 8, 8, 8], 8, 7, true);
        let lean = load_gemma4_text_model_from_gguf(&path, cfg.clone(), default_kernel_backend())
            .expect("Q8_0 GGUF text model must load");
        let (_, all_tensors) =
            load_gemma4_dequantized_tensors_from_gguf(&path).expect("full dequantized load");
        let _ = std::fs::remove_file(path);
        let stored = |name: &str| -> &[f32] {
            &all_tensors
                .iter()
                .find(|t| t.name == name)
                .unwrap_or_else(|| panic!("{name} is in the file"))
                .values
        };

        for (layer, l) in lean.weights.layers.iter().enumerate() {
            for (name, w) in [("attn_q", &l.attn_q_w), ("ffn_down", &l.ffn_down_w)] {
                assert!(
                    w.is_empty(),
                    "layer {layer} {name} is native Q8_0: no dense copy"
                );
            }
        }
        assert!(lean.weights.lm_head_w.is_empty(), "lm_head runs natively");

        let native = &lean.native_text;
        let mut projections: Vec<(String, &Option<Gemma4NativeProjection>)> = Vec::new();
        for (suffix, family) in [
            ("attn_q.weight", &native.attention.attn_q),
            ("attn_k.weight", &native.attention.attn_k),
            ("attn_v.weight", &native.attention.attn_v),
            ("attn_output.weight", &native.attention.attn_o),
            ("ffn_gate.weight", &native.ffn_gate),
            ("ffn_up.weight", &native.ffn_up),
            ("ffn_down.weight", &native.ffn_down),
        ] {
            assert_eq!(family.len(), cfg.block_count, "{suffix}: one per layer");
            for (layer, p) in family.iter().enumerate() {
                projections.push((format!("blk.{layer}.{suffix}"), p));
            }
        }
        projections.push(("token_embd.weight".to_string(), &native.lm_head));

        for (name, projection) in &projections {
            let p = projection
                .as_ref()
                .unwrap_or_else(|| panic!("{name} is native"));
            assert_eq!(p.kind, Gemma4NativeProjectionKind::Q8_0, "{name}");
            let matrix = Q8_0MatrixRef {
                input_features: p.input_features,
                output_features: p.output_features,
                data: &p.data,
            };
            // The projection holds this tensor's weights, in its layout.
            let w = ocelotl_kernels::q8_0::dequantize(matrix);
            assert!(
                w == stored(name),
                "{name}: native weights differ from its GGUF tensor"
            );

            let rows = 3;
            let x: Vec<f32> = (0..rows * p.input_features)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013)
                .collect();
            let mut got = vec![f32::NAN; rows * p.output_features];
            p.project(lean.kernels.as_ref(), &x, rows, &mut got)
                .expect("native project");
            let mut ggml = vec![f32::NAN; got.len()];
            ocelotl_kernels::linear_q8_0(
                &x,
                rows,
                matrix,
                Q8_0Activations::QuantizedQ8_0,
                None,
                &mut ggml,
            )
            .expect("reference");
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&got),
                bits(&ggml),
                "{name}: not the ggml Q8_0 x Q8_0 product"
            );

            // Against the exact product with the dequantized weights. One
            // activation becomes d * q with d = amax/127 rounded to f16 and q
            // rounded from x * 127/amax, so it moves by at most
            // d * (1/2 + 127 * 2^-11); f32 summation adds a little more.
            for r in 0..rows {
                let xr = &x[r * p.input_features..(r + 1) * p.input_features];
                for o in 0..p.output_features {
                    let wo = &w[o * p.input_features..(o + 1) * p.input_features];
                    let (mut exact, mut bound, mut magnitude) = (0.0_f64, 0.0_f64, 0.0_f64);
                    for (xb, wb) in xr.chunks_exact(QK8_0).zip(wo.chunks_exact(QK8_0)) {
                        let amax = xb.iter().fold(0.0_f32, |m, v| m.max(v.abs())) as f64;
                        let step = amax / 127.0 * (0.5 + 127.0 / 2048.0);
                        for (a, b) in xb.iter().zip(wb) {
                            exact += f64::from(*a) * f64::from(*b);
                            bound += step * f64::from(b.abs());
                            magnitude += f64::from((a * b).abs());
                        }
                    }
                    let err = (f64::from(got[r * p.output_features + o]) - exact).abs();
                    assert!(
                        err <= bound + 1.0e-5 * magnitude,
                        "{name} row {r} out {o}: {err} from the dequantized product, bound {bound}"
                    );
                }
            }
        }
        assert_eq!(
            projections.len(),
            7 * cfg.block_count + 1,
            "every projection checked"
        );

        let tokens: Vec<TokenId> = (0..12)
            .map(|i| TokenId(((i * 5 + 1) % cfg.tokenizer_token_count) as u32))
            .collect();
        let logits = lean.prefill_logits_from(&tokens, 0).expect("lean prefill");
        assert!(logits.iter().all(|v| v.is_finite()), "lean logits finite");
    }

    #[test]
    fn gguf_text_model_holds_no_dense_copy_of_a_native_projection() {
        // Q and V stored Q6_K, K and O stored F32, every other projection and
        // both embedding tables Q4_K (the writer's default). Native
        // projections hold no dense F32 copy, the embedding tables stay
        // quantized rows, dense-only projections keep theirs, and the logits
        // are unchanged.
        let mut cfg = row_valid_tiny_real_shaped_gguf_config();
        cfg.multimodal = false;
        let path = tmp_path("no_dense_copy");
        write_tiny_gemma4_gguf_payloads(&path, &cfg, [14, 0, 14, 0], true);

        let lean = load_gemma4_text_model_from_gguf(&path, cfg.clone(), default_kernel_backend())
            .expect("GGUF text model must load without dense copies");

        let (_, all_tensors) =
            load_gemma4_dequantized_tensors_from_gguf(&path).expect("full dequantized load");
        let full_weights = Gemma4TextWeights::from_loaded_tensors(&cfg, all_tensors)
            .expect("full weights must build");
        let native = load_gemma4_native_text_projections_from_gguf(&path, &cfg)
            .expect("native sidecars must load");
        let full = Gemma4TextModel::with_kernel_backend_and_native_text_projections(
            cfg.clone(),
            full_weights,
            default_kernel_backend(),
            native,
        )
        .expect("full model must build");
        let _ = std::fs::remove_file(path);

        let w = &lean.weights;
        assert!(
            w.lm_head_w.is_empty(),
            "lm_head runs natively from token_embd"
        );
        assert!(
            w.token_embd.is_empty() && lean.native_text.token_embd_rows.is_some(),
            "token_embd is looked up from quantized rows"
        );
        assert!(
            w.per_layer_token_embd.is_empty()
                && lean.native_text.per_layer_token_embd_rows.is_some(),
            "per_layer_token_embd is looked up from quantized rows"
        );
        for (layer, l) in w.layers.iter().enumerate() {
            for (name, dense) in [
                ("attn_q", &l.attn_q_w),
                ("attn_v", &l.attn_v_w),
                ("ffn_gate", &l.ffn_gate_w),
                ("ffn_up", &l.ffn_up_w),
                ("ffn_down", &l.ffn_down_w),
                ("inp_gate", &l.per_layer_inp_gate_w),
                ("proj", &l.per_layer_proj_w),
            ] {
                assert!(
                    dense.is_empty(),
                    "layer {layer} {name} is native: no dense copy"
                );
            }
            assert!(
                !l.attn_k_w.is_empty(),
                "layer {layer} attn_k is F32: dense path"
            );
            assert!(
                !l.attn_o_w.is_empty(),
                "layer {layer} attn_o is F32: dense path"
            );
        }

        let tokens = [TokenId(1), TokenId(2), TokenId(3)];
        let mut lean_logits = Vec::new();
        let mut full_logits = Vec::new();
        for end in 1..=tokens.len() {
            lean_logits.extend(lean.prefill(&tokens[..end]).expect("lean prefill"));
            full_logits.extend(full.prefill(&tokens[..end]).expect("full prefill"));
        }
        let vocab = cfg.tokenizer_token_count;
        assert!(
            full_logits[..vocab] != full_logits[vocab..2 * vocab]
                && full_logits[..vocab].iter().any(|v| *v != full_logits[0]),
            "test is blind: positions and vocabulary entries must have different logits"
        );
        assert_eq!(
            lean_logits, full_logits,
            "dropping unused dense copies must not change any logit"
        );
    }

    #[test]
    fn weights_reject_a_dense_copy_of_a_native_projection() {
        let mut cfg = row_valid_tiny_real_shaped_gguf_config();
        cfg.multimodal = false;
        let path = tmp_path("dense_copy_rejected");
        write_tiny_gemma4_gguf_with_attention_raw_types(&path, &cfg, 14, 0, 14, 0);
        let (_, all_tensors) =
            load_gemma4_dequantized_tensors_from_gguf(&path).expect("full dequantized load");
        let native = load_gemma4_native_text_projections_from_gguf(&path, &cfg)
            .expect("native sidecars must load");
        let _ = std::fs::remove_file(path);

        let err = Gemma4TextWeights::from_loaded_tensors_with_native(&cfg, all_tensors, &native)
            .expect_err("a dense copy of a native projection is dead memory");
        assert!(
            err.to_string().contains("native kernel computes"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn native_loader_leaves_dense_float_projections_to_the_dense_path() {
        // Q and V stored Q6_K, K and O stored F32 (raw type 0), as some
        // uploads keep projections dense: the K-quant ones get native
        // sidecars, the F32 ones none, and nothing fails.
        let cfg = row_valid_tiny_real_shaped_gguf_config();
        let path = tmp_path("native_mixed_dense");
        write_tiny_gemma4_gguf_with_attention_raw_types(&path, &cfg, 14, 0, 14, 0);

        let native = load_gemma4_native_attention_projections_from_gguf(&path, &cfg)
            .expect("a dense float projection must not fail the native loader");

        let _ = std::fs::remove_file(path);

        for layer in 0..cfg.block_count {
            assert_eq!(
                native.attn_q[layer].as_ref().map(|p| &p.kind),
                Some(&Gemma4NativeProjectionKind::Q6K),
                "layer {layer} q"
            );
            assert_eq!(
                native.attn_v[layer].as_ref().map(|p| &p.kind),
                Some(&Gemma4NativeProjectionKind::Q6K),
                "layer {layer} v"
            );
            assert!(native.attn_k[layer].is_none(), "layer {layer} k is F32");
            assert!(native.attn_o[layer].is_none(), "layer {layer} o is F32");
        }
    }

    #[test]
    fn load_gemma4_native_attn_q_projections_reads_only_q_tensors() {
        let cfg = row_valid_tiny_real_shaped_gguf_config();
        let path = tmp_path("native_q_only");
        write_tiny_gemma4_gguf_with_attention_raw_types(&path, &cfg, 14, 0, 0, 0);

        let native_q = load_gemma4_native_attn_q_projections_from_gguf(&path, &cfg)
            .expect("Q-only native loader must not require K/V/O K-quant payloads");

        let _ = std::fs::remove_file(path);

        assert_eq!(native_q.len(), cfg.block_count);
        assert!(
            native_q
                .iter()
                .all(|projection| projection.as_ref().is_some_and(|p| {
                    p.kind == Gemma4NativeProjectionKind::Q6K
                        && p.input_features == cfg.embedding_length
                })),
            "every Q6_K attention-Q tensor must attach without loading dense K/V/O tensors"
        );
    }

    #[test]
    fn gemma4_text_prefill_uses_native_attention_projections_when_present() {
        let mut cfg = row_valid_tiny_gguf_config();
        cfg.multimodal = false;
        cfg.attention_shared_kv_layers = None;
        let tensors = complete_dequantized_loaded_tensors(&cfg);
        let mut weights = Gemma4TextWeights::from_loaded_tensors(&cfg, tensors)
            .expect("row-valid Gemma4 text tensors must map into weights");
        weights.layers[0].attn_q_w.fill(f32::NAN);
        weights.layers[0].attn_k_w.fill(f32::NAN);
        weights.layers[0].attn_v_w.fill(f32::NAN);
        weights.layers[0].attn_o_w.fill(f32::NAN);

        let attention = gemma4_layer_attention_dims(&cfg, 0, None)
            .expect("row-valid attention dims must compute");
        let raw_q6_projection = |output_features: usize| {
            let mut raw_q6 = Vec::with_capacity(output_features * 210);
            let block = q6_single_weight_block();
            for _ in 0..output_features {
                raw_q6.extend_from_slice(&block);
            }
            raw_q6
        };
        let raw_q5_projection = |output_features: usize| {
            let mut raw_q5 = Vec::with_capacity(output_features * 176);
            let block = q5_single_weight_block();
            for _ in 0..output_features {
                raw_q5.extend_from_slice(&block);
            }
            raw_q5
        };
        let mut native_attention = Gemma4NativeAttentionProjections {
            attn_q: vec![None; cfg.block_count],
            attn_k: vec![None; cfg.block_count],
            attn_v: vec![None; cfg.block_count],
            attn_o: vec![None; cfg.block_count],
        };
        native_attention.attn_q[0] = Some(Gemma4NativeProjection {
            kind: Gemma4NativeProjectionKind::Q6K,
            input_features: cfg.embedding_length,
            output_features: attention.q_width,
            data: raw_q6_projection(attention.q_width),
        });
        native_attention.attn_k[0] = Some(Gemma4NativeProjection {
            kind: Gemma4NativeProjectionKind::Q5K,
            input_features: cfg.embedding_length,
            output_features: attention.k_width,
            data: raw_q5_projection(attention.k_width),
        });
        native_attention.attn_v[0] = Some(Gemma4NativeProjection {
            kind: Gemma4NativeProjectionKind::Q6K,
            input_features: cfg.embedding_length,
            output_features: attention.v_width,
            data: raw_q6_projection(attention.v_width),
        });
        native_attention.attn_o[0] = Some(Gemma4NativeProjection {
            kind: Gemma4NativeProjectionKind::Q5K,
            input_features: attention.q_width,
            output_features: cfg.embedding_length,
            data: raw_q5_projection(cfg.embedding_length),
        });

        let model = Gemma4TextModel::with_kernel_backend_and_native_attention(
            cfg,
            weights,
            default_kernel_backend(),
            native_attention,
        )
        .expect("Gemma4 text model with native Q6 attention sidecars must construct");
        let trace = model
            .prefill_with_trace(&[TokenId(1), TokenId(2)])
            .expect("native-attn_q Gemma4 text prefill must execute");

        for name in ["Qcur-0", "Kcur-0", "Vcur-0", "attn_post_norm-0"] {
            let tensor = trace
                .named_tensors
                .get(name)
                .unwrap_or_else(|| panic!("trace must include {name}"));
            assert!(
                tensor.iter().all(|value| value.is_finite()),
                "native K-quant {name} projection must bypass poisoned dense attention matrices"
            );
        }
    }

    #[test]
    fn gemma4_text_prefill_uses_all_native_text_projections_when_present() {
        let mut cfg = row_valid_tiny_gguf_config();
        cfg.multimodal = false;
        cfg.attention_shared_kv_layers = None;
        let tensors = complete_dequantized_loaded_tensors(&cfg);
        let mut weights = Gemma4TextWeights::from_loaded_tensors(&cfg, tensors)
            .expect("row-valid Gemma4 text tensors must map into weights");
        let layer = &mut weights.layers[0];
        for dense in [
            &mut layer.attn_q_w,
            &mut layer.attn_k_w,
            &mut layer.attn_v_w,
            &mut layer.attn_o_w,
            &mut layer.ffn_gate_w,
            &mut layer.ffn_up_w,
            &mut layer.ffn_down_w,
            &mut layer.per_layer_inp_gate_w,
            &mut layer.per_layer_proj_w,
        ] {
            dense.fill(f32::NAN);
        }
        weights.lm_head_w.fill(f32::NAN);

        let raw_q6_projection = |input_features: usize, output_features: usize| {
            let mut raw = Vec::with_capacity((input_features / 256) * output_features * 210);
            let block = q6_single_weight_block();
            for _ in 0..(input_features / 256) * output_features {
                raw.extend_from_slice(&block);
            }
            raw
        };
        let raw_q5_projection = |input_features: usize, output_features: usize| {
            let mut raw = Vec::with_capacity((input_features / 256) * output_features * 176);
            let block = q5_single_weight_block();
            for _ in 0..(input_features / 256) * output_features {
                raw.extend_from_slice(&block);
            }
            raw
        };
        let q6 = |input_features: usize, output_features: usize| Gemma4NativeProjection {
            kind: Gemma4NativeProjectionKind::Q6K,
            input_features,
            output_features,
            data: raw_q6_projection(input_features, output_features),
        };
        let q5 = |input_features: usize, output_features: usize| Gemma4NativeProjection {
            kind: Gemma4NativeProjectionKind::Q5K,
            input_features,
            output_features,
            data: raw_q5_projection(input_features, output_features),
        };
        let attention = gemma4_layer_attention_dims(&cfg, 0, None)
            .expect("row-valid attention dims must compute");
        let native = Gemma4NativeTextProjections {
            attention: Gemma4NativeAttentionProjections {
                attn_q: vec![Some(q6(cfg.embedding_length, attention.q_width))],
                attn_k: vec![Some(q5(cfg.embedding_length, attention.k_width))],
                attn_v: vec![Some(q6(cfg.embedding_length, attention.v_width))],
                attn_o: vec![Some(q5(attention.q_width, cfg.embedding_length))],
            },
            ffn_gate: vec![Some(q6(cfg.embedding_length, cfg.feed_forward_length))],
            ffn_up: vec![Some(q5(cfg.embedding_length, cfg.feed_forward_length))],
            ffn_down: vec![Some(q6(cfg.feed_forward_length, cfg.embedding_length))],
            per_layer_inp_gate: vec![Some(q5(
                cfg.embedding_length,
                cfg.embedding_length_per_layer_input,
            ))],
            per_layer_proj: vec![Some(q6(
                cfg.embedding_length_per_layer_input,
                cfg.embedding_length,
            ))],
            lm_head: Some(q5(cfg.embedding_length, cfg.tokenizer_token_count)),
            token_embd_rows: None,
            per_layer_token_embd_rows: None,
        };

        let model = Gemma4TextModel::with_kernel_backend_and_native_text_projections(
            cfg.clone(),
            weights,
            default_kernel_backend(),
            native,
        )
        .expect("Gemma4 text model with native text sidecars must construct");
        let trace = model
            .prefill_with_trace(&[TokenId(1), TokenId(2)])
            .expect("native text Gemma4 prefill must execute");

        for name in ["Qcur-0", "ffn_out-0", "per_layer_embd_out-0"] {
            assert!(
                trace.named_tensors[name]
                    .iter()
                    .all(|value| value.is_finite()),
                "native K-quant {name} must bypass the poisoned dense matrix"
            );
        }
        assert_eq!(trace.logits.len(), cfg.tokenizer_token_count);
        assert!(trace.logits.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn gemma4_text_prefill_accepts_mixed_swa_global_widths_without_other_real_features() {
        let cfg = tiny_mixed_attention_text_config();
        let tensors = complete_dequantized_loaded_tensors(&cfg);
        let weights = Gemma4TextWeights::from_loaded_tensors(&cfg, tensors)
            .expect("mixed-width synthetic Gemma4 text tensors must map into weights");

        assert_eq!(
            weights.layers[0].attn_q_w.len(),
            cfg.embedding_length * cfg.attention_head_count * cfg.attention_key_length_swa
        );
        assert_eq!(
            weights.layers[5].attn_q_w.len(),
            cfg.embedding_length * cfg.attention_head_count * cfg.attention_key_length
        );

        let model = Gemma4TextModel::new(cfg.clone(), weights)
            .expect("mixed SWA/global widths must not reject when no other real features are set");
        let logits = model
            .prefill(&[TokenId(1), TokenId(2), TokenId(3)])
            .expect("mixed-width Gemma4 text prefill must execute");

        assert_eq!(logits.len(), cfg.tokenizer_token_count);
        assert!(logits.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn gemma4_text_prefill_uses_explicit_sliding_window_pattern_for_layer_widths() {
        let mut cfg = tiny_mixed_attention_text_config();
        cfg.attention_sliding_window = Some(2);
        cfg.attention_sliding_window_pattern = Some(vec![false, true, true, true, true, true]);
        let tensors = complete_dequantized_loaded_tensors(&cfg);
        let weights = Gemma4TextWeights::from_loaded_tensors(&cfg, tensors)
            .expect("explicit-pattern synthetic Gemma4 text tensors must map into weights");

        assert_eq!(
            weights.layers[0].attn_q_w.len(),
            cfg.embedding_length * cfg.attention_head_count * cfg.attention_key_length
        );
        assert_eq!(
            weights.layers[5].attn_q_w.len(),
            cfg.embedding_length * cfg.attention_head_count * cfg.attention_key_length_swa
        );

        let model = Gemma4TextModel::new(cfg.clone(), weights)
            .expect("valid explicit sliding-window pattern must not reject text forward");
        let logits = model
            .prefill(&[TokenId(1), TokenId(2), TokenId(3)])
            .expect("explicit-pattern Gemma4 text prefill must execute");

        assert_eq!(logits.len(), cfg.tokenizer_token_count);
        assert!(logits.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn shared_kv_source_layer_matches_llama_cpp_mapping_for_patterned_layers() {
        let mut cfg = tiny_mixed_attention_text_config();
        cfg.block_count = 8;
        cfg.attention_shared_kv_layers = Some(2);
        cfg.attention_sliding_window_pattern =
            Some(vec![true, true, true, true, true, false, true, false]);

        assert_eq!(gemma4_shared_kv_source_layer(&cfg, 0).unwrap(), None);
        assert_eq!(gemma4_shared_kv_source_layer(&cfg, 5).unwrap(), None);
        assert_eq!(gemma4_shared_kv_source_layer(&cfg, 6).unwrap(), Some(4));
        assert_eq!(gemma4_shared_kv_source_layer(&cfg, 7).unwrap(), Some(5));
    }

    #[test]
    fn gemma4_text_prefill_reuses_shared_kv_source_activations() {
        let mut cfg = tiny_mixed_attention_text_config();
        cfg.block_count = 8;
        cfg.tensor_count = 142;
        cfg.attention_sliding_window = Some(2);
        cfg.attention_shared_kv_layers = Some(2);
        cfg.attention_sliding_window_pattern =
            Some(vec![true, true, true, true, true, false, true, false]);
        let mut tensors = complete_text_loaded_tensors(&cfg);
        for layer in [6, 7] {
            poison_text_tensor(&mut tensors, &format!("blk.{layer}.attn_k.weight"));
            poison_text_tensor(&mut tensors, &format!("blk.{layer}.attn_v.weight"));
        }
        let weights = Gemma4TextWeights::from_loaded_tensors(&cfg, tensors)
            .expect("shared-KV synthetic Gemma4 text tensors must map into weights");

        let model = Gemma4TextModel::new(cfg.clone(), weights)
            .expect("valid shared-KV synthetic text config must construct");
        let logits = model
            .prefill(&[TokenId(1), TokenId(2), TokenId(3)])
            .expect("shared-KV Gemma4 text prefill must execute");

        assert_eq!(logits.len(), cfg.tokenizer_token_count);
        assert!(
            logits.iter().all(|value| value.is_finite()),
            "shared layers must reuse source K/V activations instead of poisoned local K/V weights"
        );
    }

    #[test]
    fn gemma4_text_prefill_uses_local_kv_when_shared_kv_is_disabled() {
        let mut cfg = tiny_mixed_attention_text_config();
        cfg.block_count = 8;
        cfg.tensor_count = 142;
        cfg.attention_sliding_window = Some(2);
        cfg.attention_sliding_window_pattern =
            Some(vec![true, true, true, true, true, false, true, false]);
        let mut tensors = complete_text_loaded_tensors(&cfg);
        poison_text_tensor(&mut tensors, "blk.6.attn_k.weight");
        poison_text_tensor(&mut tensors, "blk.6.attn_v.weight");
        let weights = Gemma4TextWeights::from_loaded_tensors(&cfg, tensors)
            .expect("non-shared synthetic Gemma4 text tensors must map into weights");

        let model = Gemma4TextModel::new(cfg.clone(), weights)
            .expect("non-shared synthetic text config must construct");
        let logits = model
            .prefill(&[TokenId(1), TokenId(2), TokenId(3)])
            .expect("non-shared Gemma4 text prefill must execute");

        assert!(
            logits.iter().any(|value| !value.is_finite()),
            "poisoned local K/V weights must be observable when shared-KV is disabled"
        );
    }

    #[test]
    fn gemma4_text_model_new_rejects_shared_kv_source_kind_mismatch() {
        let mut cfg = tiny_mixed_attention_text_config();
        cfg.attention_shared_kv_layers = Some(2);
        cfg.attention_sliding_window_pattern = Some(vec![true, true, true, true, true, false]);
        let weights = Gemma4TextWeights {
            token_embd: Vec::new(),
            per_layer_token_embd: Vec::new(),
            per_layer_model_proj_bf16: Vec::new(),
            per_layer_proj_norm_w: Vec::new(),
            rope_freqs: Vec::new(),
            layers: Vec::new(),
            output_norm_w: Vec::new(),
            lm_head_w: Vec::new(),
            tie_word_embeddings: true,
        };

        let err = Gemma4TextModel::new(cfg, weights)
            .expect_err("shared-KV source layers must match the target attention kind");

        match err {
            OcelotlError::InvalidModel(invalid) => {
                assert_eq!(
                    invalid.field.as_deref(),
                    Some("gemma4.attention.shared_kv_layers")
                );
                assert!(invalid.message.contains("source layer"));
            }
            other => panic!("expected InvalidModel for bad shared-KV mapping, got {other:?}"),
        }
    }

    #[test]
    fn gemma4_text_model_new_rejects_shared_kv_without_source_layers() {
        let mut cfg = tiny_text_config();
        cfg.attention_shared_kv_layers = Some(1);
        cfg.attention_sliding_window_pattern = Some(vec![true]);
        let weights = Gemma4TextWeights {
            token_embd: Vec::new(),
            per_layer_token_embd: Vec::new(),
            per_layer_model_proj_bf16: Vec::new(),
            per_layer_proj_norm_w: Vec::new(),
            rope_freqs: Vec::new(),
            layers: Vec::new(),
            output_norm_w: Vec::new(),
            lm_head_w: Vec::new(),
            tie_word_embeddings: true,
        };

        let err = Gemma4TextModel::new(cfg, weights)
            .expect_err("shared-KV requires earlier source layers");

        match err {
            OcelotlError::InvalidModel(invalid) => {
                assert_eq!(
                    invalid.field.as_deref(),
                    Some("gemma4.attention.shared_kv_layers")
                );
                assert!(invalid.message.contains("source layer"));
            }
            other => panic!("expected InvalidModel for invalid shared-KV count, got {other:?}"),
        }
    }

    #[test]
    fn gemma4_text_model_new_rejects_real_q4_k_m_execution_features() {
        let cfg = fixture_config();
        let weights = Gemma4TextWeights {
            token_embd: Vec::new(),
            per_layer_token_embd: Vec::new(),
            per_layer_model_proj_bf16: Vec::new(),
            per_layer_proj_norm_w: Vec::new(),
            rope_freqs: Vec::new(),
            layers: Vec::new(),
            output_norm_w: Vec::new(),
            lm_head_w: Vec::new(),
            tie_word_embeddings: true,
        };

        let err = Gemma4TextModel::new(cfg, weights)
            .expect_err("real Gemma4 Q4_K_M features must stay text-forward rejected");

        match err {
            OcelotlError::Unsupported(unsupported) => {
                assert_eq!(unsupported.feature, "gemma4.text_forward_features");
                let requested = unsupported.requested.unwrap();
                assert!(requested.contains("multimodal"));
            }
            other => panic!("expected Unsupported for real Gemma4 text forward, got {other:?}"),
        }
    }

    #[test]
    fn gemma4_text_model_new_rejects_unknown_or_inconsistent_quantization_metadata() {
        let mut unknown = tiny_text_config();
        unknown.quantization = Gemma4Quantization::FileType(99);
        unknown.has_quantized_tensors = true;

        let mut inconsistent_unquantized = tiny_text_config();
        inconsistent_unquantized.has_quantized_tensors = true;

        let mut inconsistent_q4_k_m = tiny_text_config();
        inconsistent_q4_k_m.quantization = Gemma4Quantization::Q4KM;

        for (cfg, expected) in [
            (unknown, "quantization=gguf_file_type_99"),
            (
                inconsistent_unquantized,
                "quantization_metadata=unquantized_with_quantized_tensors",
            ),
            (
                inconsistent_q4_k_m,
                "quantization_metadata=q4_k_m_without_quantized_tensors",
            ),
        ] {
            let weights = Gemma4TextWeights {
                token_embd: Vec::new(),
                per_layer_token_embd: Vec::new(),
                per_layer_model_proj_bf16: Vec::new(),
                per_layer_proj_norm_w: Vec::new(),
                rope_freqs: Vec::new(),
                layers: Vec::new(),
                output_norm_w: Vec::new(),
                lm_head_w: Vec::new(),
                tie_word_embeddings: true,
            };

            let err = Gemma4TextModel::new(cfg, weights)
                .expect_err("unsupported quantization metadata must fail before weight checks");

            match err {
                OcelotlError::Unsupported(unsupported) => {
                    assert_eq!(unsupported.feature, "gemma4.text_forward_features");
                    let requested = unsupported.requested.unwrap();
                    assert!(
                        requested.contains(expected),
                        "expected requested `{requested}` to contain `{expected}`"
                    );
                }
                other => panic!("expected Unsupported for quantization metadata, got {other:?}"),
            }
        }
    }

    #[test]
    fn gemma4_text_model_new_rejects_invalid_final_logit_softcap() {
        let mut cfg = tiny_text_config();
        cfg.final_logit_softcap = Some(0.0);
        let weights = Gemma4TextWeights {
            token_embd: Vec::new(),
            per_layer_token_embd: Vec::new(),
            per_layer_model_proj_bf16: Vec::new(),
            per_layer_proj_norm_w: Vec::new(),
            rope_freqs: Vec::new(),
            layers: Vec::new(),
            output_norm_w: Vec::new(),
            lm_head_w: Vec::new(),
            tie_word_embeddings: true,
        };

        let err = Gemma4TextModel::new(cfg, weights)
            .expect_err("non-positive Gemma4 final logit softcap must fail");

        match err {
            OcelotlError::InvalidModel(invalid) => {
                assert_eq!(
                    invalid.field.as_deref(),
                    Some("gemma4.final_logit_softcapping")
                );
                assert!(invalid.message.contains("finite and > 0"));
            }
            other => panic!("expected InvalidModel for invalid softcap, got {other:?}"),
        }
    }

    #[test]
    fn gemma4_text_prefill_returns_one_finite_logit_per_token() {
        let cfg = tiny_text_config();
        let tensors = complete_text_loaded_tensors(&cfg);
        let weights = Gemma4TextWeights::from_loaded_tensors(&cfg, tensors)
            .expect("tiny Gemma4 text tensors must map into weights");
        let model = Gemma4TextModel::new(cfg.clone(), weights)
            .expect("tiny Gemma4 text model must construct");

        let logits = model
            .prefill(&[TokenId(1), TokenId(2)])
            .expect("tiny Gemma4 text prefill must succeed");

        assert_eq!(logits.len(), cfg.tokenizer_token_count);
        assert!(logits.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn gemma4_text_prefill_trace_matches_public_prefill_logits() {
        let cfg = tiny_text_config();
        let tensors = complete_text_loaded_tensors(&cfg);
        let weights = Gemma4TextWeights::from_loaded_tensors(&cfg, tensors)
            .expect("tiny Gemma4 text tensors must map into weights");
        let model = Gemma4TextModel::new(cfg.clone(), weights)
            .expect("tiny Gemma4 text model must construct");
        let tokens = [TokenId(1), TokenId(2)];

        let logits = model
            .prefill(&tokens)
            .expect("tiny Gemma4 text prefill must succeed");
        let trace = model
            .prefill_with_trace(&tokens)
            .expect("tiny Gemma4 text prefill trace must succeed");

        assert_eq!(trace.logits, logits);
        assert_eq!(trace.result_output, logits);
        assert!(trace.named_tensors.contains_key("inp_scaled"));
        assert!(trace.named_tensors.contains_key("l_out-0"));
        for values in trace.named_tensors.values() {
            assert!(values.iter().all(|value| value.is_finite()));
        }
        assert_eq!(trace.layer_outputs.len(), cfg.block_count);
        for layer_output in &trace.layer_outputs {
            assert_eq!(layer_output.len(), tokens.len() * cfg.embedding_length);
            assert!(layer_output.iter().all(|value| value.is_finite()));
        }
        assert_eq!(trace.result_norm.len(), tokens.len() * cfg.embedding_length);
        assert_eq!(trace.result_output.len(), cfg.tokenizer_token_count);
        assert!(trace.result_norm.iter().all(|value| value.is_finite()));
        assert!(trace.result_output.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn gemma4_text_prefix_trace_stops_after_requested_layer() {
        let cfg = tiny_mixed_attention_text_config();
        let tensors = complete_text_loaded_tensors(&cfg);
        let weights = Gemma4TextWeights::from_loaded_tensors(&cfg, tensors)
            .expect("tiny mixed Gemma4 text tensors must map into weights");
        let model = Gemma4TextModel::new(cfg, weights)
            .expect("tiny mixed Gemma4 text model must construct");

        let trace = model
            .prefill_prefix_with_trace(&[TokenId(1), TokenId(2)], 1)
            .expect("one-layer Gemma4 prefix trace must run");

        assert_eq!(trace.layer_outputs.len(), 1);
        assert!(trace.named_tensors.contains_key("l_out-0"));
        assert!(trace.logits.is_empty());
        assert!(trace.result_norm.is_empty());
        assert!(trace.result_output.is_empty());
    }

    #[test]
    fn validate_gemma4_dequantized_tensors_rejects_a_dtype_its_role_forbids() {
        // A projection may arrive as F32, F16 or BF16 (dense uploads keep their
        // source dtype), so the dtype check bites on tensors whose role fixes
        // it: a norm weight must be F32.
        let cfg = tiny_config();
        let mut tensors = complete_dequantized_loaded_tensors(&cfg);
        let tensor = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "output_norm.weight")
            .unwrap();
        tensor.dtype = SupportedDtype::BF16;

        let err = validate_gemma4_dequantized_tensors(&cfg, &tensors, None)
            .expect_err("a norm weight loaded as BF16 must be rejected");

        match err {
            OcelotlError::InvalidModel(invalid) => {
                assert_eq!(invalid.field.as_deref(), Some("output_norm.weight"));
                assert!(invalid.message.contains("F32"), "{}", invalid.message);
            }
            other => panic!("expected InvalidModel for wrong dequant dtype, got {other:?}"),
        }
    }

    #[test]
    fn validate_gemma4_dense_tensors_rejects_missing_tensor_with_field_name() {
        let cfg = tiny_config();
        let mut tensors = complete_dense_loaded_tensors(&cfg);
        tensors.retain(|tensor| tensor.name != "output_norm.weight");

        let err = validate_gemma4_dense_tensors(&cfg, &tensors, None)
            .expect_err("missing dense tensor must fail");

        match err {
            OcelotlError::InvalidModel(invalid) => {
                assert_eq!(invalid.field.as_deref(), Some("output_norm.weight"));
                assert!(invalid.message.contains("missing"));
            }
            other => panic!("expected InvalidModel for missing dense tensor, got {other:?}"),
        }
    }

    #[test]
    fn validate_gemma4_dense_tensors_rejects_wrong_dtype_with_field_name() {
        let cfg = tiny_config();
        let mut tensors = complete_dense_loaded_tensors(&cfg);
        let tensor = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "output_norm.weight")
            .unwrap();
        tensor.dtype = SupportedDtype::BF16;

        let err = validate_gemma4_dense_tensors(&cfg, &tensors, None)
            .expect_err("wrong dense dtype must fail");

        match err {
            OcelotlError::InvalidModel(invalid) => {
                assert_eq!(invalid.field.as_deref(), Some("output_norm.weight"));
                assert!(invalid.message.contains("expected F32"));
            }
            other => panic!("expected InvalidModel for wrong dense dtype, got {other:?}"),
        }
    }

    #[test]
    fn validate_gemma4_dense_tensors_rejects_wrong_value_count() {
        let cfg = tiny_config();
        let mut tensors = complete_dense_loaded_tensors(&cfg);
        let tensor = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "output_norm.weight")
            .unwrap();
        tensor.values.pop();

        let err = validate_gemma4_dense_tensors(&cfg, &tensors, None)
            .expect_err("wrong dense value count must fail");

        match err {
            OcelotlError::InvalidModel(invalid) => {
                assert_eq!(invalid.field.as_deref(), Some("output_norm.weight"));
                assert!(invalid.message.contains("expected"));
            }
            other => panic!("expected InvalidModel for wrong dense value count, got {other:?}"),
        }
    }

    #[test]
    fn load_gemma4_dense_tensors_from_gguf_loads_tiny_synthetic_dense_subset() {
        let cfg = row_valid_tiny_gguf_config();
        let path = tmp_path("dense_values");
        write_tiny_gemma4_gguf(&path, &cfg);

        let (loaded_cfg, tensors) = load_gemma4_dense_tensors_from_gguf(&path)
            .expect("tiny Gemma4 GGUF dense subset must load");

        assert_eq!(loaded_cfg.embedding_length, cfg.embedding_length);
        assert_eq!(
            tensors.len(),
            required_gemma4_dense_tensor_names(&cfg).len()
        );
        let output_norm = tensors
            .iter()
            .find(|tensor| tensor.name == "output_norm.weight")
            .unwrap();
        assert_eq!(output_norm.dtype, SupportedDtype::F32);
        assert_eq!(output_norm.values, vec![1.0; cfg.embedding_length]);
        let per_layer_model_proj = tensors
            .iter()
            .find(|tensor| tensor.name == "per_layer_model_proj.weight")
            .unwrap();
        assert_eq!(per_layer_model_proj.dtype, SupportedDtype::BF16);
        assert!(
            per_layer_model_proj
                .values
                .iter()
                .all(|value| *value == 1.0)
        );

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn load_gemma4_dequantized_tensors_from_gguf_loads_tiny_synthetic_all_tensors() {
        let cfg = row_valid_tiny_gguf_config();
        let path = tmp_path("dequantized_values");
        write_tiny_gemma4_gguf(&path, &cfg);

        let (loaded_cfg, tensors) = load_gemma4_dequantized_tensors_from_gguf(&path)
            .expect("tiny Gemma4 GGUF dequantized tensor set must load");

        assert_eq!(loaded_cfg.embedding_length, cfg.embedding_length);
        assert_eq!(tensors.len(), required_gemma4_tensor_names(&cfg).len());

        let token_embd = tensors
            .iter()
            .find(|tensor| tensor.name == "token_embd.weight")
            .unwrap();
        assert_eq!(token_embd.dtype, SupportedDtype::F32);
        assert_eq!(
            token_embd.values.len(),
            cfg.embedding_length * cfg.tokenizer_token_count
        );
        assert!(token_embd.values.iter().all(|value| *value == 0.0));

        let per_layer_model_proj = tensors
            .iter()
            .find(|tensor| tensor.name == "per_layer_model_proj.weight")
            .unwrap();
        assert_eq!(per_layer_model_proj.dtype, SupportedDtype::BF16);
        assert!(
            per_layer_model_proj
                .values
                .iter()
                .all(|value| *value == 1.0)
        );

        loaded_cfg
            .ensure_supported_for_execution()
            .expect_err("value loading must not enable Gemma4 execution");

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn ensure_supported_for_execution_rejects_gemma4_quantized_multimodal_features() {
        let cfg = Gemma4Config::try_from(&fixture_manifest()).unwrap();

        let err = cfg
            .ensure_supported_for_execution()
            .expect_err("Gemma4 execution must stay rejected until kernels land");

        match err {
            OcelotlError::Unsupported(unsupported) => {
                assert_eq!(unsupported.feature, "gemma4.execution_features");
                let requested = unsupported.requested.unwrap();
                assert!(requested.contains("multimodal"));
                assert!(requested.contains("sliding_window_attention"));
                assert!(requested.contains("shared_kv_layers"));
                assert!(requested.contains("final_logit_softcap"));
                assert!(requested.contains("quantization=q4_k_m"));
            }
            other => panic!("expected Unsupported for Gemma4 execution, got {other:?}"),
        }
    }

    #[test]
    fn try_from_gguf_manifest_rejects_missing_tokenizer_metadata() {
        let mut manifest = fixture_manifest();
        manifest
            .metadata
            .retain(|entry| entry.key != "tokenizer.ggml.tokens");

        let err = Gemma4Config::try_from(&manifest)
            .expect_err("Gemma4 without embedded tokenizer metadata must fail");

        match err {
            OcelotlError::InvalidModel(invalid) => {
                assert_eq!(invalid.field.as_deref(), Some("tokenizer.ggml.tokens"));
            }
            other => panic!("expected InvalidModel for missing tokenizer metadata, got {other:?}"),
        }
    }

    #[test]
    fn try_from_gguf_manifest_rejects_non_gemma4_architecture() {
        let mut manifest = fixture_manifest();
        let architecture = manifest
            .metadata
            .iter_mut()
            .find(|entry| entry.key == "general.architecture")
            .unwrap();
        architecture.value = GgufMetadataValue::String("llama".to_string());

        let err = Gemma4Config::try_from(&manifest)
            .expect_err("foreign GGUF architecture must be rejected");

        match err {
            OcelotlError::Unsupported(unsupported) => {
                assert_eq!(unsupported.feature, "gemma4.architecture");
                assert_eq!(unsupported.requested.as_deref(), Some("llama"));
                assert_eq!(unsupported.supported, vec!["gemma4".to_string()]);
            }
            other => panic!("expected Unsupported for foreign architecture, got {other:?}"),
        }
    }

    #[test]
    fn try_from_gguf_manifest_rejects_invalid_sliding_window_before_compute() {
        let mut manifest = fixture_manifest();
        let sliding_window = manifest
            .metadata
            .iter_mut()
            .find(|entry| entry.key == "gemma4.attention.sliding_window")
            .unwrap();
        sliding_window.value = GgufMetadataValue::U32(0);

        let err = Gemma4Config::try_from(&manifest)
            .expect_err("zero sliding window must be rejected before compute");

        match err {
            OcelotlError::InvalidModel(invalid) => {
                assert_eq!(
                    invalid.field.as_deref(),
                    Some("gemma4.attention.sliding_window")
                );
            }
            other => panic!("expected InvalidModel for zero sliding window, got {other:?}"),
        }
    }

    #[test]
    fn try_from_gguf_manifest_rejects_summarized_sliding_window_pattern() {
        let mut manifest = fixture_manifest();
        let pattern = manifest
            .metadata
            .iter_mut()
            .find(|entry| entry.key == "gemma4.attention.sliding_window_pattern")
            .unwrap();
        pattern.value = GgufMetadataValue::Array {
            element_type: GgufMetadataType::Bool,
            len: 42,
        };

        let err = Gemma4Config::try_from(&manifest)
            .expect_err("summarized bool pattern values cannot drive Gemma4 layer semantics");

        match err {
            OcelotlError::InvalidModel(invalid) => {
                assert_eq!(
                    invalid.field.as_deref(),
                    Some("gemma4.attention.sliding_window_pattern")
                );
                assert!(invalid.message.contains("preserve"));
            }
            other => panic!("expected InvalidModel for summarized pattern, got {other:?}"),
        }
    }

    #[test]
    fn try_from_gguf_manifest_rejects_wrong_sliding_window_pattern_length() {
        let mut manifest = fixture_manifest();
        let pattern = manifest
            .metadata
            .iter_mut()
            .find(|entry| entry.key == "gemma4.attention.sliding_window_pattern")
            .unwrap();
        pattern.value = GgufMetadataValue::BoolArray(vec![true, false]);

        let err = Gemma4Config::try_from(&manifest)
            .expect_err("sliding-window pattern must cover every layer");

        match err {
            OcelotlError::InvalidModel(invalid) => {
                assert_eq!(
                    invalid.field.as_deref(),
                    Some("gemma4.attention.sliding_window_pattern")
                );
                assert!(invalid.message.contains("block_count"));
            }
            other => panic!("expected InvalidModel for bad pattern length, got {other:?}"),
        }
    }

    #[test]
    #[ignore = "requires local-artifacts/gemma4_e4b_it_q4_k_m/google_gemma-4-E4B-it-Q4_K_M.gguf or OCELOTL_GEMMA4_GGUF_PATH"]
    fn local_gemma4_q4_k_m_gguf_header_converts_to_gemma4_config() {
        let path = local_gemma4_gguf_path();
        assert!(
            path.exists(),
            "missing Gemma4 GGUF artifact at {}; set OCELOTL_GEMMA4_GGUF_PATH or see docs/artifact-preparation.md",
            path.display()
        );

        let manifest = inspect_gguf(&path).expect("local Gemma4 GGUF header must inspect");
        let cfg = Gemma4Config::try_from(&manifest)
            .expect("local Gemma4 GGUF header must convert into Gemma4Config");

        assert_eq!(cfg.context_length, 131_072);
        assert_eq!(cfg.attention_sliding_window, Some(512));
        assert_eq!(cfg.attention_shared_kv_layers, Some(18));
        assert_eq!(
            cfg.attention_sliding_window_pattern.as_ref().map(Vec::len),
            Some(42)
        );
        assert_eq!(cfg.final_logit_softcap, Some(30.0));
        assert_eq!(cfg.quantization, Gemma4Quantization::Q4KM);
        validate_gemma4_tensor_inventory(&manifest, &cfg, Some(&path))
            .expect("local Gemma4 Q4_K_M tensor inventory must validate");
        validate_gemma4_tensors(&manifest, &cfg, Some(&path))
            .expect_err("local Gemma4 Q4_K_M tensors must stay rejected before dequant policy");
        cfg.ensure_supported_for_execution()
            .expect_err("local Gemma4 Q4_K_M execution must be rejected before compute");
    }

    #[test]
    #[ignore = "requires local-artifacts/gemma4_e4b_it_q4_k_m/google_gemma-4-E4B-it-Q4_K_M.gguf or OCELOTL_GEMMA4_GGUF_PATH"]
    fn local_gemma4_q4_k_m_gguf_dense_subset_loads() {
        let path = local_gemma4_gguf_path();
        assert!(
            path.exists(),
            "missing Gemma4 GGUF artifact at {}; set OCELOTL_GEMMA4_GGUF_PATH or see docs/artifact-preparation.md",
            path.display()
        );

        let (cfg, tensors) = load_gemma4_dense_tensors_from_gguf(&path)
            .expect("local Gemma4 dense GGUF tensors must load");

        assert_eq!(cfg.quantization, Gemma4Quantization::Q4KM);
        assert_eq!(tensors.len(), 340);
        let per_layer_model_proj = tensors
            .iter()
            .find(|tensor| tensor.name == "per_layer_model_proj.weight")
            .expect("PLE projection tensor must load");
        assert_eq!(per_layer_model_proj.dtype, SupportedDtype::BF16);
        assert_eq!(per_layer_model_proj.shape, vec![2_560, 10_752]);
        let output_norm = tensors
            .iter()
            .find(|tensor| tensor.name == "output_norm.weight")
            .expect("output norm tensor must load");
        assert_eq!(output_norm.dtype, SupportedDtype::F32);
        assert_eq!(output_norm.shape, vec![2_560]);
    }
}
