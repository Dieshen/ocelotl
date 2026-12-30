//! What every model read from a GGUF shares: its settings, and the products whose
//! weights stay quantized as the file has them.

use std::path::Path;

use ocelotl_core::{InvalidModelError, OcelotlError, Result, UnsupportedError};
use ocelotl_kernels::{
    GgmlKQuantKind, GgmlKQuantMatrixRef, KernelBackend, Q8_0_BLOCK_BYTES, Q8_0Activations,
    Q8_0MatrixRef, QK8_0,
};
use ocelotl_loader::{
    GgmlTensorType, GgufManifest, GgufMetadataType, GgufMetadataValue, LoadedGgufKQuantTensorBytes,
    inspect_gguf, load_gguf_k_quant_tensors_bytes,
};

const GGML_K_QUANT_BLOCK_ELEMENTS: usize = 256;
const GGML_Q4_K_BLOCK_BYTES: usize = 144;
const GGML_Q5_K_BLOCK_BYTES: usize = 176;
const GGML_Q6_K_BLOCK_BYTES: usize = 210;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeProjectionKind {
    Q4K,
    Q5K,
    Q6K,
    /// ggml `block_q8_0`: 32 int8 quants and an f16 scale per block.
    Q8_0,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeProjection {
    pub kind: NativeProjectionKind,
    /// GGUF logical input width.
    pub input_features: usize,
    /// GGUF logical output width.
    pub output_features: usize,
    /// Raw GGUF quantized bytes (K-quant or Q8_0) in output-row order.
    pub data: Vec<u8>,
}

impl NativeProjection {
    /// `out = x W` with the weights kept quantized: K-quants against Q8_K
    /// activations, Q8_0 through the backend's Q8_0 linear.
    pub(crate) fn project(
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
            NativeProjectionKind::Q4K => {
                kernels.linear_q8_k_k_quant(x, rows, k_quant(GgmlKQuantKind::Q4K), out)
            }
            NativeProjectionKind::Q5K => {
                kernels.linear_q8_k_k_quant(x, rows, k_quant(GgmlKQuantKind::Q5K), out)
            }
            NativeProjectionKind::Q6K => {
                kernels.linear_q8_k_k_quant(x, rows, k_quant(GgmlKQuantKind::Q6K), out)
            }
            NativeProjectionKind::Q8_0 => kernels.linear_q8_0(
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

/// Raw bytes of every requested tensor the file stores in a native K-quant
/// type, in request order; `None` for a dense float tensor, which runs on its
/// exact f32 values instead of a native sidecar.
pub(crate) fn load_native_k_quant_tensors_or_none(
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

pub(crate) fn native_projection_from_raw(
    path: &Path,
    field: &str,
    input_features: usize,
    output_features: usize,
    tensor: LoadedGgufKQuantTensorBytes,
) -> Result<NativeProjection> {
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
            NativeProjection {
                kind: match tensor.tensor_type {
                    GgmlTensorType::Q4K => NativeProjectionKind::Q4K,
                    GgmlTensorType::Q5K => NativeProjectionKind::Q5K,
                    GgmlTensorType::Q6K => NativeProjectionKind::Q6K,
                    GgmlTensorType::Q8_0 => NativeProjectionKind::Q8_0,
                    _ => unreachable!("only Q4_K, Q5_K, Q6_K and Q8_0 are matched here"),
                },
                input_features,
                output_features,
                data: tensor.data,
            }
        }
        other => {
            return Err(OcelotlError::from(UnsupportedError {
                feature: "gguf.native_projection_tensor_type".to_string(),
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

pub(crate) fn validate_native_projection(
    path: Option<&Path>,
    field: &str,
    projection: &NativeProjection,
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
        NativeProjectionKind::Q4K => (GGML_K_QUANT_BLOCK_ELEMENTS, GGML_Q4_K_BLOCK_BYTES),
        NativeProjectionKind::Q5K => (GGML_K_QUANT_BLOCK_ELEMENTS, GGML_Q5_K_BLOCK_BYTES),
        NativeProjectionKind::Q6K => (GGML_K_QUANT_BLOCK_ELEMENTS, GGML_Q6_K_BLOCK_BYTES),
        NativeProjectionKind::Q8_0 => (QK8_0, Q8_0_BLOCK_BYTES),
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

/// Tensor types the native projection kernels run directly.
pub(crate) fn is_native_quantized(tensor_type: GgmlTensorType) -> bool {
    matches!(
        tensor_type,
        GgmlTensorType::Q4K | GgmlTensorType::Q5K | GgmlTensorType::Q6K | GgmlTensorType::Q8_0
    )
}

pub(crate) fn is_quantized_tensor_type(tensor_type: GgmlTensorType) -> bool {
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

pub(crate) fn metadata_string(manifest: &GgufManifest, key: &str) -> Result<String> {
    match manifest.metadata_value(key) {
        Some(GgufMetadataValue::String(value)) => Ok(value.clone()),
        Some(other) => Err(invalid(
            key,
            &format!("must be a GGUF string metadata value, got {other:?}"),
        )),
        None => Err(missing(key)),
    }
}

pub(crate) fn optional_string(manifest: &GgufManifest, key: &str) -> Option<String> {
    match manifest.metadata_value(key) {
        Some(GgufMetadataValue::String(value)) => Some(value.clone()),
        _ => None,
    }
}

pub(crate) fn required_usize(manifest: &GgufManifest, key: &str) -> Result<usize> {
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

pub(crate) fn optional_usize(manifest: &GgufManifest, key: &str) -> Result<Option<usize>> {
    if manifest.metadata_value(key).is_none() {
        return Ok(None);
    }
    required_usize(manifest, key).map(Some)
}

pub(crate) fn required_u32(manifest: &GgufManifest, key: &str) -> Result<u32> {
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

pub(crate) fn required_f32(manifest: &GgufManifest, key: &str) -> Result<f32> {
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

pub(crate) fn optional_f32(manifest: &GgufManifest, key: &str) -> Result<Option<f32>> {
    if manifest.metadata_value(key).is_none() {
        return Ok(None);
    }
    required_f32(manifest, key).map(Some)
}

pub(crate) fn optional_bool_array(manifest: &GgufManifest, key: &str) -> Result<Option<Vec<bool>>> {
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

pub(crate) fn tokenizer_token_count(manifest: &GgufManifest) -> Result<usize> {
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

pub(crate) fn validate_positive(field: &str, value: usize) -> Result<()> {
    if value == 0 {
        Err(invalid(field, "must be > 0"))
    } else {
        Ok(())
    }
}

pub(crate) fn validate_even(field: &str, value: usize) -> Result<()> {
    if value % 2 != 0 {
        Err(invalid(field, &format!("must be even; got {value}")))
    } else {
        Ok(())
    }
}

pub(crate) fn validate_finite_positive(field: &str, value: f32) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        Err(invalid(
            field,
            &format!("must be finite and > 0; got {value}"),
        ))
    } else {
        Ok(())
    }
}

pub(crate) fn missing(field: &str) -> OcelotlError {
    invalid(field, "missing required GGUF metadata field")
}

pub(crate) fn invalid(field: &str, message: &str) -> OcelotlError {
    invalid_at(None, field, message)
}

pub(crate) fn invalid_at(path: Option<&Path>, field: &str, message: &str) -> OcelotlError {
    OcelotlError::from(InvalidModelError {
        path: path.map(|p| p.to_path_buf()),
        field: Some(field.to_string()),
        message: message.to_string(),
    })
}
