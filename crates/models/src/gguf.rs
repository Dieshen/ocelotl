//! What every model read from a GGUF shares: its settings, and the products whose
//! weights stay quantized as the file has them.

#[cfg(feature = "_gpu")]
pub(crate) mod device;

use std::ops::Range;
use std::path::Path;

use ocelotl_core::{InvalidModelError, OcelotlError, Result, UnsupportedError};
use ocelotl_kernels::{
    GgmlKQuantKind, GgmlKQuantMatrixRef, KernelBackend, Q8_0_BLOCK_BYTES, Q8_0Activations,
    Q8_0MatrixRef, QK8_0,
};
use ocelotl_loader::{
    GgmlTensorType, GgufManifest, GgufMetadataType, GgufMetadataValue, GgufQuantizedRows,
    LoadedGgufKQuantTensorBytes, inspect_gguf, load_gguf_k_quant_tensors_bytes,
    load_gguf_tensors_f32,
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
    /// `out = x W` with the weights kept quantized.
    pub(crate) fn project(
        &self,
        kernels: &dyn KernelBackend,
        x: &[f32],
        rows: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let width = (self.input_features, self.output_features);
        quantized_product(kernels, &self.kind, width, &self.data, x, rows, out)
    }
}

/// `out = x W` with `W` as the file packs it, `width` being its inputs and outputs:
/// K-quants against Q8_K activations, Q8_0 through the backend's Q8_0 linear.
fn quantized_product(
    kernels: &dyn KernelBackend,
    kind: &NativeProjectionKind,
    (input_features, output_features): (usize, usize),
    data: &[u8],
    x: &[f32],
    rows: usize,
    out: &mut [f32],
) -> Result<()> {
    let kind = match kind {
        NativeProjectionKind::Q4K => GgmlKQuantKind::Q4K,
        NativeProjectionKind::Q5K => GgmlKQuantKind::Q5K,
        NativeProjectionKind::Q6K => GgmlKQuantKind::Q6K,
        NativeProjectionKind::Q8_0 => {
            let matrix = Q8_0MatrixRef {
                input_features,
                output_features,
                data,
            };
            let activations = Q8_0Activations::QuantizedQ8_0;
            return kernels.linear_q8_0(x, rows, matrix, activations, None, out);
        }
    };
    let matrix = GgmlKQuantMatrixRef {
        input_features,
        output_features,
        kind,
        data,
    };
    kernels.linear_q8_k_k_quant(x, rows, matrix, out)
}

/// A matrix of the file, one row an output, quantized as it is there or as f32.
/// The embedding table is one too: a token's row is read, and where the file has no
/// output matrix the same table makes the logits.
#[derive(Debug)]
pub(crate) enum GgufMatrix {
    Quantized(NativeProjectionKind, GgufQuantizedRows),
    Dense {
        input_features: usize,
        output_features: usize,
        values: Vec<f32>,
    },
}

impl GgufMatrix {
    /// Load `names` in that order, each with its inputs and outputs. A third number is how
    /// many matrices of that shape the tensor has: they become one, with their outputs one
    /// after the other.
    pub(crate) fn load_all(path: &Path, wanted: &[(String, Vec<usize>)]) -> Result<Vec<Self>> {
        let names: Vec<String> = wanted.iter().map(|(name, _)| name.clone()).collect();
        let quantized = load_native_k_quant_tensors_or_none(path, &names)?;
        let dense_names: Vec<&String> = names
            .iter()
            .zip(&quantized)
            .filter_map(|(name, quantized)| quantized.is_none().then_some(name))
            .collect();
        let mut dense = load_gguf_tensors_f32(path, &dense_names)?.into_iter();
        wanted
            .iter()
            .zip(quantized)
            .map(|((name, shape), quantized)| {
                let Some(mut raw) = quantized else {
                    let tensor = dense.next().expect("one dense tensor per name");
                    check_shape(path, name, &tensor.shape, shape)?;
                    return Ok(Self::Dense {
                        input_features: shape[0],
                        output_features: shape[1..].iter().product(),
                        values: tensor.values,
                    });
                };
                check_shape(path, name, &raw.shape, shape)?;
                raw.shape = vec![shape[0], shape[1..].iter().product()];
                let kind = match raw.tensor_type {
                    GgmlTensorType::Q4K => NativeProjectionKind::Q4K,
                    GgmlTensorType::Q5K => NativeProjectionKind::Q5K,
                    GgmlTensorType::Q6K => NativeProjectionKind::Q6K,
                    GgmlTensorType::Q8_0 => NativeProjectionKind::Q8_0,
                    other => {
                        let message = format!("has no product for {other:?} weights");
                        return Err(invalid_at(Some(path), name, &message));
                    }
                };
                Ok(Self::Quantized(kind, GgufQuantizedRows::new(raw)?))
            })
            .collect()
    }

    /// `matrices` as one with all their outputs, or `None` where their formats differ.
    #[cfg(any(test, feature = "_gpu"))]
    pub(crate) fn joined(matrices: &[&Self]) -> Result<Option<Self>> {
        let Some((first, rest)) = matrices.split_first() else {
            return Ok(None);
        };
        match first {
            Self::Quantized(kind, table) => {
                let (mut data, mut outputs) = (table.bytes().to_vec(), table.row_count());
                for other in rest {
                    match other {
                        Self::Quantized(k, t) if k == kind && t.row_len() == table.row_len() => {
                            data.extend_from_slice(t.bytes());
                            outputs += t.row_count();
                        }
                        _ => return Ok(None),
                    }
                }
                let raw = LoadedGgufKQuantTensorBytes {
                    name: "joined".to_string(),
                    shape: vec![table.row_len(), outputs],
                    tensor_type: table.tensor_type(),
                    data,
                };
                Ok(Some(Self::Quantized(
                    kind.clone(),
                    GgufQuantizedRows::new(raw)?,
                )))
            }
            Self::Dense {
                input_features,
                output_features,
                values,
            } => {
                let (mut all, mut outputs) = (values.clone(), *output_features);
                for other in rest {
                    match other {
                        Self::Dense {
                            input_features: i,
                            output_features: o,
                            values,
                        } if i == input_features => {
                            all.extend_from_slice(values);
                            outputs += o;
                        }
                        _ => return Ok(None),
                    }
                }
                Ok(Some(Self::Dense {
                    input_features: *input_features,
                    output_features: outputs,
                    values: all,
                }))
            }
        }
    }

    /// `[rows][inputs]` in, `[rows][outputs]` out.
    pub(crate) fn project(
        &self,
        kernels: &dyn KernelBackend,
        x: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>> {
        self.project_to(kernels, x, rows, 0..self.output_features())
    }

    pub(crate) fn output_features(&self) -> usize {
        match self {
            Self::Quantized(_, table) => table.row_count(),
            Self::Dense {
                output_features, ..
            } => *output_features,
        }
    }

    /// [`Self::project`] with only these outputs, as one of several matrices in one.
    pub(crate) fn project_to(
        &self,
        kernels: &dyn KernelBackend,
        x: &[f32],
        rows: usize,
        outputs: Range<usize>,
    ) -> Result<Vec<f32>> {
        let mut out = vec![0.0; rows * outputs.len()];
        match self {
            Self::Quantized(kind, table) => {
                let row = table.bytes().len() / table.row_count();
                let data = &table.bytes()[outputs.start * row..outputs.end * row];
                let width = (table.row_len(), outputs.len());
                quantized_product(kernels, kind, width, data, x, rows, &mut out)?;
            }
            Self::Dense {
                input_features: inputs,
                values,
                ..
            } => {
                let values = &values[outputs.start * inputs..outputs.end * inputs];
                let width = outputs.len();
                kernels.linear_out_by_in(x, rows, *inputs, values, width, None, &mut out)?;
            }
        }
        Ok(out)
    }

    /// Append one output's weights: a token's embedding.
    pub(crate) fn row_into(&self, row: usize, out: &mut Vec<f32>) -> Result<()> {
        match self {
            Self::Quantized(_, table) => table.dequantize_row_into(row, out),
            Self::Dense {
                input_features: width,
                values,
                ..
            } => {
                let row = values
                    .chunks_exact(*width)
                    .nth(row)
                    .ok_or_else(|| invalid("token_embd.weight", &format!("has no row {row}")))?;
                out.extend_from_slice(row);
                Ok(())
            }
        }
    }
}

/// Load f32 tensors, each with its shape, in that order.
pub(crate) fn load_vectors(path: &Path, wanted: &[(String, Vec<usize>)]) -> Result<Vec<Vec<f32>>> {
    let names: Vec<&String> = wanted.iter().map(|(name, _)| name).collect();
    load_gguf_tensors_f32(path, &names)?
        .into_iter()
        .zip(wanted)
        .map(|(tensor, (name, shape))| {
            check_shape(path, name, &tensor.shape, shape)?;
            Ok(tensor.values)
        })
        .collect()
}

fn check_shape(path: &Path, name: &str, got: &[usize], want: &[usize]) -> Result<()> {
    if got == want {
        return Ok(());
    }
    let message = format!("tensor `{name}` has shape {got:?}, expected {want:?}");
    Err(invalid_at(Some(path), name, &message))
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

#[cfg(test)]
mod tests {
    use super::*;
    use ocelotl_kernels::CpuKernelBackend;

    fn quantized(tensor_type: GgmlTensorType, outputs: usize, seed: u8) -> GgufMatrix {
        let (kind, block, inputs) = match tensor_type {
            GgmlTensorType::Q8_0 => (NativeProjectionKind::Q8_0, Q8_0_BLOCK_BYTES, QK8_0),
            _ => (NativeProjectionKind::Q4K, GGML_Q4_K_BLOCK_BYTES, 256),
        };
        // Any bytes are weights, but a scale of these is a finite half.
        let data =
            (0..outputs * block).map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed) & 0x3f);
        let raw = LoadedGgufKQuantTensorBytes {
            name: "w".to_string(),
            shape: vec![inputs, outputs],
            tensor_type,
            data: data.collect(),
        };
        GgufMatrix::Quantized(kind, GgufQuantizedRows::new(raw).unwrap())
    }

    fn dense(outputs: usize, seed: f32) -> GgufMatrix {
        GgufMatrix::Dense {
            input_features: 32,
            output_features: outputs,
            values: (0..32 * outputs).map(|i| (i as f32 + seed).sin()).collect(),
        }
    }

    /// One of several matrices in one tensor, as an expert's: in every format, and not
    /// only the first.
    #[test]
    fn a_part_of_the_outputs_is_that_part_of_the_product() {
        use GgmlTensorType::{Q4K, Q8_0};
        let kernels = CpuKernelBackend::scalar();
        for (matrix, inputs) in [
            (dense(6, 2.0), 32),
            (quantized(Q8_0, 6, 1), 32),
            (quantized(Q4K, 6, 3), 256),
        ] {
            let x: Vec<f32> = (0..2 * inputs).map(|i| (i as f32 * 0.7).cos()).collect();
            let all = matrix.project(&kernels, &x, 2).unwrap();
            assert!(all[0] != all[2] && all[2] != all[4], "the parts are alike");
            for part in [0..2, 2..4, 4..6, 1..6] {
                let got = matrix.project_to(&kernels, &x, 2, part.clone()).unwrap();
                let rows = all.chunks_exact(6);
                let want: Vec<f32> = rows.flat_map(|row| row[part.clone()].to_vec()).collect();
                assert_eq!(got, want, "{part:?} of {inputs} -> 6");
            }
        }
    }

    #[test]
    fn joined_matrices_give_their_products_side_by_side() {
        use GgmlTensorType::{Q4K, Q8_0};
        let kernels = CpuKernelBackend::scalar();
        for (a, b, inputs) in [
            (dense(3, 0.0), dense(5, 9.0), 32),
            (quantized(Q8_0, 3, 1), quantized(Q8_0, 2, 5), 32),
            (quantized(Q4K, 2, 3), quantized(Q4K, 4, 11), 256),
        ] {
            let x: Vec<f32> = (0..2 * inputs).map(|i| (i as f32 * 0.7).cos()).collect();
            let both = GgufMatrix::joined(&[&a, &b]).unwrap().unwrap();
            let got = both.project(&kernels, &x, 2).unwrap();
            let (a, b) = (
                a.project(&kernels, &x, 2).unwrap(),
                b.project(&kernels, &x, 2).unwrap(),
            );
            let rows = a.chunks_exact(a.len() / 2).zip(b.chunks_exact(b.len() / 2));
            let want: Vec<f32> = rows.flat_map(|(a, b)| [a, b].concat()).collect();
            assert!(want.iter().all(|x| x.is_finite() && *x != 0.0));
            assert_eq!(got, want);
        }
        let mixed = [&dense(3, 0.0), &quantized(Q8_0, 3, 1)];
        assert!(GgufMatrix::joined(&mixed).unwrap().is_none());
        assert!(GgufMatrix::joined(&[]).unwrap().is_none());
    }
}
