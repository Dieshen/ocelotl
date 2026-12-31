//! What every model from a GGUF shares on the GPU: its weights, as the file packs them,
//! the rows of its embedding table and the logits its output matrix makes.

use std::sync::atomic::{AtomicU64, Ordering};

use ocelotl_core::{InvalidRequestError, OcelotlError, Result, RuntimeError, TokenId};
use ocelotl_kernels::cubecl_backend::{
    ExpertsWeight, PackedFormat, Precision, RowsWeight, TOP_GROUP, best_of, top_of,
};
use ocelotl_kernels::rope::rope_tables_ggml;
use ocelotl_kernels::{CubeClKernelBackend, DeviceLinear, DeviceTensor, KernelBackend};
use ocelotl_loader::{GgmlTensorType, GgufQuantizedRows};
use rayon::prelude::*;

use super::{GgufMatrix, NativeProjectionKind, invalid};

/// The output matrix is unpacked this many token rows at a time, so its
/// transient dense form stays a fraction of the whole table.
const LM_HEAD_ROWS: usize = 32_768;
/// Up to this many rows, all parts of the output matrix run before any is read,
/// all layers are queued at once, and embeddings are unpacked on the CPU.
pub(crate) const FEW_ROWS: usize = 8;
/// Layers of more rows than that queued before waiting for the GPU.
const LAYERS_QUEUED: usize = 7;
/// Logits one CPU task takes.
pub(crate) const HOST_CHUNK: usize = 8192;
/// The parts of the output matrix end where a group of `group_tops_d` and
/// `group_bests_d` does, so that the groups of all parts are those of the whole row.
const _: () = assert!(LM_HEAD_ROWS % TOP_GROUP == 0);

/// One weight matrix, `[out][in]`.
pub(crate) enum Projection {
    /// As the file packs it.
    Packed(DeviceLinear),
    /// What the file stores unpacked, in f32 and not in f16 on tensor cores, or
    /// in its own bf16.
    /// Gemma4's per-layer gate is one, and it reads the hidden state before any
    /// normalization, where nothing holds values below f16's 65,504.
    Dense(RowsWeight),
}

impl Projection {
    pub(crate) fn out_features(&self) -> usize {
        match self {
            Self::Packed(w) => w.out_features(),
            Self::Dense(w) => w.out_features(),
        }
    }

    /// Place a matrix of the file. `round` lets prompts multiply it in signed bytes.
    pub(crate) fn place(b: &CubeClKernelBackend, matrix: &GgufMatrix, round: bool) -> Result<Self> {
        Ok(match matrix {
            GgufMatrix::Quantized(kind, table) => {
                let (format, data) = (packed_format(kind), table.bytes());
                let (outputs, inputs) = (table.row_count(), table.row_len());
                Self::Packed(if round {
                    b.place_rounded_linear(format, data, outputs, inputs)?
                } else {
                    b.place_packed_linear(format, data, outputs, inputs)?
                })
            }
            GgufMatrix::Dense {
                input_features,
                output_features,
                values,
            } => Self::Dense(b.place_rows_weight(
                values,
                *input_features,
                *output_features,
                Precision::F32,
            )?),
        })
    }
}

impl<'a> From<&'a Projection> for ExpertsWeight<'a> {
    fn from(matrix: &'a Projection) -> Self {
        match matrix {
            Projection::Packed(w) => Self::Packed(w),
            Projection::Dense(w) => Self::Dense(w),
        }
    }
}

/// Matrices with the same inputs whose outputs are wanted side by side.
pub(crate) enum Joined {
    /// In one format, as one matrix: one launch for all of them.
    One(Projection),
    Each(Vec<Projection>),
}

impl Joined {
    pub(crate) fn place(
        b: &CubeClKernelBackend,
        matrices: &[&GgufMatrix],
        round: bool,
    ) -> Result<Self> {
        Ok(match GgufMatrix::joined(matrices)? {
            Some(matrix) => Self::One(Projection::place(b, &matrix, round)?),
            None => {
                let each = matrices.iter().map(|m| Projection::place(b, m, round));
                Self::Each(each.collect::<Result<_>>()?)
            }
        })
    }

    /// `[rows][outputs of the first, of the second, ...]`.
    pub(crate) fn project(
        &self,
        b: &CubeClKernelBackend,
        x: &DeviceTensor,
        rows: usize,
    ) -> Result<DeviceTensor> {
        let parts = match self {
            Self::One(matrix) => return project(b, x, rows, matrix),
            Self::Each(parts) => parts,
        };
        let stride = parts.iter().map(Projection::out_features).sum();
        let out = b.alloc(rows * stride)?;
        let mut first = 0;
        for part in parts {
            let width = part.out_features();
            b.paste_columns_d(&project(b, x, rows, part)?, width, &out, stride, first)?;
            first += width;
        }
        Ok(out)
    }
}

pub(crate) fn not_finite() -> OcelotlError {
    OcelotlError::Runtime(RuntimeError {
        message: "the GPU pass produced logits that are not finite".to_string(),
    })
}

pub(crate) fn unsupported(what: &str) -> OcelotlError {
    invalid("gguf.device", &format!("{what} has no GPU placement"))
}

pub(crate) fn packed_format(kind: &NativeProjectionKind) -> PackedFormat {
    match kind {
        NativeProjectionKind::Q4K => PackedFormat::Q4K,
        NativeProjectionKind::Q5K => PackedFormat::Q5K,
        NativeProjectionKind::Q6K => PackedFormat::Q6K,
        NativeProjectionKind::Q8_0 => PackedFormat::Q8_0,
    }
}

/// Place an output matrix, `data` being its rows of `inputs` values, in the parts that
/// [`output_logits`] takes one after the other.
pub(crate) fn place_output(
    b: &CubeClKernelBackend,
    kind: &NativeProjectionKind,
    data: &[u8],
    outputs: usize,
    inputs: usize,
) -> Result<Vec<Projection>> {
    let row_bytes = data.len() / outputs;
    data.chunks(LM_HEAD_ROWS * row_bytes)
        .map(|rows| {
            let outputs = rows.len() / row_bytes;
            b.place_packed_linear(packed_format(kind), rows, outputs, inputs)
                .map(Projection::Packed)
        })
        .collect()
}

/// `x` through `w`. Activations are not rounded to 8 bits first, as llama.cpp's
/// CPU does: without it Gemma4's Q8_0 logits are closer to the original model's
/// (docs/validation/parity.md, "Q8_0 against the original model").
pub(crate) fn project(
    b: &CubeClKernelBackend,
    x: &DeviceTensor,
    rows: usize,
    w: &Projection,
) -> Result<DeviceTensor> {
    let out = b.alloc(rows * w.out_features())?;
    match w {
        Projection::Packed(w) => b.linear_placed_d(x, rows, w, None, &out)?,
        Projection::Dense(w) => b.linear_rows_d(x, w, &out)?,
    }
    Ok(out)
}

/// `x` through each of `weights`, sharing what they all do to it first.
pub(crate) fn project_each(
    b: &CubeClKernelBackend,
    x: &DeviceTensor,
    rows: usize,
    weights: &[&Projection],
) -> Result<Vec<DeviceTensor>> {
    let packed: Option<Vec<_>> = weights
        .iter()
        .map(|w| match w {
            Projection::Packed(w) => Some(w),
            Projection::Dense(_) => None,
        })
        .collect();
    match packed {
        Some(packed) => b.linear_placed_each_d(x, rows, &packed),
        None => weights.iter().map(|w| project(b, x, rows, w)).collect(),
    }
}

/// The logits of the `scored` rows of `normed`, a row of `vocab` each, from the parts of
/// the output matrix in `head`.
pub(crate) fn output_logits(
    b: &CubeClKernelBackend,
    head: &[Projection],
    normed: &DeviceTensor,
    scored: usize,
    vocab: usize,
) -> Result<Vec<f32>> {
    // Waiting for each part before asking for the next leaves the GPU idle,
    // but the parts of many rows are too big to hold together.
    let together = if scored <= FEW_ROWS { head.len() } else { 1 };
    gather_logits(scored, vocab, |take| {
        for parts in head.chunks(together) {
            let queued: Vec<_> = parts
                .iter()
                .map(|part| project(b, normed, scored, part))
                .collect::<Result<_>>()?;
            b.read_each_d(&queued, &mut *take)?;
        }
        Ok(())
    })
}

/// The logits of `scored` rows, from the parts of the output matrix that
/// `read` passes on in order.
pub(crate) fn gather_logits(
    scored: usize,
    vocab: usize,
    read: impl FnOnce(&mut dyn FnMut(usize, &[f32])) -> Result<()>,
) -> Result<Vec<f32>> {
    let mut logits = vec![0.0_f32; scored * vocab];
    let mut column = 0;
    read(&mut |_, values| {
        let width = values.len() / scored;
        logits
            .par_chunks_mut(vocab)
            .zip(values.par_chunks(width))
            .for_each(|(row, part)| row[column..column + width].copy_from_slice(part));
        column += width;
    })?;
    // An activation past f16's range turns into NaN here and nowhere sooner.
    // In chunks: one value at a time costs more to hand out than to compute.
    let finite = |part: &[f32]| part.iter().all(|logit| logit.is_finite());
    if !logits.par_chunks(HOST_CHUNK).all(finite) {
        return Err(not_finite());
    }
    Ok(logits)
}

/// Every part of the logits of one row, on the device.
pub(crate) fn queue_logits(
    b: &CubeClKernelBackend,
    head: &[Projection],
    normed: &DeviceTensor,
) -> Result<Vec<DeviceTensor>> {
    head.iter()
        .map(|part| project(b, normed, 1, part))
        .collect()
}

/// The largest of each group of those logits.
pub(crate) fn tops(b: &CubeClKernelBackend, logits: &[DeviceTensor]) -> Result<Vec<DeviceTensor>> {
    logits.iter().map(|part| b.group_tops_d(part)).collect()
}

/// The largest logit of a row and its token, the first of equals, from its `tops`.
pub(crate) fn read_top(b: &CubeClKernelBackend, tops: &[DeviceTensor]) -> Result<(TokenId, f32)> {
    let mut groups = Vec::new();
    b.read_each_d(tops, |_, part| groups.extend_from_slice(part))?;
    let (at, logit) = top_of(&groups).ok_or_else(not_finite)?;
    Ok((TokenId(at as u32), logit))
}

/// The `keep` largest logits of a row and their tokens, from all of them on the device.
pub(crate) fn read_best(
    b: &CubeClKernelBackend,
    logits: &[DeviceTensor],
    keep: usize,
) -> Result<Vec<(TokenId, f32)>> {
    let bests = logits
        .iter()
        .map(|part| b.group_bests_d(part, keep))
        .collect::<Result<Vec<_>>>()?;
    let mut groups = Vec::new();
    b.read_each_d(&bests, |_, part| groups.extend_from_slice(part))?;
    let best = best_of(&groups, keep).ok_or_else(not_finite)?;
    let tokens = best.into_iter();
    Ok(tokens
        .map(|(at, logit)| (TokenId(at as u32), logit))
        .collect())
}

/// Whether [`read_best`] can keep so many. Ask before a cache takes the tokens.
pub(crate) fn check_keep(keep: usize) -> Result<()> {
    if (1..=TOP_GROUP).contains(&keep) {
        return Ok(());
    }
    Err(OcelotlError::InvalidRequest(InvalidRequestError {
        field: "keep".to_string(),
        message: format!("{keep} tokens, of 1 to {TOP_GROUP}"),
    }))
}

/// How a cache takes a single token.
pub(crate) enum Step<R> {
    /// Launch by launch.
    Launched,
    /// The same, to be recorded after this many more.
    RecordAfter(usize),
    Recorded(Box<R>),
    /// Launch by launch, because recording or replaying it failed.
    Refused(String),
}

/// Single tokens a cache takes before the step is recorded, which costs about
/// two more: a caller that asks for one token does not pay that.
const LAUNCHED_STEPS: usize = 1;

impl<R> Step<R> {
    pub(crate) fn to_be_recorded() -> Self {
        Self::RecordAfter(LAUNCHED_STEPS)
    }

    /// Whether single tokens are replayed by now, or why they cannot be.
    pub(crate) fn replays(&self) -> std::result::Result<bool, &str> {
        match self {
            Self::Launched | Self::RecordAfter(_) => Ok(false),
            Self::Recorded(_) => Ok(true),
            Self::Refused(error) => Err(error),
        }
    }
}

/// A number that no other model of this process has: a recording reads the weights of
/// the one it was made with.
pub(crate) fn new_model_id() -> u64 {
    static MODELS_PLACED: AtomicU64 = AtomicU64::new(0);
    MODELS_PLACED.fetch_add(1, Ordering::Relaxed)
}

/// Keep the GPU's queue short after layer `index` of a pass over `rows`.
pub(crate) fn limit_queue(b: &CubeClKernelBackend, index: usize, rows: usize) -> Result<()> {
    if rows > FEW_ROWS && (index + 1) % LAYERS_QUEUED == 0 {
        b.drain_long_queue()?;
    }
    Ok(())
}

#[derive(Clone)]
pub(crate) struct RopeTables {
    pub(crate) cos: DeviceTensor,
    pub(crate) sin: DeviceTensor,
}

/// Cosines and sines of consecutive positions on the host, `[positions][width / 2]`.
pub(crate) struct HostRope {
    pub(crate) half: usize,
    pub(crate) cos: Vec<f32>,
    pub(crate) sin: Vec<f32>,
}

impl HostRope {
    /// For the `width` values of a head that turn.
    pub(crate) fn new(
        width: usize,
        positions: std::ops::Range<usize>,
        theta: f32,
        factors: Option<&[f32]>,
    ) -> Result<Self> {
        let (cos, sin) = rope_tables_ggml(width, positions, theta, factors)?;
        Ok(Self {
            half: width / 2,
            cos,
            sin,
        })
    }

    /// The tables of `rows` positions after the first `past` of these.
    pub(crate) fn upload(
        &self,
        b: &CubeClKernelBackend,
        past: usize,
        rows: usize,
    ) -> Result<RopeTables> {
        let here = past * self.half..(past + rows) * self.half;
        Ok(RopeTables {
            cos: b.upload(&self.cos[here.clone()])?,
            sin: b.upload(&self.sin[here])?,
        })
    }
}

pub(crate) fn row_format(table: &GgufQuantizedRows) -> Result<PackedFormat> {
    match table.tensor_type() {
        GgmlTensorType::Q4K => Ok(PackedFormat::Q4K),
        GgmlTensorType::Q5K => Ok(PackedFormat::Q5K),
        GgmlTensorType::Q6K => Ok(PackedFormat::Q6K),
        GgmlTensorType::Q8_0 => Ok(PackedFormat::Q8_0),
        other => Err(unsupported(&format!("an embedding table of {other:?}"))),
    }
}

/// The tokens' rows of a packed embedding table on the host, times `scale`.
pub(crate) fn scaled_values(
    table: &GgufQuantizedRows,
    tokens: &[TokenId],
    scale: f32,
) -> Result<Vec<f32>> {
    let mut values = Vec::with_capacity(tokens.len() * table.row_len());
    for token in tokens {
        table.dequantize_row_into(token.0 as usize, &mut values)?;
    }
    values.iter_mut().for_each(|v| *v *= scale);
    Ok(values)
}

/// The tokens' rows of a packed embedding table, times `scale`. Many travel
/// packed: unpacked, those of 1,024 tokens are 55 MB and took 25 ms to upload.
/// A few are unpacked here, which saves a written token two launches.
pub(crate) fn scaled_rows(
    b: &CubeClKernelBackend,
    table: &GgufQuantizedRows,
    tokens: &[TokenId],
    scale: f32,
) -> Result<DeviceTensor> {
    if tokens.len() <= FEW_ROWS {
        return b.upload(&scaled_values(table, tokens, scale)?);
    }
    let row_len = table.byte_len() / table.row_count();
    let len = row_len * tokens.len();
    // `upload_packed` adds up to 7 bytes, which should not move the rest.
    let mut packed = Vec::with_capacity(len + 7);
    packed.resize(len, 0);
    packed
        .par_chunks_mut(row_len)
        .zip(tokens)
        .try_for_each(|(row, token)| -> Result<()> {
            row.copy_from_slice(table.row_bytes(token.0 as usize)?);
            Ok(())
        })?;
    let values = tokens.len() * table.row_len();
    b.upload_packed(row_format(table)?, packed, values, scale)
}
