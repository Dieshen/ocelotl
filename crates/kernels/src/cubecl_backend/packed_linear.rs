//! GGUF-packed linear weights on the GPU.
//!
//! The raw block bytes stay resident. A few rows are multiplied straight from
//! them (`packed_rows`); for more, each call unpacks the matrix into a transient
//! buffer and runs the ordinary linear kernel on it: f16 on tensor
//! cores where the device has them, else f32. f16 needs activations below
//! 65,504; place with [`CubeClKernelBackend::without_cmma`] where they are not.
//! Weights placed with [`CubeClKernelBackend::place_rounded_linear`] multiply in
//! signed bytes instead, on tensor cores where `int8_linear` can and with the
//! integer dot instruction on Vulkan and ROCm devices without any. The loader's
//! `GgufQuantizedRows` is the reference for the block formats, held to this by
//! `ocelotl-models`' `packed_linear_gpu` test.

use std::sync::Mutex;

use cubecl::prelude::*;
use cubecl_environment::bytes::Bytes;
use ocelotl_core::Result;

use super::decoder_ops::{cell_count, cell_dim};
use super::encoder_ops::{
    Precision, RowsWeight, has_byte_dot, round_rows, run_linear_dot, run_linear_rows,
};
use super::int8_linear::{self, GROUP, Rounded, WEIGHT_BLOCK};
use super::packed_rows::run_packed_rows;
use super::{
    CmmaF16Weight, CubeClKernelBackend, WgpuDeviceBuffer, cmma_f16_fits, cubecl_wgpu_err,
    gpu_device, run_linear_cmma_f16, run_linear_d_wgpu,
};
use crate::{DeviceLinear, DeviceTensor, KernelBackend};

/// A block format the GPU can unpack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedFormat {
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
}

impl PackedFormat {
    fn block_elements(self) -> usize {
        match self {
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
            Self::Q8_0 => 32,
        }
    }

    fn block_bytes(self) -> usize {
        match self {
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8_0 => 34,
        }
    }

    /// Weights of a row that a thread of `packed_rows` takes at a time.
    pub(super) fn unit(self) -> usize {
        match self {
            Self::Q4K | Self::Q5K => 32,
            Self::Q6K => 64,
            Self::Q8_0 => 8,
        }
    }

    /// Bits of a weight, for the formats whose products can run in signed bytes.
    fn rounded_bits(self) -> Option<usize> {
        match self {
            Self::Q4K => Some(4),
            Self::Q5K => Some(5),
            Self::Q6K => Some(6),
            Self::Q8_0 => None,
        }
    }

    /// `DeviceLinear::kind` of a weight placed in this format.
    pub fn kind(self) -> &'static str {
        match self {
            Self::Q4K => "gpu-packed-q4_k",
            Self::Q5K => "gpu-packed-q5_k",
            Self::Q6K => "gpu-packed-q6_k",
            Self::Q8_0 => "gpu-packed-q8_0",
        }
    }
}

pub(super) struct PackedWeight {
    pub(super) client: Client,
    pub(super) handle: cubecl::server::Handle,
    pub(super) words: usize,
    pub(super) format: PackedFormat,
    /// Multiply in f16 on tensor cores rather than in f32.
    tensor_core: bool,
    /// Multiply in signed bytes, each block of the weights in one of these
    /// scales.
    block_scales: Option<cubecl::server::Handle>,
}

impl CubeClKernelBackend {
    /// Keep a GGUF block-quantized `[out_features][in_features]` matrix packed
    /// on the device. Run it with `linear_placed_d`, in f16 on tensor cores
    /// unless this backend is `without_cmma` or the device lacks them.
    pub fn place_packed_linear(
        &self,
        format: PackedFormat,
        data: &[u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<DeviceLinear> {
        let elements = format.block_elements();
        if in_features == 0 || out_features == 0 || in_features % elements != 0 {
            return Err(cubecl_wgpu_err(format!(
                "place_packed_linear: {out_features}x{in_features} is not whole {format:?} rows"
            )));
        }
        let expected = (in_features / elements)
            .checked_mul(format.block_bytes())
            .and_then(|row| row.checked_mul(out_features));
        if expected != Some(data.len()) {
            return Err(cubecl_wgpu_err(format!(
                "place_packed_linear: {} bytes for a {out_features}x{in_features} {format:?} matrix, expected {expected:?}",
                data.len()
            )));
        }
        let bytes = whole_words(data.to_vec());
        let client = gpu_device().client();
        let tensor_core = self.allow_cmma && cmma_f16_fits(&client, out_features, in_features);
        let handle = client.create_from_slice(&bytes);
        Ok(DeviceLinear::backend(
            format.kind(),
            out_features,
            in_features,
            PackedWeight {
                client,
                handle,
                words: bytes.len() / 4,
                format,
                tensor_core,
                block_scales: None,
            },
        ))
    }

    /// [`Self::place_packed_linear`], for a weight whose products of more than 8
    /// rows may round it and its inputs to signed bytes. That is faster on CUDA,
    /// and with the integer dot instruction on Vulkan and ROCm devices without
    /// tensor cores. [`Self::rounds_inputs`] tells whether this one's do.
    /// Elsewhere, for Q8_0, for Q5_K on
    /// CUDA, and on a backend `without_cmma`, it is placed as ever.
    pub fn place_rounded_linear(
        &self,
        format: PackedFormat,
        data: &[u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<DeviceLinear> {
        let placed = self.place_packed_linear(format, data, out_features, in_features)?;
        let Some(bits) = format.rounded_bits() else {
            return Ok(placed);
        };
        let weight: &PackedWeight = placed.backend_data().expect("just placed");
        let tensor_cores = int8_linear::fits(&weight.client, out_features, in_features);
        // CUDA has tensor cores for everything the models here place.
        let dot =
            has_byte_dot(&weight.client) && weight.client.name() != "cuda" && !weight.tensor_core;
        // Q5_K in signed bytes fails the logit gate on CUDA, where 64 inputs share a
        // scale (docs/validation/parity.md, Qwen3.5), and passes it with 32.
        let tensor_cores = tensor_cores && format != PackedFormat::Q5K;
        if !self.allow_cmma || !(tensor_cores || dot) {
            return Ok(placed);
        }
        let blocks = out_features * in_features / WEIGHT_BLOCK;
        let data = (weight.handle.clone(), weight.words);
        let weight = PackedWeight {
            client: weight.client.clone(),
            handle: weight.handle.clone(),
            block_scales: Some(int8_linear::weight_scales(
                &weight.client,
                data,
                blocks,
                bits,
            )?),
            ..*weight
        };
        Ok(DeviceLinear::backend(
            format.kind(),
            out_features,
            in_features,
            weight,
        ))
    }

    /// Whether products of many rows with this weight round both to signed bytes:
    /// the inputs with one scale per 64 values on CUDA and per 32 elsewhere, the
    /// weights with one per 256.
    pub fn rounds_inputs(&self, weight: &DeviceLinear) -> bool {
        weight
            .backend_data::<PackedWeight>()
            .is_some_and(|w| w.block_scales.is_some())
    }

    /// `x` through each of `weights` in turn, as `linear_placed_d` without a
    /// bias. Inputs that have to be rounded are rounded once for all of them.
    pub fn linear_placed_each_d(
        &self,
        x: &DeviceTensor,
        rows: usize,
        weights: &[&DeviceLinear],
    ) -> Result<Vec<DeviceTensor>> {
        let mut rounded = None;
        weights
            .iter()
            .map(|weight| {
                let out = self.alloc(rows * weight.out_features())?;
                match weight.backend_data::<PackedWeight>() {
                    Some(w) if w.block_scales.is_some() && rows > FEW_ROWS => {
                        crate::validate_linear_placed_shapes(x, rows, weight, None, &out)?;
                        let op = "linear_placed_each_d";
                        let x = super::decoder_ops::resident(op, "x", x)?;
                        let out = super::decoder_ops::resident(op, "out", &out)?;
                        let shape = (rows, weight.in_features(), weight.out_features());
                        run_rounded(x, &mut rounded, w, shape, out)?;
                    }
                    _ => self.linear_placed_d(x, rows, weight, None, &out)?,
                }
                Ok(out)
            })
            .collect()
    }

    /// Upload `values` values as GGUF blocks and unpack them on the device to
    /// f32, times `scale`. For rows of a table that stays on the host: the
    /// blocks are a seventh of the f32 values' size or less, and most of the
    /// time of an upload is in copying it.
    pub fn upload_packed(
        &self,
        format: PackedFormat,
        data: Vec<u8>,
        values: usize,
        scale: f32,
    ) -> Result<DeviceTensor> {
        let blocks = values / format.block_elements();
        if values == 0
            || values % format.block_elements() != 0
            || blocks.checked_mul(format.block_bytes()) != Some(data.len())
        {
            return Err(cubecl_wgpu_err(format!(
                "upload_packed: {} bytes for {values} values of {format:?}",
                data.len()
            )));
        }
        let bytes = whole_words(data);
        let words = bytes.len() / 4;
        let client = gpu_device().client();
        let packed = PackedWeight {
            // Not from a slice: that copies it twice more, each time to new memory.
            handle: client.create(Bytes::from_bytes_vec(bytes)),
            client,
            words,
            format,
            tensor_core: false,
            block_scales: None,
        };
        let out = self.alloc(values)?;
        super::decoder_ops::resident("upload_packed", "out", &out)?
            .set_handle(unpack::<f32>(&packed, values, scale)?);
        Ok(out)
    }
}

/// `data` as whole `u32`s and one to spare: `packed_rows` reads four bytes from
/// any offset.
fn whole_words(mut data: Vec<u8>) -> Vec<u8> {
    data.resize(data.len().next_multiple_of(4) + 4, 0);
    data
}

/// Values one thread unpacks: those of one word of nibbles.
const LANES: usize = 4;

/// Four bytes from any byte offset.
#[cube]
pub(super) fn word_at(data: &[u32], byte: usize) -> u32 {
    let shift = (byte % 4) as u32 * 8;
    let low = data[byte / 4];
    if shift == 0 {
        low
    } else {
        (low >> shift) | (data[byte / 4 + 1] << (32 - shift))
    }
}

/// Byte `index` of the four in `word`.
#[cube]
pub(super) fn byte_of(word: u32, index: u32) -> u32 {
    (word >> (index * 8)) & 0xff
}

/// Sign-extend the low 8 bits.
#[cube]
pub(super) fn signed_byte(value: u32) -> f32 {
    f32::cast_from(value) - f32::cast_from((value >> 7) * 256)
}

/// The IEEE half in the low 16 bits, as f32. Block scales are finite.
#[cube]
pub(super) fn half_from_bits(bits: u32) -> f32 {
    let sign = (bits & 0x8000) << 16;
    let magnitude = bits & 0x7fff;
    if magnitude < 0x400 {
        // Subnormal half: a multiple of 2^-24.
        let value = f32::cast_from(magnitude) * 5.960_464_5e-8;
        if sign != 0 { -value } else { value }
    } else {
        f32::reinterpret(sign | ((magnitude << 13) + 0x3800_0000))
    }
}

/// The scale and the min of the 32 values of `group`, in the Q4_K or Q5_K block
/// that starts at word `base`.
#[cube]
pub(super) fn group_scale_and_min(data: &[u32], base: usize, group: u32) -> (f32, f32) {
    // ggml's packing: groups 4 to 7 have their top two bits in the spare bits of
    // the first four.
    let (first, second) = (data[base + 1], data[base + 2]);
    let mut scale = byte_of(first, group % 4) & 0x3f;
    let mut min = byte_of(second, group % 4) & 0x3f;
    if group >= 4 {
        let low = byte_of(data[base + 3], group % 4);
        scale = (low & 0x0f) | ((byte_of(first, group % 4) >> 6) << 4);
        min = (low >> 4) | ((byte_of(second, group % 4) >> 6) << 4);
    }
    let halves = data[base];
    (
        half_from_bits(halves & 0xffff) * f32::cast_from(scale),
        half_from_bits(halves >> 16) * f32::cast_from(min),
    )
}

/// Q4_K, or Q5_K with `fifth`, which keeps each value's fifth bit in 8 words
/// between the scales and the nibbles.
#[cube(launch_unchecked)]
fn unpack_q4_or_q5_k<F: Float, N: Size>(
    data: &[u32],
    out: &mut [Vector<F, N>],
    times: f32,
    #[comptime] fifth: bool,
) {
    let pos = ABSOLUTE_POS;
    if pos >= out.len() {
        terminate!();
    }
    let (words, nibbles) = comptime!(if fifth { (44usize, 12usize) } else { (36, 4) });
    let base = pos / 64 * words;
    let i = pos % 64;
    let group = (i / 8) as u32;
    let (scale, min) = group_scale_and_min(data, base, group);
    // Each 8 words hold 64 values: low nibbles first, then high nibbles.
    let packed = data[base + nibbles + i / 16 * 8 + i % 8] >> (group % 2 * 4);
    let mut fifths = 0u32;
    if fifth {
        // Bit `group` of the byte that the eight groups' i-th values share.
        fifths = data[base + 4 + i % 8] >> group;
    }
    let mut values = Vector::<F, N>::new(F::new(0.0));
    #[unroll]
    for lane in 0..LANES {
        let mut quant = byte_of(packed, lane as u32) & 0x0f;
        if fifth {
            quant |= (byte_of(fifths, lane as u32) & 1) << 4;
        }
        let value = scale * f32::cast_from(quant) - min;
        values.insert(lane, F::cast_from(value * times));
    }
    out[pos] = values;
}

#[cube(launch_unchecked)]
fn unpack_q6_k<F: Float, N: Size>(data: &[u32], out: &mut [Vector<F, N>], times: f32) {
    let pos = ABSOLUTE_POS;
    if pos >= out.len() {
        terminate!();
    }
    let base = pos / 64 * 210;
    let i = pos % 64;
    let half = i / 32;
    let byte = i % 8 * 4;
    // 0..4: which 32-value run of the 128-value half.
    let run = i % 32 / 8;
    let run_bits = run as u32;
    let lows = word_at(data, base + half * 64 + (run % 2) * 32 + byte) >> (run_bits / 2 * 4);
    let highs = word_at(data, base + 128 + half * 32 + byte) >> (run_bits * 2);
    let scale = signed_byte(word_at(data, base + 192 + i / 4) & 0xff);
    let scale = half_from_bits(word_at(data, base + 208) & 0xffff) * scale;
    let mut values = Vector::<F, N>::new(F::new(0.0));
    #[unroll]
    for lane in 0..LANES {
        let (low, high) = (byte_of(lows, lane as u32), byte_of(highs, lane as u32));
        let quant = (low & 0x0f) | ((high & 0x03) << 4);
        let value = scale * (f32::cast_from(quant) - 32.0);
        values.insert(lane, F::cast_from(value * times));
    }
    out[pos] = values;
}

#[cube(launch_unchecked)]
fn unpack_q8_0<F: Float, N: Size>(data: &[u32], out: &mut [Vector<F, N>], times: f32) {
    let pos = ABSOLUTE_POS;
    if pos >= out.len() {
        terminate!();
    }
    let base = pos / 8 * 34;
    let scale = half_from_bits(word_at(data, base) & 0xffff);
    let word = word_at(data, base + 2 + pos % 8 * 4);
    let mut values = Vector::<F, N>::new(F::new(0.0));
    #[unroll]
    for lane in 0..LANES {
        let value = scale * signed_byte(byte_of(word, lane as u32));
        values.insert(lane, F::cast_from(value * times));
    }
    out[pos] = values;
}

/// Unpack the whole matrix, times `times`, into a fresh `[out][in]` buffer of `F`.
fn unpack<F: Float + CubeElement>(
    weight: &PackedWeight,
    elements: usize,
    times: f32,
) -> Result<cubecl::server::Handle> {
    let client = &weight.client;
    let dense = client.empty(elements * size_of::<F>());
    // Every format has whole vectors of values to a block.
    let vectors = elements / LANES;
    let (count, dim) = (cell_count(vectors)?, cell_dim());
    // Lengths count single values, also where the kernel takes vectors.
    // SAFETY: both lengths are the allocated lengths, and every kernel
    // terminates past `out.len()`; the block count was checked at placement.
    unsafe {
        let packed = BufferArg::from_raw_parts(weight.handle.clone(), weight.words);
        let out = BufferArg::from_raw_parts(dense.clone(), elements);
        match weight.format {
            PackedFormat::Q4K => unpack_q4_or_q5_k::launch_unchecked::<F>(
                client, count, dim, LANES, packed, out, times, false,
            ),
            PackedFormat::Q5K => unpack_q4_or_q5_k::launch_unchecked::<F>(
                client, count, dim, LANES, packed, out, times, true,
            ),
            PackedFormat::Q6K => {
                unpack_q6_k::launch_unchecked::<F>(client, count, dim, LANES, packed, out, times)
            }
            PackedFormat::Q8_0 => {
                unpack_q8_0::launch_unchecked::<F>(client, count, dim, LANES, packed, out, times)
            }
        }
    }
    Ok(dense)
}

/// Up to this many rows the product reads the blocks directly. On an RTX 4080
/// SUPER that is faster at 8 rows and slower at 16, on CUDA and on Vulkan.
const FEW_ROWS: usize = 8;

/// `x · weight` in signed bytes. `rounded` is `x`, once something rounded it.
fn run_rounded(
    x: &WgpuDeviceBuffer,
    rounded: &mut Option<Rounded>,
    weight: &PackedWeight,
    (rows, k, width): (usize, usize, usize),
    out: &WgpuDeviceBuffer,
) -> Result<()> {
    let scales = weight.block_scales.clone().expect("a rounded weight");
    let bits = weight.format.rounded_bits().expect("a rounded weight");
    let client = &weight.client;
    let tensor_cores = int8_linear::fits(client, width, k);
    let group = if tensor_cores {
        GROUP
    } else {
        crate::q8_0::QK8_0
    };
    if rounded.as_ref().is_none_or(|x| x.group != group) {
        *rounded = Some(round_rows(x, group)?);
    }
    let x = rounded.clone().expect("just made");
    let bytes = int8_linear::weight_bytes(
        client,
        (weight.handle.clone(), weight.words),
        scales,
        width * k / WEIGHT_BLOCK,
        bits,
    )?;
    let shape = (rows, k, width);
    out.set_handle(if tensor_cores {
        int8_linear::run_gemm_i8(client, x, bytes, shape)?
    } else {
        run_linear_dot(client, x, bytes, WEIGHT_BLOCK, shape)?
    });
    Ok(())
}

pub(super) fn run_packed_linear(
    x_buf: &WgpuDeviceBuffer,
    rows: usize,
    weight: &PackedWeight,
    in_features: usize,
    out_features: usize,
    bias_buf: Option<&WgpuDeviceBuffer>,
    out_buf: &WgpuDeviceBuffer,
) -> Result<()> {
    if rows <= FEW_ROWS && bias_buf.is_none() && out_features <= 65_535 {
        return run_packed_rows(
            x_buf,
            rows,
            weight,
            in_features,
            out_features,
            None,
            out_buf,
        );
    }
    if weight.block_scales.is_some() && bias_buf.is_none() {
        let shape = (rows, in_features, out_features);
        return run_rounded(x_buf, &mut None, weight, shape, out_buf);
    }
    let elements = in_features * out_features;
    if weight.tensor_core {
        let dense = CmmaF16Weight {
            client: weight.client.clone(),
            handle: unpack::<half::f16>(weight, elements, 1.0)?,
        };
        return run_linear_cmma_f16(
            x_buf,
            rows,
            &dense,
            in_features,
            out_features,
            bias_buf,
            out_buf,
        );
    }
    if bias_buf.is_none() {
        let handle = unpack::<f32>(weight, elements, 1.0)?;
        let dense = RowsWeight::unpacked(handle, in_features, out_features, Precision::F32);
        return run_linear_rows(x_buf, &dense, rows, out_buf);
    }
    let dense = WgpuDeviceBuffer {
        client: weight.client.clone(),
        handle: Mutex::new(Some(unpack::<f32>(weight, elements, 1.0)?)),
        len_f32: elements,
    };
    run_linear_d_wgpu(
        x_buf,
        rows,
        in_features,
        &dense,
        out_features,
        bias_buf,
        out_buf,
    )
}
