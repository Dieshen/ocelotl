//! GGUF-packed linear weights on the GPU.
//!
//! The raw block bytes stay resident. A few rows are multiplied straight from
//! them (`packed_rows`); for more, each call unpacks the matrix into a transient
//! buffer and runs the ordinary linear kernel on it: f16 on tensor
//! cores where the device has them, else f32. f16 needs activations below
//! 65,504; place with [`CubeClKernelBackend::without_cmma`] where they are not.
//! The loader's
//! `GgufQuantizedRows` is the reference for the block formats, held to this by
//! `ocelotl-models`' `packed_linear_gpu` test.

use std::sync::Mutex;

use cubecl::prelude::*;
use ocelotl_core::Result;

use super::decoder_ops::{cell_count, cell_dim};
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
        let bytes = whole_words(data);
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
            },
        ))
    }

    /// Upload `values` values as GGUF blocks and unpack them on the device to
    /// f32, times `scale`. For rows of a table that stays on the host: the
    /// blocks are a seventh of the f32 values' size or less, and most of the
    /// time of an upload is in copying it.
    pub fn upload_packed(
        &self,
        format: PackedFormat,
        data: &[u8],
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
        let client = gpu_device().client();
        let packed = PackedWeight {
            handle: client.create_from_slice(&bytes),
            client,
            words: bytes.len() / 4,
            format,
            tensor_core: false,
        };
        let out = self.alloc(values)?;
        super::decoder_ops::resident("upload_packed", "out", &out)?
            .set_handle(unpack::<f32>(&packed, values, scale)?);
        Ok(out)
    }
}

/// `data` as whole `u32`s and one to spare: `packed_rows` reads four bytes from
/// any offset.
fn whole_words(data: &[u8]) -> Vec<u8> {
    let len = data.len().next_multiple_of(4) + 4;
    let mut bytes = Vec::with_capacity(len);
    bytes.extend_from_slice(data);
    bytes.resize(len, 0);
    bytes
}

#[cube]
fn byte_at(data: &[u32], index: usize) -> u32 {
    (data[index / 4] >> ((index as u32 % 4) * 8)) & 0xff
}

/// Sign-extend the low 8 bits.
#[cube]
pub(super) fn signed_byte(value: u32) -> f32 {
    f32::cast_from(value) - f32::cast_from((value >> 7) * 256)
}

/// The IEEE half at byte `index`, as f32.
#[cube]
fn half_at(data: &[u32], index: usize) -> f32 {
    half_from_bits(byte_at(data, index) | (byte_at(data, index + 1) << 8))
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

/// Q4_K, or Q5_K with `fifth`, which keeps each value's fifth bit in 32 bytes
/// between the scales and the nibbles.
#[cube(launch_unchecked)]
fn unpack_q4_or_q5_k<F: Float>(
    data: &[u32],
    out: &mut [F],
    times: f32,
    #[comptime] fifth: bool,
) {
    let pos = ABSOLUTE_POS;
    if pos >= out.len() {
        terminate!();
    }
    let (block, nibbles) = comptime!(if fifth { (176usize, 48usize) } else { (144, 16) });
    let base = pos / 256 * block;
    let i = pos % 256;
    let scales = base + 4;
    let group = i / 32;
    // Six-bit scale and min of this 32-value group (ggml's 12-byte packing).
    let mut scale = byte_at(data, scales + group) & 0x3f;
    let mut min = byte_at(data, scales + group + 4) & 0x3f;
    if group >= 4 {
        let low = byte_at(data, scales + group + 4);
        scale = (low & 0x0f) | ((byte_at(data, scales + group - 4) >> 6) << 4);
        min = (low >> 4) | ((byte_at(data, scales + group) >> 6) << 4);
    }
    // Each 32 bytes hold 64 values: low nibbles first, then high nibbles.
    let packed = byte_at(data, base + nibbles + i / 64 * 32 + i % 32);
    let mut quant = (packed >> ((group as u32 % 2) * 4)) & 0x0f;
    if fifth {
        // Bit `group` of the byte that the eight groups' i-th values share.
        quant |= ((byte_at(data, base + 16 + i % 32) >> group as u32) & 1) << 4;
    }
    let value = half_at(data, base) * f32::cast_from(scale) * f32::cast_from(quant)
        - half_at(data, base + 2) * f32::cast_from(min);
    out[pos] = F::cast_from(value * times);
}

#[cube(launch_unchecked)]
fn unpack_q6_k<F: Float>(data: &[u32], out: &mut [F], times: f32) {
    let pos = ABSOLUTE_POS;
    if pos >= out.len() {
        terminate!();
    }
    let base = pos / 256 * 210;
    let i = pos % 256;
    let half = i / 128;
    let lane = i % 32;
    // 0..4: which 32-value run of the 128-value half.
    let run = i % 128 / 32;
    let low = byte_at(data, base + half * 64 + (run % 2) * 32 + lane);
    let high = byte_at(data, base + 128 + half * 32 + lane);
    let run_bits = run as u32;
    let quant = ((low >> ((run_bits / 2) * 4)) & 0x0f) | (((high >> (run_bits * 2)) & 0x03) << 4);
    let scale = signed_byte(byte_at(data, base + 192 + i / 16));
    let value = half_at(data, base + 208) * scale * (f32::cast_from(quant) - 32.0);
    out[pos] = F::cast_from(value * times);
}

#[cube(launch_unchecked)]
fn unpack_q8_0<F: Float>(data: &[u32], out: &mut [F], times: f32) {
    let pos = ABSOLUTE_POS;
    if pos >= out.len() {
        terminate!();
    }
    let base = pos / 32 * 34;
    let value = half_at(data, base) * signed_byte(byte_at(data, base + 2 + pos % 32));
    out[pos] = F::cast_from(value * times);
}

/// Unpack the whole matrix, times `times`, into a fresh `[out][in]` buffer of `F`.
fn unpack<F: Float + CubeElement>(
    weight: &PackedWeight,
    elements: usize,
    times: f32,
) -> Result<cubecl::server::Handle> {
    let client = &weight.client;
    let dense = client.empty(elements * size_of::<F>());
    let (count, dim) = (cell_count(elements)?, cell_dim());
    // SAFETY: both lengths are the allocated lengths, and every kernel
    // terminates past `out.len()`; the block count was checked at placement.
    unsafe {
        let packed = BufferArg::from_raw_parts(weight.handle.clone(), weight.words);
        let out = BufferArg::from_raw_parts(dense.clone(), elements);
        match weight.format {
            PackedFormat::Q4K => {
                unpack_q4_or_q5_k::launch_unchecked::<F>(client, count, dim, packed, out, times, false)
            }
            PackedFormat::Q5K => {
                unpack_q4_or_q5_k::launch_unchecked::<F>(client, count, dim, packed, out, times, true)
            }
            PackedFormat::Q6K => {
                unpack_q6_k::launch_unchecked::<F>(client, count, dim, packed, out, times)
            }
            PackedFormat::Q8_0 => {
                unpack_q8_0::launch_unchecked::<F>(client, count, dim, packed, out, times)
            }
        }
    }
    Ok(dense)
}

/// Up to this many rows the product reads the blocks directly. On an RTX 4080
/// SUPER that is faster at 8 rows and slower at 16, on CUDA and on Vulkan.
const FEW_ROWS: usize = 8;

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
        return run_packed_rows(x_buf, rows, weight, in_features, out_features, out_buf);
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
