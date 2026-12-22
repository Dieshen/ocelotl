//! GGUF-packed linear weights on the GPU.
//!
//! The raw block bytes stay resident; each call unpacks the matrix into a
//! transient f32 buffer and runs the ordinary linear kernel on it. The loader's
//! `GgufQuantizedRows` is the reference for the block formats, held to this by
//! `ocelotl-models`' `packed_linear_gpu` test.

use cubecl::prelude::*;
use ocelotl_core::Result;

use super::{
    CubeClKernelBackend, GpuDevice, GpuRuntime, WgpuDeviceBuffer, cubecl_wgpu_err,
    launch_linear_out_by_in_kernel,
};
use crate::DeviceLinear;

const UNPACK_THREADS: u32 = 256;

/// A block format the GPU can unpack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedFormat {
    Q4K,
    Q6K,
    Q8_0,
}

impl PackedFormat {
    fn block_elements(self) -> usize {
        match self {
            Self::Q4K | Self::Q6K => 256,
            Self::Q8_0 => 32,
        }
    }

    fn block_bytes(self) -> usize {
        match self {
            Self::Q4K => 144,
            Self::Q6K => 210,
            Self::Q8_0 => 34,
        }
    }

    /// `DeviceLinear::kind` of a weight placed in this format.
    pub fn kind(self) -> &'static str {
        match self {
            Self::Q4K => "gpu-packed-q4_k",
            Self::Q6K => "gpu-packed-q6_k",
            Self::Q8_0 => "gpu-packed-q8_0",
        }
    }
}

pub(super) struct PackedWeight {
    client: ComputeClient<GpuRuntime>,
    handle: cubecl::server::Handle,
    words: usize,
    format: PackedFormat,
}

impl CubeClKernelBackend {
    /// Keep a GGUF block-quantized `[out_features][in_features]` matrix packed
    /// on the device. Run it with `linear_placed_d`.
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
        let mut bytes = data.to_vec();
        bytes.resize(data.len().next_multiple_of(4), 0);
        let client = GpuRuntime::client(&GpuDevice::default());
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
            },
        ))
    }
}

#[cube]
fn byte_at(data: &Array<u32>, index: usize) -> u32 {
    (data[index / 4] >> ((index as u32 % 4) * 8)) & 0xff
}

/// Sign-extend the low 8 bits.
#[cube]
fn signed_byte(value: u32) -> f32 {
    f32::cast_from(value) - f32::cast_from((value >> 7) * 256)
}

/// The IEEE half at byte `index`, as f32. Block scales are finite.
#[cube]
fn half_at(data: &Array<u32>, index: usize) -> f32 {
    let bits = byte_at(data, index) | (byte_at(data, index + 1) << 8);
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

#[cube(launch_unchecked)]
fn unpack_q4_k(data: &Array<u32>, out: &mut Array<f32>) {
    let pos = ABSOLUTE_POS;
    if pos >= out.len() {
        terminate!();
    }
    let base = pos / 256 * 144;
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
    let packed = byte_at(data, base + 16 + i / 64 * 32 + i % 32);
    let quant = (packed >> ((group as u32 % 2) * 4)) & 0x0f;
    out[pos] = half_at(data, base) * f32::cast_from(scale) * f32::cast_from(quant)
        - half_at(data, base + 2) * f32::cast_from(min);
}

#[cube(launch_unchecked)]
fn unpack_q6_k(data: &Array<u32>, out: &mut Array<f32>) {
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
    out[pos] = half_at(data, base + 208) * scale * (f32::cast_from(quant) - 32.0);
}

#[cube(launch_unchecked)]
fn unpack_q8_0(data: &Array<u32>, out: &mut Array<f32>) {
    let pos = ABSOLUTE_POS;
    if pos >= out.len() {
        terminate!();
    }
    let base = pos / 32 * 34;
    out[pos] = half_at(data, base) * signed_byte(byte_at(data, base + 2 + pos % 32));
}

/// Workgroups covering `total` cells with at most 65,535 per axis.
fn unpack_count(total: usize) -> Result<CubeCount> {
    let groups = u32::try_from(total.div_ceil(UNPACK_THREADS as usize))
        .map_err(|_| cubecl_wgpu_err("packed linear is too large to dispatch"))?;
    let x = groups.min(65_535);
    Ok(CubeCount::Static(x, groups.div_ceil(x), 1))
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
    let client = &weight.client;
    let elements = in_features * out_features;
    let dense = client.empty(elements * size_of::<f32>());
    let count = unpack_count(elements)?;
    let dim = CubeDim::new_1d(UNPACK_THREADS);
    // SAFETY: both lengths are the allocated lengths, and every kernel
    // terminates past `out.len()`; the block count was checked at placement.
    unsafe {
        let packed = ArrayArg::from_raw_parts(weight.handle.clone(), weight.words);
        let out = ArrayArg::from_raw_parts(dense.clone(), elements);
        match weight.format {
            PackedFormat::Q4K => {
                unpack_q4_k::launch_unchecked::<GpuRuntime>(client, count, dim, packed, out)
            }
            PackedFormat::Q6K => {
                unpack_q6_k::launch_unchecked::<GpuRuntime>(client, count, dim, packed, out)
            }
            PackedFormat::Q8_0 => {
                unpack_q8_0::launch_unchecked::<GpuRuntime>(client, count, dim, packed, out)
            }
        }
    }
    let (bias, bias_len, has_bias) = match bias_buf {
        Some(b) => (b.clone_handle(), b.len_f32, true),
        None => (
            client.create_from_slice(f32::as_bytes(&[0.0_f32])),
            1,
            false,
        ),
    };
    let output = client.empty(rows * out_features * size_of::<f32>());
    launch_linear_out_by_in_kernel::<GpuRuntime>(
        client,
        x_buf.clone_handle(),
        rows * in_features,
        dense,
        elements,
        bias,
        bias_len,
        has_bias,
        output.clone(),
        rows * out_features,
        rows,
        in_features,
        out_features,
    )?;
    *out_buf
        .handle
        .lock()
        .expect("WgpuDeviceBuffer handle mutex poisoned") = output;
    Ok(())
}
