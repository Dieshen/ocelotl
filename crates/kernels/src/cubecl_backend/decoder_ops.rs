//! Device-resident decoder primitives: a scalar scale, alone and after an add.
//! `tests/decoder_ops_gpu.rs` holds these to the CPU. The rest of what a decoder
//! layer needs is in `encoder_ops`.

use cubecl::prelude::*;
use ocelotl_core::Result;

use super::{CubeClKernelBackend, WgpuDeviceBuffer, cubecl_wgpu_err, extract_wgpu_buf};
use crate::DeviceTensor;

const ELEMENT_THREADS: u32 = 256;

/// Workgroups of [`ELEMENT_THREADS`] covering `total` cells, at most 65,535 per
/// axis (the WebGPU limit). Kernels terminate past the output length.
pub(super) fn cell_count(total: usize) -> Result<CubeCount> {
    let groups = u32::try_from(total.div_ceil(ELEMENT_THREADS as usize))
        .map_err(|_| cubecl_wgpu_err("too many cells for one dispatch"))?;
    let x = groups.clamp(1, 65_535);
    Ok(CubeCount::Static(x, groups.div_ceil(x), 1))
}

pub(super) fn cell_dim() -> CubeDim {
    CubeDim::new_1d(ELEMENT_THREADS)
}

pub(super) fn resident<'a>(
    op: &str,
    name: &str,
    t: &'a DeviceTensor,
) -> Result<&'a WgpuDeviceBuffer> {
    extract_wgpu_buf(t)
        .ok_or_else(|| cubecl_wgpu_err(format!("{op}: {name} is not device-resident")))
}

pub(super) fn check_len(
    op: &str,
    name: &str,
    buf: &WgpuDeviceBuffer,
    expected: Option<usize>,
) -> Result<()> {
    if expected != Some(buf.len_f32) {
        return Err(cubecl_wgpu_err(format!(
            "{op}: {name} has {} values, expected {expected:?}",
            buf.len_f32
        )));
    }
    Ok(())
}

pub(super) fn swap(buf: &WgpuDeviceBuffer, handle: cubecl::server::Handle) {
    buf.set_handle(handle);
}

impl CubeClKernelBackend {
    /// Read `tensors` in one request and pass each one's index and values to
    /// `take`. One wait for the device in place of one for each tensor.
    pub fn read_each_d(
        &self,
        tensors: &[DeviceTensor],
        mut take: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        const OP: &str = "read_each_d";
        let buffers: Vec<_> = tensors
            .iter()
            .map(|tensor| resident(OP, "tensor", tensor))
            .collect::<Result<_>>()?;
        let Some(first) = buffers.first() else {
            return Ok(());
        };
        let handles = buffers.iter().map(|buffer| buffer.clone_handle()).collect();
        let read = first
            .client
            .read(handles)
            .map_err(|e| cubecl_wgpu_err(format!("{OP}: {e:?}")))?;
        if read.len() != buffers.len() {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {} tensors came back of {}",
                read.len(),
                buffers.len()
            )));
        }
        for (i, (bytes, buffer)) in read.iter().zip(&buffers).enumerate() {
            let values = f32::from_bytes(bytes);
            if values.len() != buffer.len_f32 {
                return Err(cubecl_wgpu_err(format!(
                    "{OP}: tensor {i} has {} values, expected {}",
                    values.len(),
                    buffer.len_f32
                )));
            }
            take(i, values);
        }
        Ok(())
    }

    /// `x *= alpha`.
    pub fn scale_inplace_d(&self, x: &DeviceTensor, alpha: f32) -> Result<()> {
        let x = resident("scale_inplace_d", "x", x)?;
        let n = x.len_f32;
        let out = x.client.empty(n * size_of::<f32>());
        // SAFETY: both lengths are the allocated ones; cells past them end early.
        unsafe {
            scale_kernel::launch_unchecked(
                &x.client,
                cell_count(n)?,
                cell_dim(),
                BufferArg::from_raw_parts(x.clone_handle(), n),
                BufferArg::from_raw_parts(out.clone(), n),
                alpha,
            );
        }
        swap(x, out);
        Ok(())
    }

    /// `x = (x + y) * alpha`.
    pub fn add_scale_inplace_d(
        &self,
        x: &DeviceTensor,
        y: &DeviceTensor,
        alpha: f32,
    ) -> Result<()> {
        const OP: &str = "add_scale_inplace_d";
        let (x, y) = (resident(OP, "x", x)?, resident(OP, "y", y)?);
        let n = x.len_f32;
        check_len(OP, "y", y, Some(n))?;
        let out = x.client.empty(n * size_of::<f32>());
        // SAFETY: the lengths are equal, and cells past them end early.
        unsafe {
            add_scale_kernel::launch_unchecked(
                &x.client,
                cell_count(n)?,
                cell_dim(),
                BufferArg::from_raw_parts(x.clone_handle(), n),
                BufferArg::from_raw_parts(y.clone_handle(), n),
                BufferArg::from_raw_parts(out.clone(), n),
                alpha,
            );
        }
        swap(x, out);
        Ok(())
    }
}

#[cube(launch_unchecked)]
fn scale_kernel(x: &[f32], out: &mut [f32], alpha: f32) {
    let i = ABSOLUTE_POS;
    if i >= out.len() {
        terminate!();
    }
    out[i] = x[i] * alpha;
}

#[cube(launch_unchecked)]
fn add_scale_kernel(x: &[f32], y: &[f32], out: &mut [f32], alpha: f32) {
    let i = ABSOLUTE_POS;
    if i >= out.len() {
        terminate!();
    }
    out[i] = (x[i] + y[i]) * alpha;
}
