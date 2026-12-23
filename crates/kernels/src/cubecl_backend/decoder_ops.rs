//! Device-resident decoder primitives: tanh GELU, a scalar scale and a
//! column-window multiply. `crate::mlp` is the reference for the GELU;
//! `tests/decoder_ops_gpu.rs` holds these to the CPU. Attention is
//! `attention_full_d` in `encoder_ops`.

use cubecl::prelude::*;
use ocelotl_core::Result;

use super::{CubeClKernelBackend, GpuRuntime, WgpuDeviceBuffer, cubecl_wgpu_err, extract_wgpu_buf};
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
    *buf.handle
        .lock()
        .expect("WgpuDeviceBuffer handle mutex poisoned") = handle;
}

impl CubeClKernelBackend {
    /// `x = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`.
    pub fn gelu_tanh_inplace_d(&self, x: &DeviceTensor) -> Result<()> {
        let x = resident("gelu_tanh_inplace_d", "x", x)?;
        let n = x.len_f32;
        let out = x.client.empty(n * size_of::<f32>());
        // SAFETY: both lengths are the allocated ones; cells past them end early.
        unsafe {
            gelu_tanh_kernel::launch_unchecked::<GpuRuntime>(
                &x.client,
                cell_count(n)?,
                cell_dim(),
                ArrayArg::from_raw_parts(x.clone_handle(), n),
                ArrayArg::from_raw_parts(out.clone(), n),
            );
        }
        swap(x, out);
        Ok(())
    }

    /// `x *= alpha`.
    pub fn scale_inplace_d(&self, x: &DeviceTensor, alpha: f32) -> Result<()> {
        let x = resident("scale_inplace_d", "x", x)?;
        let n = x.len_f32;
        let out = x.client.empty(n * size_of::<f32>());
        // SAFETY: as in `gelu_tanh_inplace_d`.
        unsafe {
            scale_kernel::launch_unchecked::<GpuRuntime>(
                &x.client,
                cell_count(n)?,
                cell_dim(),
                ArrayArg::from_raw_parts(x.clone_handle(), n),
                ArrayArg::from_raw_parts(out.clone(), n),
                alpha,
            );
        }
        swap(x, out);
        Ok(())
    }

    /// `x[row][c] *= table[row][offset + c]` for `x` of `[rows][width]` and a
    /// wider `table` of `[rows][stride]`.
    pub fn mul_columns_inplace_d(
        &self,
        x: &DeviceTensor,
        rows: usize,
        table: &DeviceTensor,
        stride: usize,
        offset: usize,
    ) -> Result<()> {
        const OP: &str = "mul_columns_inplace_d";
        let (x, table) = (resident(OP, "x", x)?, resident(OP, "table", table)?);
        let n = x.len_f32;
        if rows == 0 || n % rows != 0 || offset + n / rows > stride {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {n} values in {rows} rows at column {offset} of {stride}"
            )));
        }
        check_len(OP, "table", table, rows.checked_mul(stride))?;
        let out = x.client.empty(n * size_of::<f32>());
        // SAFETY: the column window was checked to lie inside each table row.
        unsafe {
            mul_columns_kernel::launch_unchecked::<GpuRuntime>(
                &x.client,
                cell_count(n)?,
                cell_dim(),
                ArrayArg::from_raw_parts(x.clone_handle(), n),
                ArrayArg::from_raw_parts(table.clone_handle(), table.len_f32),
                ArrayArg::from_raw_parts(out.clone(), n),
                n / rows,
                stride,
                offset,
            );
        }
        swap(x, out);
        Ok(())
    }
}

#[cube(launch_unchecked)]
fn gelu_tanh_kernel(x: &Array<f32>, out: &mut Array<f32>) {
    let i = ABSOLUTE_POS;
    if i >= out.len() {
        terminate!();
    }
    let v = x[i];
    // tanh saturates long before 10; past it some drivers overflow to NaN.
    let z = f32::clamp(v, f32::new(-10.0), f32::new(10.0));
    let t = f32::tanh(0.797_884_6 * z * (1.0 + 0.044_715 * z * z));
    out[i] = 0.5 * v * (1.0 + t);
}

#[cube(launch_unchecked)]
fn scale_kernel(x: &Array<f32>, out: &mut Array<f32>, alpha: f32) {
    let i = ABSOLUTE_POS;
    if i >= out.len() {
        terminate!();
    }
    out[i] = x[i] * alpha;
}

#[cube(launch_unchecked)]
fn mul_columns_kernel(
    x: &Array<f32>,
    table: &Array<f32>,
    out: &mut Array<f32>,
    width: usize,
    stride: usize,
    offset: usize,
) {
    let i = ABSOLUTE_POS;
    if i >= out.len() {
        terminate!();
    }
    out[i] = x[i] * table[i / width * stride + offset + i % width];
}
