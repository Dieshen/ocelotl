//! Device-resident decoder primitives: a scalar scale, alone and after an add.
//! `tests/decoder_ops_gpu.rs` holds these to the CPU. The rest of what a decoder
//! layer needs is in `encoder_ops`.

use cubecl::prelude::*;
use ocelotl_core::Result;

use super::dispatch::{grid, wrapped};
use super::{CubeClKernelBackend, WgpuDeviceBuffer, cubecl_wgpu_err, extract_wgpu_buf};
use crate::{DeviceTensor, KernelBackend};

const ELEMENT_THREADS: u32 = 256;
/// Values that `group_tops_d` finds the largest of.
pub const TOP_GROUP: usize = 1024;
/// What it leaves for each group: the largest value, where in the group it is, and
/// how many values were not finite.
const TOP_FIELDS: usize = 3;

/// Workgroups of [`ELEMENT_THREADS`] covering `total` cells. Kernels terminate
/// past the output length.
pub(super) fn cell_count(total: usize) -> Result<CubeCount> {
    wrapped("cells", total.div_ceil(ELEMENT_THREADS as usize))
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

    /// The largest of each [`TOP_GROUP`] values of `x`, for [`top_of`] to finish on
    /// the host: far less to read back than `x`.
    pub fn group_tops_d(&self, x: &DeviceTensor) -> Result<DeviceTensor> {
        const OP: &str = "group_tops_d";
        let groups = x.len().div_ceil(TOP_GROUP);
        let out = self.alloc(groups * TOP_FIELDS)?;
        let (x, tops) = (resident(OP, "x", x)?, resident(OP, "out", &out)?);
        // SAFETY: both lengths are the allocated ones. Threads stop at the end of
        // `x`, and each workgroup writes its own fields, of which there are enough.
        unsafe {
            group_tops_kernel::launch_unchecked(
                &x.client,
                grid(&x.client, OP, [groups, 1, 1])?,
                cell_dim(),
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(tops.clone_handle(), tops.len_f32),
            );
        }
        Ok(out)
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

/// The place and size of the largest value, from what `group_tops_d` left. The
/// first of equals, and `None` if any value was not finite or there are none.
pub fn top_of(groups: &[f32]) -> Option<(usize, f32)> {
    let mut top: Option<(usize, f32)> = None;
    for (group, fields) in groups.chunks_exact(TOP_FIELDS).enumerate() {
        let [value, at, broken] = [fields[0], fields[1], fields[2]];
        if broken != 0.0 {
            return None;
        }
        if top.is_none_or(|(_, best)| value > best) {
            top = Some((group * TOP_GROUP + at as usize, value));
        }
    }
    top
}

/// A workgroup for each [`TOP_GROUP`] values. Places in a group are small enough
/// for f32 to hold exactly.
#[cube(launch_unchecked)]
fn group_tops_kernel(x: &[f32], out: &mut [f32]) {
    let threads = comptime!(ELEMENT_THREADS as usize);
    let tid = UNIT_POS as usize;
    let first = CUBE_POS_X as usize * TOP_GROUP;
    let mut best = f32::new(f32::MIN);
    let mut place = 0u32;
    let mut broken = 0u32;
    #[unroll]
    for step in 0..TOP_GROUP / ELEMENT_THREADS as usize {
        let at = step * threads + tid;
        if first + at < x.len() {
            let value = x[first + at];
            // False for a NaN too.
            if value.abs() <= f32::new(f32::MAX) {
                if value > best {
                    best = value;
                    place = at as u32;
                }
            } else {
                broken += 1;
            }
        }
    }
    let mut values = Shared::<[f32]>::new_slice(threads);
    let mut places = Shared::<[u32]>::new_slice(threads);
    let mut faults = Shared::<[u32]>::new_slice(threads);
    values[tid] = best;
    places[tid] = place;
    faults[tid] = broken;
    sync_cube();
    // From the built-in: a counter that starts as a constant cannot change.
    let mut half = CUBE_DIM as usize / 2;
    while half > 0 {
        if tid < half {
            let other = tid + half;
            let (a, b) = (values[tid], values[other]);
            if b > a || (b == a && places[other] < places[tid]) {
                values[tid] = b;
                places[tid] = places[other];
            }
            faults[tid] += faults[other];
        }
        sync_cube();
        half /= 2;
    }
    if tid == 0 {
        let at = CUBE_POS_X as usize * TOP_FIELDS;
        out[at] = values[0];
        out[at + 1] = f32::cast_from(places[0]);
        out[at + 2] = f32::cast_from(faults[0]);
    }
}
