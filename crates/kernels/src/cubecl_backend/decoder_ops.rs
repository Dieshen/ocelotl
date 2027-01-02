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

    /// The `keep` largest of each [`TOP_GROUP`] values of `x`, for [`best_of`] to
    /// finish on the host. All of the largest may be in one group, so each group
    /// gives as many as are wanted of the whole.
    pub fn group_bests_d(&self, x: &DeviceTensor, keep: usize) -> Result<DeviceTensor> {
        const OP: &str = "group_bests_d";
        if keep == 0 || keep > TOP_GROUP {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: the {keep} largest of groups of {TOP_GROUP}"
            )));
        }
        let groups = x.len().div_ceil(TOP_GROUP);
        let out = self.alloc(groups * best_fields(keep))?;
        let (x, bests) = (resident(OP, "x", x)?, resident(OP, "out", &out)?);
        // SAFETY: both lengths are the allocated ones. Threads stop at the end of
        // `x`, and each workgroup writes its own fields, of which there are enough.
        unsafe {
            group_bests_kernel::launch_unchecked(
                &x.client,
                grid(&x.client, OP, [groups, 1, 1])?,
                cell_dim(),
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(bests.clone_handle(), bests.len_f32),
                keep as u32,
            );
        }
        Ok(out)
    }

    /// `len` zeros that the device writes itself: uploading 20 MB of them took 14 ms.
    pub fn zeros_d(&self, len: usize) -> Result<DeviceTensor> {
        const OP: &str = "zeros_d";
        let out = self.alloc(len)?;
        let buffer = resident(OP, "out", &out)?;
        // SAFETY: the length is the allocated one, and cells past it end early.
        unsafe {
            zeros_kernel::launch_unchecked(
                &buffer.client,
                cell_count(len)?,
                cell_dim(),
                BufferArg::from_raw_parts(buffer.clone_handle(), len),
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
fn zeros_kernel(out: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if i >= out.len() {
        terminate!();
    }
    out[i] = 0.0;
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

/// What `group_bests_d` leaves for each group: the largest values in order, where in
/// the group each is, and how many values were not finite.
const fn best_fields(keep: usize) -> usize {
    2 * keep + 1
}

/// The places and sizes of the `keep` largest values, from what `group_bests_d` left
/// for the same `keep`. The largest first, and of equals the first; fewer if there
/// are fewer. `None` if any value was not finite.
pub fn best_of(groups: &[f32], keep: usize) -> Option<Vec<(usize, f32)>> {
    let mut best: Vec<(usize, f32)> = Vec::with_capacity(keep + 1);
    for (group, fields) in groups.chunks_exact(best_fields(keep)).enumerate() {
        let (values, rest) = fields.split_at(keep);
        let (places, broken) = rest.split_at(keep);
        if broken[0] != 0.0 {
            return None;
        }
        for (place, value) in places.iter().zip(values) {
            // A group is in order: nothing after this one can do better.
            let full = best.len() == keep;
            if *place < 0.0 || full && best.last().is_some_and(|(_, last)| value <= last) {
                break;
            }
            // After its equals, which come from earlier places.
            let at = best.partition_point(|(_, kept)| kept >= value);
            best.insert(at, (group * TOP_GROUP + *place as usize, *value));
            best.truncate(keep);
        }
    }
    Some(best)
}

/// A workgroup for each [`TOP_GROUP`] values, which it sorts: a bitonic sort in the
/// form whose exchanges all go one way. A place is -1 past the end of `x`.
#[cube(launch_unchecked)]
fn group_bests_kernel(x: &[f32], out: &mut [f32], keep: u32) {
    let threads = comptime!(ELEMENT_THREADS as usize);
    let tid = UNIT_POS as usize;
    let first = CUBE_POS_X as usize * TOP_GROUP;
    let mut values = Shared::<[f32]>::new_slice(TOP_GROUP);
    let mut places = Shared::<[u32]>::new_slice(TOP_GROUP);
    let mut faults = Shared::<[u32]>::new_slice(threads);
    let mut broken = 0u32;
    #[unroll]
    for step in 0..TOP_GROUP / ELEMENT_THREADS as usize {
        let at = step * threads + tid;
        let mut value = f32::new(f32::MIN as f64);
        if first + at < x.len() {
            let read = x[first + at];
            // False for a NaN too, which has no place in an order.
            if read.abs() <= f32::new(f32::MAX as f64) {
                value = read;
            } else {
                broken += 1;
            }
        }
        values[at] = value;
        places[at] = at as u32;
    }
    faults[tid] = broken;
    sync_cube();
    // From the built-in: a counter that starts as a constant cannot change.
    let mut sorted = CUBE_DIM as usize / threads;
    while sorted < TOP_GROUP {
        let mut gap = sorted;
        while gap > 0 {
            #[unroll]
            for step in 0..TOP_GROUP / 2 / ELEMENT_THREADS as usize {
                let pair = step * threads + tid;
                let block = pair / gap * 2 * gap;
                let offset = pair % gap;
                let a = block + offset;
                // Two sorted runs meet end to end first.
                let b = select(gap == sorted, block + 2 * gap - 1 - offset, a + gap);
                let (left, right) = (values[a], values[b]);
                let (left_at, right_at) = (places[a], places[b]);
                if right > left || (right == left && right_at < left_at) {
                    values[a] = right;
                    values[b] = left;
                    places[a] = right_at;
                    places[b] = left_at;
                }
            }
            sync_cube();
            gap /= 2;
        }
        sorted *= 2;
    }
    let mut half = CUBE_DIM as usize / 2;
    while half > 0 {
        if tid < half {
            let other = faults[tid + half];
            faults[tid] += other;
        }
        sync_cube();
        half /= 2;
    }
    let keep = keep as usize;
    let here = CUBE_POS_X as usize * (2 * keep + 1);
    #[unroll]
    for step in 0..TOP_GROUP / ELEMENT_THREADS as usize {
        let at = step * threads + tid;
        if at < keep {
            let place = places[at];
            out[here + at] = values[at];
            out[here + keep + at] = select(
                first + (place as usize) < x.len(),
                f32::cast_from(place),
                f32::new(-1.0),
            );
        }
    }
    if tid == 0 {
        out[here + 2 * keep] = f32::cast_from(faults[0]);
    }
}

/// A workgroup for each [`TOP_GROUP`] values. Places in a group are small enough
/// for f32 to hold exactly.
#[cube(launch_unchecked)]
fn group_tops_kernel(x: &[f32], out: &mut [f32]) {
    let threads = comptime!(ELEMENT_THREADS as usize);
    let tid = UNIT_POS as usize;
    let first = CUBE_POS_X as usize * TOP_GROUP;
    let mut best = f32::new(f32::MIN as f64);
    let mut place = 0u32;
    let mut broken = 0u32;
    #[unroll]
    for step in 0..TOP_GROUP / ELEMENT_THREADS as usize {
        let at = step * threads + tid;
        if first + at < x.len() {
            let value = x[first + at];
            // False for a NaN too.
            if value.abs() <= f32::new(f32::MAX as f64) {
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
