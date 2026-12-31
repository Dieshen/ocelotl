//! Device kernels for a feed-forward of many experts, of which each token takes a few.
//! `tests/experts_gpu.rs` holds these to the same worked out on the host.
//!
//! Which experts a token takes stays on the device: the host never waits for it, and a
//! step can be recorded, whatever the token.

use cubecl::prelude::*;
use ocelotl_core::Result;

use super::decoder_ops::{cell_count, cell_dim, check_len, resident};
use super::dispatch::wrapped;
use super::encoder_ops::RowsWeight;
use super::packed_linear::PackedWeight;
use super::packed_rows::{Chosen, run_packed_rows};
use super::{CubeClKernelBackend, cubecl_wgpu_err};
use crate::{DeviceLinear, DeviceTensor, KernelBackend};

/// Values per vector load.
const LANES: usize = 4;
const CHOICE_THREADS: u32 = 64;

/// The experts that each token takes, the one with most to say first.
pub struct ChosenExperts {
    /// `[rows][used]`: which one, as a whole number.
    ids: DeviceTensor,
    /// `[rows][used]`: how much each has to say, all of a token's together one.
    shares: DeviceTensor,
    /// Of how many.
    count: usize,
    used: usize,
}

impl ChosenExperts {
    #[doc(hidden)]
    pub fn ids(&self) -> &DeviceTensor {
        &self.ids
    }

    pub fn shares(&self) -> &DeviceTensor {
        &self.shares
    }
}

/// One matrix of every expert, the outputs of one after those of the other.
#[derive(Clone, Copy)]
pub enum ExpertsWeight<'a> {
    Packed(&'a DeviceLinear),
    /// In f32.
    Dense(&'a RowsWeight),
}

impl CubeClKernelBackend {
    /// The `used` largest of each row of `logits`, `count` in a row, of equals the first,
    /// and the softmax of those. That is the softmax of all of them, cut to the largest
    /// and scaled to add up to one again.
    pub fn choose_experts_d(
        &self,
        logits: &DeviceTensor,
        count: usize,
        used: usize,
    ) -> Result<ChosenExperts> {
        const OP: &str = "choose_experts_d";
        let len = logits.len();
        let fits = (1..=count).contains(&used) && used <= CHOICE_THREADS as usize;
        if !fits || len == 0 || len % count != 0 {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {used} of {count}, for {len} values"
            )));
        }
        let rows = len / count;
        let (ids, shares) = (self.alloc(rows * used)?, self.alloc(rows * used)?);
        let logits = resident(OP, "logits", logits)?;
        let (ids_out, shares_out) = (resident(OP, "ids", &ids)?, resident(OP, "shares", &shares)?);
        // SAFETY: the lengths were checked above, and groups past the last row end early.
        unsafe {
            choose_experts_kernel::launch_unchecked(
                &logits.client,
                wrapped(OP, rows)?,
                CubeDim::new_1d(CHOICE_THREADS),
                BufferArg::from_raw_parts(logits.clone_handle(), len),
                BufferArg::from_raw_parts(ids_out.clone_handle(), rows * used),
                BufferArg::from_raw_parts(shares_out.clone_handle(), rows * used),
                rows,
                count,
                used,
            );
        }
        Ok(ChosenExperts {
            ids,
            shares,
            count,
            used,
        })
    }

    /// Each token's row of `x` through its experts' matrices: `[rows * used][outputs]`,
    /// `outputs` being those of one expert. With `own_rows`, `x` has a row for each expert
    /// of each token already, as a product before this one left it.
    pub fn experts_product_d(
        &self,
        x: &DeviceTensor,
        chosen: &ChosenExperts,
        own_rows: bool,
        weight: ExpertsWeight<'_>,
    ) -> Result<DeviceTensor> {
        const OP: &str = "experts_product_d";
        let (inputs, all) = match weight {
            ExpertsWeight::Packed(w) => (w.in_features(), w.out_features()),
            ExpertsWeight::Dense(w) => (w.in_features(), w.out_features()),
        };
        let places = chosen.ids.len();
        let per_row = if own_rows { 1 } else { chosen.used };
        if all % chosen.count != 0 || inputs % LANES != 0 {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {inputs} -> {all} for {} experts",
                chosen.count
            )));
        }
        let outputs = all / chosen.count;
        let out = self.alloc(places * outputs)?;
        let (x, ids) = (resident(OP, "x", x)?, resident(OP, "ids", &chosen.ids)?);
        check_len(OP, "x", x, Some(places / per_row * inputs))?;
        let made = resident(OP, "out", &out)?;
        match weight {
            ExpertsWeight::Packed(w) => {
                let w: &PackedWeight = w
                    .backend_data()
                    .ok_or_else(|| cubecl_wgpu_err(format!("{OP}: the weight is not packed")))?;
                let chosen = Chosen {
                    ids,
                    count: chosen.count,
                    per_row,
                };
                run_packed_rows(x, 1, w, inputs, outputs, Some(chosen), made)?;
            }
            // SAFETY: the lengths were checked above, a weight has all its rows, and
            // cells past the last end early.
            ExpertsWeight::Dense(w) => unsafe {
                experts_dense_kernel::launch_unchecked(
                    &x.client,
                    cell_count(places * outputs)?,
                    cell_dim(),
                    LANES,
                    BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                    BufferArg::from_raw_parts(w.f32_handle(OP)?, inputs * all),
                    BufferArg::from_raw_parts(ids.clone_handle(), places),
                    BufferArg::from_raw_parts(made.clone_handle(), places * outputs),
                    inputs / LANES,
                    outputs,
                    chosen.count,
                    per_row,
                );
            },
        }
        Ok(out)
    }

    /// For each token what its experts `made`, by their shares, and `shared` times the
    /// sigmoid of its value in `gate`.
    pub fn add_experts_d(
        &self,
        made: &DeviceTensor,
        chosen: &ChosenExperts,
        shared: &DeviceTensor,
        gate: &DeviceTensor,
    ) -> Result<DeviceTensor> {
        self.add_gated(made, &chosen.shares, chosen.used, shared, gate)
    }

    /// `x + shared * sigmoid(gate)`, `gate` having one value for each row.
    pub fn add_gated_rows_d(
        &self,
        x: &DeviceTensor,
        shared: &DeviceTensor,
        gate: &DeviceTensor,
    ) -> Result<DeviceTensor> {
        // As one expert that has all to say.
        let shares = self.upload(&vec![1.0; gate.len()])?;
        self.add_gated(x, &shares, 1, shared, gate)
    }

    fn add_gated(
        &self,
        made: &DeviceTensor,
        shares: &DeviceTensor,
        used: usize,
        shared: &DeviceTensor,
        gate: &DeviceTensor,
    ) -> Result<DeviceTensor> {
        const OP: &str = "add_experts_d";
        let out = self.alloc(shared.len())?;
        let (made, shared) = (resident(OP, "made", made)?, resident(OP, "shared", shared)?);
        let (gate, sum) = (resident(OP, "gate", gate)?, resident(OP, "out", &out)?);
        let shares = resident(OP, "shares", shares)?;
        let rows = shares.len_f32 / used;
        let cells = shared.len_f32;
        if cells == 0 || cells % rows != 0 {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {cells} values in {rows} rows"
            )));
        }
        check_len(OP, "made", made, cells.checked_mul(used))?;
        check_len(OP, "gate", gate, Some(rows))?;
        // SAFETY: the lengths were checked above, and cells past the last end early.
        unsafe {
            add_experts_kernel::launch_unchecked(
                &made.client,
                cell_count(cells)?,
                cell_dim(),
                BufferArg::from_raw_parts(made.clone_handle(), made.len_f32),
                BufferArg::from_raw_parts(shares.clone_handle(), shares.len_f32),
                BufferArg::from_raw_parts(shared.clone_handle(), cells),
                BufferArg::from_raw_parts(gate.clone_handle(), rows),
                BufferArg::from_raw_parts(sum.clone_handle(), cells),
                cells / rows,
                used,
            );
        }
        Ok(out)
    }
}

/// A workgroup a row. An expert is among the first `used` if fewer than that many come
/// before it, and that number is its place: no thread waits for another to know.
#[cube(launch_unchecked)]
fn choose_experts_kernel(
    logits: &[f32],
    ids: &mut [f32],
    shares: &mut [f32],
    rows: usize,
    #[comptime] count: usize,
    #[comptime] used: usize,
) {
    let row = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    if row >= rows {
        terminate!();
    }
    let start = row * count;
    let tid = UNIT_POS as usize;
    let mut taken = Shared::<[f32]>::new_slice(used);
    for expert in range_stepped(tid, count, CUBE_DIM as usize) {
        let mine = logits[start + expert];
        let mut before = f32::new(0.0);
        for other in 0..count {
            let theirs = logits[start + other];
            if theirs > mine || (theirs == mine && other < expert) {
                before += 1.0;
            }
        }
        if before < f32::cast_from(used as u32) {
            let place = u32::cast_from(before) as usize;
            ids[row * used + place] = f32::cast_from(expert as u32);
            taken[place] = mine;
        }
    }
    sync_cube();
    if tid < used {
        let most = taken[0];
        let mut sum = f32::new(0.0);
        #[unroll]
        for place in 0..used {
            sum += f32::exp(taken[place] - most);
        }
        shares[row * used + tid] = f32::exp(taken[tid] - most) / sum;
    }
}

/// The expert at `place`, one there is even if `ids` holds nonsense: logits that are not
/// numbers leave places that nothing was written to.
#[cube]
pub(super) fn expert_at(ids: &[f32], place: usize, count: usize) -> usize {
    let id = u32::cast_from(ids[place]) as usize;
    select(id < count, id, 0)
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn experts_dense_kernel<N: Size>(
    x: &[Vector<f32, N>],
    weight: &[Vector<f32, N>],
    ids: &[f32],
    out: &mut [f32],
    vectors: usize,
    outputs: usize,
    count: usize,
    per_row: usize,
) {
    let cell = ABSOLUTE_POS;
    if cell >= out.len() {
        terminate!();
    }
    let place = cell / outputs;
    let output = expert_at(ids, place, count) * outputs + cell % outputs;
    let row = place / per_row;
    let mut sum = Vector::<f32, N>::new(0.0);
    for c in 0..vectors {
        sum = fma(x[row * vectors + c], weight[output * vectors + c], sum);
    }
    let mut total = f32::new(0.0);
    #[unroll]
    for lane in 0..N::value() {
        total += sum.extract(lane);
    }
    out[cell] = total;
}

#[cube(launch_unchecked)]
fn add_experts_kernel(
    made: &[f32],
    shares: &[f32],
    shared: &[f32],
    gate: &[f32],
    out: &mut [f32],
    width: usize,
    #[comptime] used: usize,
) {
    let cell = ABSOLUTE_POS;
    if cell >= out.len() {
        terminate!();
    }
    let (row, column) = (cell / width, cell % width);
    let mut sum = f32::new(0.0);
    #[unroll]
    for i in 0..used {
        let place = row * used + i;
        sum += made[place * width + column] * shares[place];
    }
    let gate = 1.0 / (1.0 + f32::exp(-f32::max(gate[row], -88.0)));
    out[cell] = sum + shared[cell] * gate;
}
