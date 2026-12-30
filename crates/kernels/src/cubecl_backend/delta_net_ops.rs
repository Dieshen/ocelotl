//! Device kernels of a gated DeltaNet layer. The CPU ones in [`crate::delta_net`] are
//! the references, and `tests/delta_net_gpu.rs` holds these to them.
//!
//! What a text leaves behind, each head's matrix and the last rows before the
//! convolution, is changed where it is: a step writes to the memory it read. Doing a
//! step twice is not the same as doing it once.

use cubecl::prelude::*;
use ocelotl_core::Result;

use super::decoder_ops::{cell_count, cell_dim, check_len, resident};
use super::dispatch::{grid, wrapped};
use super::{CubeClKernelBackend, TextSpans, cubecl_wgpu_err, tree_sum_shared};
use crate::delta_net::DeltaNetShape;
use crate::{DeviceTensor, KernelBackend};

/// Values per vector load.
const LANES: usize = 4;
/// Lines of a head's matrix that one workgroup takes, a thread each. With 64 an RX 6600M
/// takes 3 to 25% longer, on Vulkan and on ROCm.
const LINES: usize = 32;
/// Threads of a workgroup that prepares one head, a power of two.
const HEAD_THREADS: u32 = 64;

/// The tensors of [`CubeClKernelBackend::gated_delta_net_d`], a row a token.
#[derive(Clone, Copy)]
pub struct DeltaNetTensors<'a> {
    /// `[rows][2][key_heads][width]`: the queries, then the keys.
    pub queries_and_keys: &'a DeviceTensor,
    /// `[rows][value_heads][width]`.
    pub values: &'a DeviceTensor,
    /// `[rows][value_heads][2]`, as [`CubeClKernelBackend::delta_net_rates_d`] makes it:
    /// the part that is kept of the matrix, and how much of the error is corrected.
    pub rates: &'a DeviceTensor,
}

impl CubeClKernelBackend {
    /// Copy `width` columns of `x`, from column `first` of each `stride`, to `out`. With
    /// `after`, which `x` holds the new rows of, `out` is a cache: they go behind the
    /// positions that come before them there.
    pub fn columns_d(
        &self,
        x: &DeviceTensor,
        stride: usize,
        first: usize,
        width: usize,
        out: &DeviceTensor,
        after: Option<&TextSpans>,
    ) -> Result<()> {
        const OP: &str = "columns_d";
        let (x, out) = (resident(OP, "x", x)?, resident(OP, "out", out)?);
        let fits = first.checked_add(width).is_some_and(|end| end <= stride);
        if width == 0 || !fits || x.len_f32 == 0 || x.len_f32 % stride != 0 {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {width} columns from {first} of {stride}, of {} values",
                x.len_f32
            )));
        }
        let cells = x.len_f32 / stride * width;
        let position = match after {
            Some(spans) => {
                let position = cells / spans.rows();
                let end = (spans.past().checked_mul(position)).and_then(|n| n.checked_add(cells));
                if cells % spans.rows() != 0 || end.is_none_or(|end| end > out.len_f32) {
                    return Err(cubecl_wgpu_err(format!(
                        "{OP}: {cells} values for {} positions after {}, into {}",
                        spans.rows(),
                        spans.past(),
                        out.len_f32
                    )));
                }
                position
            }
            None => {
                check_len(OP, "out", out, Some(cells))?;
                0
            }
        };
        // Without a cache the position is 0 and any buffer will do.
        let (spans, past_at) = match after {
            Some(spans) => spans.past_buffer(),
            None => (x.clone_handle(), 0),
        };
        // SAFETY: the columns lie inside each row, `past` and the cells inside `out`, and
        // cells past the last end early.
        unsafe {
            columns_kernel::launch_unchecked(
                &x.client,
                cell_count(cells)?,
                cell_dim(),
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(out.clone_handle(), out.len_f32),
                BufferArg::from_raw_parts(spans, past_at + 1),
                cells,
                stride,
                first,
                width,
                position,
                past_at,
                after.is_some(),
            );
        }
        Ok(())
    }

    /// The other way round: the rows of `x`, `width` values each, to column `first` of the
    /// rows of `out`, which have `stride`.
    pub fn paste_columns_d(
        &self,
        x: &DeviceTensor,
        width: usize,
        out: &DeviceTensor,
        stride: usize,
        first: usize,
    ) -> Result<()> {
        const OP: &str = "paste_columns_d";
        let (x, out) = (resident(OP, "x", x)?, resident(OP, "out", out)?);
        let fits = first.checked_add(width).is_some_and(|end| end <= stride);
        if width == 0 || !fits || x.len_f32 == 0 || x.len_f32 % width != 0 {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {} values, {width} columns at {first} of {stride}",
                x.len_f32
            )));
        }
        check_len(OP, "out", out, (x.len_f32 / width).checked_mul(stride))?;
        // SAFETY: the columns lie inside each row, and cells past the last end early.
        unsafe {
            paste_columns_kernel::launch_unchecked(
                &x.client,
                cell_count(x.len_f32)?,
                cell_dim(),
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(out.clone_handle(), out.len_f32),
                width,
                stride,
                first,
            );
        }
        Ok(())
    }

    /// What a layer hands to the DeltaNet, from the product `x` that has a token's
    /// queries, keys and values side by side: [`crate::delta_net::causal_depthwise`], SiLU,
    /// and [`crate::delta_net::l2_normalize_rows`] on the queries and keys. Returns those,
    /// then the values, as [`DeltaNetTensors`] wants them.
    ///
    /// `recent` holds the rows before those of `x`, one fewer than the convolution's
    /// kernel; [`Self::keep_recent_rows_d`] moves it on afterwards. `weight` is
    /// `[channels][kernel]`.
    pub fn delta_net_inputs_d(
        &self,
        recent: &DeviceTensor,
        x: &DeviceTensor,
        weight: &DeviceTensor,
        shape: DeltaNetShape,
        epsilon: f32,
    ) -> Result<(DeviceTensor, DeviceTensor)> {
        const OP: &str = "delta_net_inputs_d";
        let (recent, x) = (resident(OP, "recent", recent)?, resident(OP, "x", x)?);
        let weight = resident(OP, "weight", weight)?;
        let pairs = 2 * shape.key_heads;
        let groups = pairs + shape.value_heads;
        let channels = groups * shape.width;
        if pairs == 0 || channels == 0 || x.len_f32 == 0 || x.len_f32 % channels != 0 {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {} values are not rows of {shape:?}",
                x.len_f32
            )));
        }
        let kernel = weight.len_f32 / channels;
        if kernel < 2 {
            return Err(cubecl_wgpu_err(format!("{OP}: a kernel of {kernel}")));
        }
        check_len(OP, "weight", weight, Some(kernel * channels))?;
        check_len(OP, "recent", recent, Some((kernel - 1) * channels))?;
        let rows = x.len_f32 / channels;
        let queries_and_keys = self.alloc(rows * pairs * shape.width)?;
        let values = self.alloc(rows * shape.value_heads * shape.width)?;
        let (pairs_out, values_out) = (
            resident(OP, "queries_and_keys", &queries_and_keys)?,
            resident(OP, "values", &values)?,
        );
        // SAFETY: the lengths were checked above, and groups past the last end early.
        unsafe {
            delta_net_inputs_kernel::launch_unchecked(
                &x.client,
                wrapped(OP, rows * groups)?,
                CubeDim::new_1d(HEAD_THREADS),
                BufferArg::from_raw_parts(recent.clone_handle(), recent.len_f32),
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(weight.clone_handle(), weight.len_f32),
                BufferArg::from_raw_parts(pairs_out.clone_handle(), pairs_out.len_f32),
                BufferArg::from_raw_parts(values_out.clone_handle(), values_out.len_f32),
                rows * groups,
                pairs,
                groups,
                shape.width,
                kernel,
                epsilon,
                HEAD_THREADS as usize,
            );
        }
        Ok((queries_and_keys, values))
    }

    /// Leave in `recent`, in its own memory, the last rows of it and `x` together.
    pub fn keep_recent_rows_d(
        &self,
        recent: &DeviceTensor,
        x: &DeviceTensor,
        channels: usize,
    ) -> Result<()> {
        const OP: &str = "keep_recent_rows_d";
        let (recent, x) = (resident(OP, "recent", recent)?, resident(OP, "x", x)?);
        for (name, len) in [("recent", recent.len_f32), ("x", x.len_f32)] {
            if channels == 0 || len == 0 || len % channels != 0 {
                return Err(cubecl_wgpu_err(format!(
                    "{OP}: {name} has {len} values, not rows of {channels}"
                )));
            }
        }
        // SAFETY: both are whole rows, and channels past the last end early.
        unsafe {
            keep_recent_rows_kernel::launch_unchecked(
                &x.client,
                cell_count(channels)?,
                cell_dim(),
                BufferArg::from_raw_parts(recent.clone_handle(), recent.len_f32),
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                channels,
                x.len_f32 / channels,
                recent.len_f32 / channels,
            );
        }
        Ok(())
    }

    /// For each token and head, `exp(softplus(alpha + bias) * decay)` and
    /// `sigmoid(beta)`, side by side in `out`. A row of `x` has the alphas of all heads,
    /// then the betas.
    pub fn delta_net_rates_d(
        &self,
        x: &DeviceTensor,
        bias: &DeviceTensor,
        decay: &DeviceTensor,
        out: &DeviceTensor,
    ) -> Result<()> {
        const OP: &str = "delta_net_rates_d";
        let x = resident(OP, "x", x)?;
        let (bias, decay) = (resident(OP, "bias", bias)?, resident(OP, "decay", decay)?);
        let out = resident(OP, "out", out)?;
        let (cells, heads) = (x.len_f32 / 2, bias.len_f32);
        if heads == 0 || cells == 0 || x.len_f32 % (2 * heads) != 0 {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {} values are not rows of two for {heads} heads",
                x.len_f32
            )));
        }
        check_len(OP, "decay", decay, Some(heads))?;
        check_len(OP, "out", out, Some(x.len_f32))?;
        // SAFETY: the lengths were checked above, and cells past the last end early.
        unsafe {
            delta_net_rates_kernel::launch_unchecked(
                &x.client,
                cell_count(cells)?,
                cell_dim(),
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(bias.clone_handle(), heads),
                BufferArg::from_raw_parts(decay.clone_handle(), heads),
                BufferArg::from_raw_parts(out.clone_handle(), out.len_f32),
            );
        }
        Ok(())
    }

    /// [`crate::delta_net::gated_delta_net`] on the device. `state`,
    /// `[value_heads][value][key]`, is changed in its own memory; `out` is
    /// `[rows][value_heads][width]`. The width of a head is a multiple of four.
    ///
    /// A line of a head's matrix, all the keys of one value, needs nothing of the other
    /// lines: one thread takes it through all tokens, and waits for no other.
    pub fn gated_delta_net_d(
        &self,
        rows: usize,
        shape: DeltaNetShape,
        tokens: DeltaNetTensors<'_>,
        state: &DeviceTensor,
        out: &DeviceTensor,
    ) -> Result<()> {
        const OP: &str = "gated_delta_net_d";
        let DeltaNetShape {
            key_heads,
            value_heads,
            width,
        } = shape;
        if rows == 0
            || key_heads == 0
            || value_heads == 0
            || value_heads % key_heads != 0
            || width == 0
            || width % LANES != 0
        {
            return Err(cubecl_wgpu_err(format!("{OP}: {rows} rows of {shape:?}")));
        }
        let keys = resident(OP, "queries_and_keys", tokens.queries_and_keys)?;
        let values = resident(OP, "values", tokens.values)?;
        let rates = resident(OP, "rates", tokens.rates)?;
        let (state, out) = (resident(OP, "state", state)?, resident(OP, "out", out)?);
        let values_len = rows.checked_mul(value_heads * width);
        check_len(
            OP,
            "queries_and_keys",
            keys,
            rows.checked_mul(2 * key_heads * width),
        )?;
        check_len(OP, "values", values, values_len)?;
        check_len(OP, "rates", rates, rows.checked_mul(2 * value_heads))?;
        check_len(OP, "state", state, Some(shape.state_len()))?;
        check_len(OP, "out", out, values_len)?;

        let client = &values.client;
        // SAFETY: the lengths were checked above, each line has one thread, and threads
        // past the last line end early.
        unsafe {
            gated_delta_net_kernel::launch_unchecked(
                client,
                grid(client, OP, [width.div_ceil(LINES), value_heads, 1])?,
                CubeDim::new_1d(LINES as u32),
                LANES,
                BufferArg::from_raw_parts(keys.clone_handle(), keys.len_f32),
                BufferArg::from_raw_parts(values.clone_handle(), values.len_f32),
                BufferArg::from_raw_parts(rates.clone_handle(), rates.len_f32),
                BufferArg::from_raw_parts(state.clone_handle(), state.len_f32),
                BufferArg::from_raw_parts(out.clone_handle(), out.len_f32),
                rows,
                1.0 / (width as f32).sqrt(),
                key_heads,
                value_heads,
                width / LANES,
            );
        }
        Ok(())
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn columns_kernel(
    x: &[f32],
    out: &mut [f32],
    spans: &[u32],
    cells: usize,
    stride: usize,
    first: usize,
    width: usize,
    position: usize,
    past_at: usize,
    #[comptime] follows: bool,
) {
    let i = ABSOLUTE_POS;
    if i >= cells {
        terminate!();
    }
    let from = i / width * stride + first + i % width;
    if follows {
        out[spans[past_at] as usize * position + i] = x[from];
    } else {
        out[i] = x[from];
    }
}

#[cube(launch_unchecked)]
fn paste_columns_kernel(x: &[f32], out: &mut [f32], width: usize, stride: usize, first: usize) {
    let i = ABSOLUTE_POS;
    if i >= x.len() {
        terminate!();
    }
    out[i / width * stride + first + i % width] = x[i];
}

/// `x / (1 + exp(-x))`. Below -88 that is 0 to f32 precision and `exp(-x)` overflows.
#[cube]
pub(super) fn silu(x: f32) -> f32 {
    let x = f32::max(x, -88.0);
    x / (1.0 + f32::exp(-x))
}

/// Row `at` of `recent`, which has `history` of them, and `x` laid end to end.
#[cube]
fn row_of_both(
    recent: &[f32],
    x: &[f32],
    at: usize,
    channel: usize,
    channels: usize,
    history: usize,
) -> f32 {
    if at < history {
        recent[at * channels + channel]
    } else {
        x[(at - history) * channels + channel]
    }
}

/// A workgroup for one head of a token's queries, keys or values.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn delta_net_inputs_kernel(
    recent: &[f32],
    x: &[f32],
    weight: &[f32],
    queries_and_keys: &mut [f32],
    values: &mut [f32],
    heads: usize,
    #[comptime] pairs: usize,
    #[comptime] groups: usize,
    #[comptime] width: usize,
    #[comptime] kernel: usize,
    epsilon: f32,
    #[comptime] threads: usize,
) {
    let at = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    if at >= heads {
        terminate!();
    }
    let (row, group) = (at / groups, at % groups);
    let channels = comptime!(groups * width);
    let history = comptime!(kernel - 1);
    let tid = UNIT_POS as usize;
    let mut mixed = Shared::<[f32]>::new_slice(width);
    let mut sums = Shared::<[f32]>::new_slice(threads);
    let mut squares = f32::new(0.0);
    for c in range_stepped(tid, width, threads) {
        let channel = group * width + c;
        let mut sum = f32::new(0.0);
        #[unroll]
        for i in 0..kernel {
            let value = row_of_both(recent, x, row + i, channel, channels, history);
            sum += value * weight[channel * kernel + i];
        }
        let value = silu(sum);
        mixed[c] = value;
        squares += value * value;
    }
    sums[tid] = squares;
    sync_cube();
    tree_sum_shared(&mut sums, tid, threads);
    if group < pairs {
        let scale = 1.0 / f32::sqrt(sums[0] + epsilon);
        for c in range_stepped(tid, width, threads) {
            queries_and_keys[(row * pairs + group) * width + c] = mixed[c] * scale;
        }
    } else {
        let head = row * (groups - pairs) + group - pairs;
        for c in range_stepped(tid, width, threads) {
            values[head * width + c] = mixed[c];
        }
    }
}

/// A thread a channel. It fills the rows from the oldest on, each from a later one, so it
/// never reads what it has already written.
#[cube(launch_unchecked)]
fn keep_recent_rows_kernel(
    recent: &mut [f32],
    x: &[f32],
    channels: usize,
    rows: usize,
    #[comptime] history: usize,
) {
    let channel = ABSOLUTE_POS;
    if channel >= channels {
        terminate!();
    }
    #[unroll]
    for i in 0..history {
        let at = i + rows;
        if at < history {
            recent[i * channels + channel] = recent[at * channels + channel];
        } else {
            recent[i * channels + channel] = x[(at - history) * channels + channel];
        }
    }
}

#[cube(launch_unchecked)]
fn delta_net_rates_kernel(x: &[f32], bias: &[f32], decay: &[f32], out: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if 2 * i >= x.len() {
        terminate!();
    }
    let heads = bias.len();
    let head = i % heads;
    let alpha = i / heads * 2 * heads + head;
    let beta = x[alpha + heads];
    let x = x[alpha] + bias[head];
    // ggml's softplus.
    let mut soft = x;
    if x <= 20.0 {
        soft = f32::ln(1.0 + f32::exp(x));
    }
    out[2 * i] = f32::exp(soft * decay[head]);
    out[2 * i + 1] = 1.0 / (1.0 + f32::exp(-f32::max(beta, -88.0)));
}

/// A thread a line, which it keeps to itself until the last token. In shared memory the
/// lines took twice as long on Vulkan (RX 6600M, 1,024 rows: 3.9 against 2.1 ms) and as
/// long on ROCm.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gated_delta_net_kernel<N: Size>(
    keys: &[Vector<f32, N>],
    values: &[f32],
    rates: &[f32],
    state: &mut [Vector<f32, N>],
    out: &mut [f32],
    rows: usize,
    scale: f32,
    #[comptime] key_heads: usize,
    #[comptime] value_heads: usize,
    #[comptime] vectors: usize,
) {
    let head = CUBE_POS_Y as usize;
    let line = CUBE_POS_X as usize * LINES + UNIT_POS as usize;
    let width = vectors * N::value();
    if line >= width {
        terminate!();
    }
    let kept_at = (head * width + line) * vectors;
    let mut kept = Array::<Vector<f32, N>>::new(vectors);
    #[unroll]
    for c in 0..vectors {
        kept[c] = state[kept_at + c];
    }
    for row in 0..rows {
        let at = row * value_heads + head;
        let query = (row * 2 * key_heads + head % key_heads) * vectors;
        let key = query + key_heads * vectors;
        let keep = Vector::<f32, N>::new(rates[2 * at]);
        let mut said = Vector::<f32, N>::new(0.0);
        #[unroll]
        for c in 0..vectors {
            let faded = kept[c] * keep;
            kept[c] = faded;
            said = fma(faded, keys[key + c], said);
        }
        let error = values[at * width + line] - sum_of(said);
        let change = Vector::<f32, N>::new(error * rates[2 * at + 1]);
        let mut answer = Vector::<f32, N>::new(0.0);
        #[unroll]
        for c in 0..vectors {
            let corrected = fma(change, keys[key + c], kept[c]);
            kept[c] = corrected;
            answer = fma(corrected, keys[query + c], answer);
        }
        out[at * width + line] = sum_of(answer) * scale;
    }
    #[unroll]
    for c in 0..vectors {
        state[kept_at + c] = kept[c];
    }
}

#[cube]
fn sum_of<N: Size>(x: Vector<f32, N>) -> f32 {
    let mut sum = f32::new(0.0);
    #[unroll]
    for lane in 0..N::value() {
        sum += x.extract(lane);
    }
    sum
}
