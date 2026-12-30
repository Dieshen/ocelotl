//! Device kernels of a gated DeltaNet layer. The CPU ones in [`crate::delta_net`] are
//! the references, and `tests/delta_net_gpu.rs` holds these to them.
//!
//! What a text leaves behind, each head's matrix and the last rows before the
//! convolution, is changed where it is: a step writes to the memory it read. Doing a
//! step twice is not the same as doing it once.

use cubecl::prelude::*;
use ocelotl_core::Result;

use super::decoder_ops::{cell_count, cell_dim, check_len, resident};
use super::dispatch::grid;
use super::{CubeClKernelBackend, TextSpans, cubecl_wgpu_err};
use crate::delta_net::DeltaNetShape;
use crate::{DeviceTensor, KernelBackend};

/// Values per vector load.
const LANES: usize = 4;
/// Lines of a head's matrix that one workgroup takes, a thread each. With 64 an RX 6600M
/// takes 3 to 25% longer, on Vulkan and on ROCm.
const LINES: usize = 32;
/// Tokens that [`gated_delta_net_chunks_kernel`] takes in one pass over a line.
const CHUNK: usize = 4;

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

/// What [`CubeClKernelBackend::l2_normalize_rows_d`] needs for rows of one width.
pub struct L2Norm {
    /// `1 / sqrt(width)` for each value.
    weight: DeviceTensor,
}

impl CubeClKernelBackend {
    pub fn place_l2_norm(&self, width: usize) -> Result<L2Norm> {
        let weight = self.upload(&vec![1.0 / (width as f32).sqrt(); width])?;
        Ok(L2Norm { weight })
    }

    /// [`crate::delta_net::l2_normalize_rows`] from `x` to `out`. `x / sqrt(sum + eps)` is
    /// the RMS norm `x * weight / sqrt(sum / width + eps / width)`.
    pub fn l2_normalize_rows_d(
        &self,
        x: &DeviceTensor,
        norm: &L2Norm,
        epsilon: f32,
        out: &DeviceTensor,
    ) -> Result<()> {
        let width = norm.weight.len();
        self.rmsnorm_rows_d(x, width, &norm.weight, epsilon / width as f32, out)
    }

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

    /// [`crate::delta_net::causal_depthwise`], then SiLU. `recent` holds the rows before
    /// those of `x`, one fewer than the kernel; [`Self::keep_recent_rows_d`] moves it on
    /// afterwards. `weight` is `[channels][kernel]`.
    pub fn causal_depthwise_silu_d(
        &self,
        recent: &DeviceTensor,
        x: &DeviceTensor,
        weight: &DeviceTensor,
        channels: usize,
        out: &DeviceTensor,
    ) -> Result<()> {
        const OP: &str = "causal_depthwise_silu_d";
        let (recent, x) = (resident(OP, "recent", recent)?, resident(OP, "x", x)?);
        let (weight, out) = (resident(OP, "weight", weight)?, resident(OP, "out", out)?);
        if channels == 0 || x.len_f32 == 0 || x.len_f32 % channels != 0 {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {} values are not rows of {channels}",
                x.len_f32
            )));
        }
        let kernel = weight.len_f32 / channels;
        if kernel < 2 {
            return Err(cubecl_wgpu_err(format!("{OP}: a kernel of {kernel}")));
        }
        check_len(OP, "weight", weight, Some(kernel * channels))?;
        check_len(OP, "recent", recent, Some((kernel - 1) * channels))?;
        check_len(OP, "out", out, Some(x.len_f32))?;
        // SAFETY: the lengths were checked above, and cells past the last end early.
        unsafe {
            causal_depthwise_silu_kernel::launch_unchecked(
                &x.client,
                cell_count(x.len_f32)?,
                cell_dim(),
                BufferArg::from_raw_parts(recent.clone_handle(), recent.len_f32),
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(weight.clone_handle(), weight.len_f32),
                BufferArg::from_raw_parts(out.clone_handle(), out.len_f32),
                channels,
                kernel,
            );
        }
        Ok(())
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
    /// `sigmoid(beta)`, side by side in `out`.
    pub fn delta_net_rates_d(
        &self,
        alpha: &DeviceTensor,
        beta: &DeviceTensor,
        bias: &DeviceTensor,
        decay: &DeviceTensor,
        out: &DeviceTensor,
    ) -> Result<()> {
        const OP: &str = "delta_net_rates_d";
        let (alpha, beta) = (resident(OP, "alpha", alpha)?, resident(OP, "beta", beta)?);
        let (bias, decay) = (resident(OP, "bias", bias)?, resident(OP, "decay", decay)?);
        let out = resident(OP, "out", out)?;
        let (cells, heads) = (alpha.len_f32, bias.len_f32);
        if heads == 0 || cells == 0 || cells % heads != 0 {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {cells} values are not rows of {heads}"
            )));
        }
        check_len(OP, "beta", beta, Some(cells))?;
        check_len(OP, "decay", decay, Some(heads))?;
        check_len(OP, "out", out, cells.checked_mul(2))?;
        // SAFETY: the lengths were checked above, and cells past the last end early.
        unsafe {
            delta_net_rates_kernel::launch_unchecked(
                &alpha.client,
                cell_count(cells)?,
                cell_dim(),
                BufferArg::from_raw_parts(alpha.clone_handle(), cells),
                BufferArg::from_raw_parts(beta.clone_handle(), cells),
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
        // Whole chunks first, then the tokens that are left, one by one.
        let chunks = rows / CHUNK;
        let count = grid(client, OP, [width.div_ceil(LINES), value_heads, 1])?;
        let scale = 1.0 / (width as f32).sqrt();
        if chunks > 0 {
            let cells = chunks * CHUNK * key_heads * 2 * CHUNK;
            let products = client.empty(cells * size_of::<f32>());
            // SAFETY: the lengths were checked above, each line has one thread, and
            // threads past the last line or product end early.
            unsafe {
                chunk_products_kernel::launch_unchecked(
                    client,
                    cell_count(cells)?,
                    cell_dim(),
                    LANES,
                    BufferArg::from_raw_parts(keys.clone_handle(), keys.len_f32),
                    BufferArg::from_raw_parts(products.clone(), cells),
                    key_heads,
                    width / LANES,
                    CHUNK,
                );
                gated_delta_net_chunks_kernel::launch_unchecked(
                    client,
                    count.clone(),
                    CubeDim::new_1d(LINES as u32),
                    LANES,
                    BufferArg::from_raw_parts(keys.clone_handle(), keys.len_f32),
                    BufferArg::from_raw_parts(values.clone_handle(), values.len_f32),
                    BufferArg::from_raw_parts(rates.clone_handle(), rates.len_f32),
                    BufferArg::from_raw_parts(products, cells),
                    BufferArg::from_raw_parts(state.clone_handle(), state.len_f32),
                    BufferArg::from_raw_parts(out.clone_handle(), out.len_f32),
                    chunks,
                    scale,
                    key_heads,
                    value_heads,
                    width / LANES,
                    CHUNK,
                );
            }
        }
        if chunks * CHUNK < rows {
            // SAFETY: as above.
            unsafe {
                gated_delta_net_kernel::launch_unchecked(
                    client,
                    count,
                    CubeDim::new_1d(LINES as u32),
                    LANES,
                    BufferArg::from_raw_parts(keys.clone_handle(), keys.len_f32),
                    BufferArg::from_raw_parts(values.clone_handle(), values.len_f32),
                    BufferArg::from_raw_parts(rates.clone_handle(), rates.len_f32),
                    BufferArg::from_raw_parts(state.clone_handle(), state.len_f32),
                    BufferArg::from_raw_parts(out.clone_handle(), out.len_f32),
                    chunks * CHUNK,
                    rows,
                    scale,
                    key_heads,
                    value_heads,
                    width / LANES,
                );
            }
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

/// `x / (1 + exp(-x))`. Below -88 that is 0 to f32 precision and `exp(-x)` overflows.
#[cube]
fn silu(x: f32) -> f32 {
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

#[cube(launch_unchecked)]
fn causal_depthwise_silu_kernel(
    recent: &[f32],
    x: &[f32],
    weight: &[f32],
    out: &mut [f32],
    #[comptime] channels: usize,
    #[comptime] kernel: usize,
) {
    let cell = ABSOLUTE_POS;
    if cell >= out.len() {
        terminate!();
    }
    let (row, channel) = (cell / channels, cell % channels);
    let history = comptime!(kernel - 1);
    let mut sum = f32::new(0.0);
    #[unroll]
    for i in 0..kernel {
        let value = row_of_both(recent, x, row + i, channel, channels, history);
        sum += value * weight[channel * kernel + i];
    }
    out[cell] = silu(sum);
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
fn delta_net_rates_kernel(
    alpha: &[f32],
    beta: &[f32],
    bias: &[f32],
    decay: &[f32],
    out: &mut [f32],
) {
    let i = ABSOLUTE_POS;
    if i >= alpha.len() {
        terminate!();
    }
    let head = i % bias.len();
    let x = alpha[i] + bias[head];
    // ggml's softplus.
    let mut soft = x;
    if x <= 20.0 {
        soft = f32::ln(1.0 + f32::exp(x));
    }
    out[2 * i] = f32::exp(soft * decay[head]);
    out[2 * i + 1] = 1.0 / (1.0 + f32::exp(-f32::max(beta[i], -88.0)));
}

/// Tokens `first..rows`, one by one. A thread a line, which it keeps to itself until the last token. In shared memory the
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
    first: usize,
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
    for row in first..rows {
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

/// For each token and key head, `2 * chunk` products: of each key of the token's chunk
/// with the token's own key, then with its query. Only those of keys that come before
/// the key, and not after the query, are read.
#[cube(launch_unchecked)]
fn chunk_products_kernel<N: Size>(
    keys: &[Vector<f32, N>],
    out: &mut [f32],
    #[comptime] key_heads: usize,
    #[comptime] vectors: usize,
    #[comptime] chunk: usize,
) {
    let cell = ABSOLUTE_POS;
    if cell >= out.len() {
        terminate!();
    }
    let other = cell % chunk;
    let with_query = cell / chunk % 2 == 1;
    let head = cell / (2 * chunk) % key_heads;
    let row = cell / (2 * chunk * key_heads);
    // A row has the queries of all heads, then the keys.
    let key_after = key_heads * vectors;
    let mut mine = (row * 2 * key_heads + head) * vectors;
    if !with_query {
        mine += key_after;
    }
    let theirs = ((row / chunk * chunk + other) * 2 * key_heads + head) * vectors + key_after;
    let mut sum = Vector::<f32, N>::new(0.0);
    #[unroll]
    for c in 0..vectors {
        sum = fma(keys[theirs + c], keys[mine + c], sum);
    }
    out[cell] = sum_of(sum);
}

/// [`gated_delta_net_kernel`] for `chunk` tokens at a time, reading and writing the line
/// once for all of them.
///
/// After some tokens of a chunk the line is `whole * line + sum_j parts[j] * key_j`, with
/// the line from before the chunk. What it says of a later key is then a sum of numbers:
/// the old line's product with that key, and those of the keys with each other.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gated_delta_net_chunks_kernel<N: Size>(
    keys: &[Vector<f32, N>],
    values: &[f32],
    rates: &[f32],
    products: &[f32],
    state: &mut [Vector<f32, N>],
    out: &mut [f32],
    chunks: usize,
    scale: f32,
    #[comptime] key_heads: usize,
    #[comptime] value_heads: usize,
    #[comptime] vectors: usize,
    #[comptime] chunk: usize,
) {
    let head = CUBE_POS_Y as usize;
    let line = CUBE_POS_X as usize * LINES + UNIT_POS as usize;
    let width = vectors * N::value();
    if line >= width {
        terminate!();
    }
    let kept_at = (head * width + line) * vectors;
    let key_head = head % key_heads;
    let mut kept = Array::<Vector<f32, N>>::new(vectors);
    #[unroll]
    for c in 0..vectors {
        kept[c] = state[kept_at + c];
    }
    let mut by_key = Array::<Vector<f32, N>>::new(chunk);
    let mut by_query = Array::<Vector<f32, N>>::new(chunk);
    let mut parts = Array::<f32>::new(chunk);
    for index in 0..chunks {
        let first = index * chunk;
        #[unroll]
        for i in 0..chunk {
            by_key[i] = Vector::new(0.0);
            by_query[i] = Vector::new(0.0);
        }
        #[unroll]
        for c in 0..vectors {
            let old = kept[c];
            #[unroll]
            for i in 0..chunk {
                let query = ((first + i) * 2 * key_heads + key_head) * vectors + c;
                by_query[i] = fma(old, keys[query], by_query[i]);
                by_key[i] = fma(old, keys[query + key_heads * vectors], by_key[i]);
            }
        }
        let mut whole = f32::new(1.0);
        #[unroll]
        for i in 0..chunk {
            let row = first + i;
            let at = row * value_heads + head;
            let product = (row * key_heads + key_head) * 2 * chunk;
            let keep = rates[2 * at];
            whole *= keep;
            let mut said = whole * sum_of(by_key[i]);
            #[unroll]
            for j in 0..i {
                parts[j] *= keep;
                said += parts[j] * products[product + j];
            }
            parts[i] = (values[at * width + line] - said) * rates[2 * at + 1];
            let mut answer = whole * sum_of(by_query[i]);
            #[unroll]
            for j in 0..i + 1 {
                answer += parts[j] * products[product + chunk + j];
            }
            out[at * width + line] = answer * scale;
        }
        #[unroll]
        for c in 0..vectors {
            let mut new = kept[c] * Vector::new(whole);
            #[unroll]
            for i in 0..chunk {
                let key = ((first + i) * 2 * key_heads + key_heads + key_head) * vectors + c;
                new = fma(Vector::new(parts[i]), keys[key], new);
            }
            kept[c] = new;
        }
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
