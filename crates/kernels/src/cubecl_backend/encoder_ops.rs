//! Device kernels for models that run one long pass and stop, such as text
//! embedders. The GPU counterpart of `crate::encoder`; the CPU kernels are the
//! references and `tests/encoder_ops_gpu.rs` holds these to them.
//!
//! The row count is a run-time argument in all of them. As a compile-time one
//! it builds a new pipeline for every text length: Harrier 270m took 251 ms a
//! text over 40 different lengths and 59 ms over 40 of the same.

use cubecl::frontend::FloatOps;
use cubecl::prelude::*;
use half::f16;
use ocelotl_core::Result;

use super::decoder_ops::{cell_count, cell_dim, check_len, resident, swap};
use super::delta_net_ops::silu;
use super::dispatch::wrapped;
use super::int8_linear::Rounded;
use super::packed_linear::signed_byte;
use super::{
    CubeClKernelBackend, WgpuDeviceBuffer, cubecl_wgpu_err, gpu_device, tree_max_shared,
    tree_sum_shared,
};
use crate::encoder::FullAttentionShape;
use crate::q8_0::{Q8_0_BLOCK_BYTES, QK8_0};
use crate::{DeviceTensor, KernelBackend};

const NORM_THREADS: u32 = 64;
/// Threads of a norm of one row, as a written token has: that row is all there
/// is to share out. For 2,560 values on an RX 6600, Vulkan and ROCm: 64 threads
/// take 16.5 and 11.7 us, 256 take 5.4 and 5.7, 512 take 3.8 and 4.7.
const ONE_ROW_NORM_THREADS: u32 = 512;
/// Values per vector load. An `BufferArg` still takes its length in values:
/// CubeCL divides by this, and a kernel's `len()` is in vectors.
const LANES: usize = 4;
/// Attention's output block for one workgroup, and the tile each thread holds.
const BLOCK: usize = 64;
const TILE: usize = 4;
/// Vectors of the inner dimension staged through shared memory at a time.
const STAGE: usize = 8;

/// How [`linear_rows_kernel`] divides its output: the rows and columns of one
/// workgroup's block, and of the tile each of its threads holds; and how many
/// vectors of the inner dimension it stages through shared memory at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LinearTiles {
    block: (usize, usize),
    tile: (usize, usize),
    stage: usize,
}

impl LinearTiles {
    const TINY: Self = Self::new((16, 32), (1, 2), 32);
    const SHORT: Self = Self::new((32, 32), (2, 2), 16);
    const MIDDLE: Self = Self::new((64, 64), (4, 4), 8);
    const LONG: Self = Self::new((128, 128), (8, 8), 8);
    /// [`Self::LONG`] for devices without its 32 KiB of shared memory.
    const LONG_SMALL: Self = Self::new((64, 128), (8, 4), 8);

    const fn new(block: (usize, usize), tile: (usize, usize), stage: usize) -> Self {
        Self { block, tile, stage }
    }

    /// Few rows are limited by waiting for the weights, so they want many small
    /// workgroups that each ask for a lot at once. Many rows are limited by
    /// arithmetic, so they want big tiles that reuse each load.
    ///
    /// Milliseconds for a Harrier 270m forward on an RX 6600: tiny against
    /// middle, 6.9 and 12.3 at 16 rows; short against middle, 9.1 and 12.7 at
    /// 32; middle against long, 17 and 21 at 128, 90 and 77 at 1024. Tune this
    /// on a whole model: timing one matrix over and over reads it from cache
    /// and picks the wrong tile for short texts.
    fn pick(rows: usize, shared_bytes: usize, precision: Precision) -> Self {
        match rows {
            0..=16 => Self::TINY,
            17..=32 => Self::SHORT,
            33..=256 => Self::MIDDLE,
            // The long tile's f16 pipeline did not finish building in 20 s.
            _ if precision == Precision::F16 => Self::LONG_SMALL,
            _ if Self::LONG.shared_bytes() > shared_bytes => Self::LONG_SMALL,
            _ => Self::LONG,
        }
    }

    /// For [`linear_dot_kernel`], whose rows are `vectors` of sixteen bytes.
    fn pick_bytes(rows: usize, vectors: usize) -> Self {
        match rows {
            // A long stage waits less often, unless its last pass is mostly
            // empty: Harrier 270m's rows are 40 vectors.
            0..=16 if vectors % Self::TINY.stage != 0 => Self {
                stage: 8,
                ..Self::TINY
            },
            0..=16 => Self::TINY,
            17..=32 => Self::SHORT,
            33..=256 => Self::MIDDLE,
            _ => Self::LONG_SMALL,
        }
    }

    fn shared_bytes(self) -> usize {
        (self.block.0 + self.block.1) * self.stage * LANES * size_of::<f32>()
    }
}

fn has_f16(client: &Client) -> bool {
    use cubecl::ir::features::TypeUsage;
    use cubecl::ir::{ElemType, FloatKind};
    let f16 = ElemType::Float(FloatKind::F16);
    let usage = client.features().type_usage(f16);
    usage.contains(TypeUsage::Buffer) && usage.contains(TypeUsage::Arithmetic)
}

/// One workgroup for each block of a `rows` by `cols` output.
fn tile_groups(rows: usize, cols: usize, block: (usize, usize)) -> Result<CubeCount> {
    let groups = |n: usize, block: usize| {
        u32::try_from(n.div_ceil(block))
            .ok()
            .filter(|n| *n <= 65_535)
            .ok_or_else(|| {
                cubecl_wgpu_err(format!("linear_rows_d: {n} is too many for one dispatch"))
            })
    };
    Ok(CubeCount::Static(
        groups(cols, block.1)?,
        groups(rows, block.0)?,
        1,
    ))
}

/// Whether to multiply bytes: where [`dp4a`] becomes the hardware's instruction,
/// and shared memory holds [`LinearTiles::pick_bytes`]. For WGSL, CubeCL spells
/// it out, at half the speed of multiplying floats.
pub(super) fn has_byte_dot(client: &Client) -> bool {
    matches!(client.name(), "wgpu<spirv>" | "cuda" | "hip")
        && client.properties().hardware.max_shared_memory_size >= 32 * 1024
}

/// The arithmetic of a [`RowsWeight`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Precision {
    #[default]
    F32,
    /// Weights stored as f16, and inputs rounded to it, with sums in f32. An
    /// input past 65,504 becomes infinite, so check that the result is finite.
    F16,
}

/// A linear weight on the device, for [`CubeClKernelBackend::linear_rows_d`].
pub struct RowsWeight {
    handle: cubecl::server::Handle,
    /// One f32 for each 32 inputs of each output, when the weight is Q8_0. Then
    /// `handle` holds the int8 values four to a word.
    scales: Option<cubecl::server::Handle>,
    in_features: usize,
    out_features: usize,
    /// Of the values once in shared memory, where they are not bytes.
    precision: Precision,
    /// `handle` holds bf16, two to a word. Products are those of the same values
    /// in f32, bit for bit.
    bf16: bool,
}

impl RowsWeight {
    /// `[out_features][in_features]` values on the device, in `precision`.
    pub(super) fn unpacked(
        handle: cubecl::server::Handle,
        in_features: usize,
        out_features: usize,
        precision: Precision,
    ) -> Self {
        Self {
            handle,
            scales: None,
            in_features,
            out_features,
            precision,
            bf16: false,
        }
    }

    /// The precision it was placed with, which may be wider than the one asked.
    pub fn precision(&self) -> Precision {
        self.precision
    }

    pub fn out_features(&self) -> usize {
        self.out_features
    }

    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// The weights, if they are in f32.
    pub(super) fn f32_handle(&self, op: &str) -> Result<cubecl::server::Handle> {
        if self.precision != Precision::F32 || self.bf16 || self.scales.is_some() {
            return Err(cubecl_wgpu_err(format!(
                "{op}: a weight that is not in f32"
            )));
        }
        Ok(self.handle.clone())
    }
}

/// Where each text of a batch sits when their rows are laid end to end, on the
/// device. Built once per forward and shared by every layer. A clone is the same
/// memory.
#[derive(Clone)]
pub struct TextSpans {
    /// `[first row, rows]` per text, then `past`.
    handle: cubecl::server::Handle,
    texts: usize,
    rows: usize,
    longest: usize,
    /// Positions before the first row, which a cache holds.
    past: usize,
}

/// How [`CubeClKernelBackend::rmsnorm_into_d`] rotates its rows.
#[derive(Clone, Copy)]
pub struct Turn<'a> {
    /// Cosines and sines, `[positions][width / 2]`.
    pub cos: &'a DeviceTensor,
    pub sin: &'a DeviceTensor,
    /// Rows that belong to one position.
    pub heads: usize,
    /// Values of a row that turn, the first ones: value `c` with `width / 2 + c`.
    pub width: usize,
}

impl TextSpans {
    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    pub(super) fn past(&self) -> usize {
        self.past
    }

    /// The buffer that holds `past`, and where in it.
    pub(super) fn past_buffer(&self) -> (cubecl::server::Handle, usize) {
        (self.handle.clone(), self.texts * 2)
    }

    /// Move the one text of `text_spans_after` to start after `past` positions,
    /// in the same memory, where a recording reads it.
    pub fn move_to(&mut self, past: usize) -> Result<()> {
        if self.texts != 1 {
            return Err(cubecl_wgpu_err("text_spans: more than one text to move"));
        }
        let at = u32::try_from(past).map_err(|_| cubecl_wgpu_err("text_spans: a long past"))?;
        let spans = [0, self.rows as u32, at];
        super::replay::overwrite(&gpu_device().client(), &self.handle, u32::as_bytes(&spans));
        self.past = past;
        Ok(())
    }
}

impl CubeClKernelBackend {
    /// Lay texts of these lengths end to end.
    pub fn text_spans(&self, lengths: &[usize]) -> Result<TextSpans> {
        self.spans(lengths, 0)
    }

    /// `rows` new rows of one text, after the `past` that a cache holds.
    ///
    /// Kernels that run for every token read `past` from the buffer, not as an
    /// argument. On ROCm CubeCL keeps a device buffer for each distinct set of
    /// arguments, up to 4,096 of them, and every small allocation searches past
    /// those: with `past` among them a decoder went from 41 to 70 ms a token.
    pub fn text_spans_after(&self, rows: usize, past: usize) -> Result<TextSpans> {
        self.spans(&[rows], past)
    }

    fn spans(&self, lengths: &[usize], past: usize) -> Result<TextSpans> {
        let mut spans = Vec::with_capacity(lengths.len() * 2 + 1);
        let mut rows = 0usize;
        for &n in lengths {
            let end = rows
                .checked_add(n)
                .filter(|end| n > 0 && u32::try_from(*end).is_ok());
            let end =
                end.ok_or_else(|| cubecl_wgpu_err("text_spans: a text is empty or too long"))?;
            spans.extend([rows as u32, n as u32]);
            rows = end;
        }
        let longest = lengths.iter().copied().max();
        let longest = longest.ok_or_else(|| cubecl_wgpu_err("text_spans: no texts"))?;
        spans.push(u32::try_from(past).map_err(|_| cubecl_wgpu_err("text_spans: a long past"))?);
        let client = gpu_device().client();
        Ok(TextSpans {
            handle: client.create_from_slice(u32::as_bytes(&spans)),
            texts: lengths.len(),
            rows,
            longest,
            past,
        })
    }

    /// `rmsnorm_d` with a workgroup per row in place of a thread per row.
    pub fn rmsnorm_rows_d(
        &self,
        x: &DeviceTensor,
        hidden: usize,
        weight: &DeviceTensor,
        eps: f32,
        out: &DeviceTensor,
    ) -> Result<()> {
        const OP: &str = "rmsnorm_rows_d";
        let (x, out) = (resident(OP, "x", x)?, resident(OP, "out", out)?);
        let weight = resident(OP, "weight", weight)?;
        let rows = whole_rows(OP, x, hidden)?;
        check_len(OP, "weight", weight, Some(hidden))?;
        check_len(OP, "out", out, Some(x.len_f32))?;
        let output = x.client.empty(size_of::<f32>() * out.len_f32);
        let threads = norm_threads(&x.client, rows);
        // SAFETY: lengths were checked above and the kernel stops past `rows`.
        unsafe {
            rmsnorm_rows_kernel::launch_unchecked(
                &x.client,
                wrapped(OP, rows)?,
                CubeDim::new_1d(threads),
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(weight.clone_handle(), hidden),
                BufferArg::from_raw_parts(output.clone(), out.len_f32),
                rows,
                hidden,
                eps,
                threads as usize,
            );
        }
        swap(out, output);
        Ok(())
    }

    /// `rmsnorm_rows_d`, with the normalized rows added to `residual`.
    pub fn rmsnorm_add_d(
        &self,
        x: &DeviceTensor,
        hidden: usize,
        weight: &DeviceTensor,
        eps: f32,
        residual: &DeviceTensor,
    ) -> Result<()> {
        const OP: &str = "rmsnorm_add_d";
        let (x, residual) = (resident(OP, "x", x)?, resident(OP, "residual", residual)?);
        let weight = resident(OP, "weight", weight)?;
        let rows = whole_rows(OP, x, hidden)?;
        check_len(OP, "weight", weight, Some(hidden))?;
        check_len(OP, "residual", residual, Some(x.len_f32))?;
        let output = x.client.empty(size_of::<f32>() * x.len_f32);
        let threads = norm_threads(&x.client, rows);
        // SAFETY: lengths were checked above and the kernel stops past `rows`.
        unsafe {
            rmsnorm_add_kernel::launch_unchecked(
                &x.client,
                wrapped(OP, rows)?,
                CubeDim::new_1d(threads),
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(weight.clone_handle(), hidden),
                BufferArg::from_raw_parts(residual.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(output.clone(), x.len_f32),
                rows,
                hidden,
                eps,
                threads as usize,
            );
        }
        swap(residual, output);
        Ok(())
    }

    /// `x += y`, and the norm of the new `x` as `rmsnorm_rows_d` makes it: the end of one
    /// block of a layer and the start of the next in one launch.
    pub fn add_rmsnorm_d(
        &self,
        x: &DeviceTensor,
        y: &DeviceTensor,
        weight: &DeviceTensor,
        eps: f32,
    ) -> Result<DeviceTensor> {
        const OP: &str = "add_rmsnorm_d";
        let normed = self.alloc(x.len())?;
        let (x, y) = (resident(OP, "x", x)?, resident(OP, "y", y)?);
        let weight = resident(OP, "weight", weight)?;
        let (hidden, out) = (weight.len_f32, resident(OP, "out", &normed)?);
        let rows = whole_rows(OP, x, hidden)?;
        check_len(OP, "y", y, Some(x.len_f32))?;
        let sum = x.client.empty(size_of::<f32>() * x.len_f32);
        let threads = norm_threads(&x.client, rows);
        // SAFETY: lengths were checked above and the kernel stops past `rows`.
        unsafe {
            add_rmsnorm_kernel::launch_unchecked(
                &x.client,
                wrapped(OP, rows)?,
                CubeDim::new_1d(threads),
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(y.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(weight.clone_handle(), hidden),
                BufferArg::from_raw_parts(sum.clone(), x.len_f32),
                BufferArg::from_raw_parts(out.clone_handle(), x.len_f32),
                rows,
                hidden,
                eps,
                threads as usize,
            );
        }
        swap(x, sum);
        Ok(normed)
    }

    /// `gate = silu(gate) * norm(x)`, the norm being that of `rmsnorm_rows_d`.
    pub fn silu_gate_rmsnorm_d(
        &self,
        gate: &DeviceTensor,
        x: &DeviceTensor,
        weight: &DeviceTensor,
        eps: f32,
    ) -> Result<()> {
        const OP: &str = "silu_gate_rmsnorm_d";
        let (gate, x) = (resident(OP, "gate", gate)?, resident(OP, "x", x)?);
        let weight = resident(OP, "weight", weight)?;
        let hidden = weight.len_f32;
        let rows = whole_rows(OP, x, hidden)?;
        check_len(OP, "gate", gate, Some(x.len_f32))?;
        let output = x.client.empty(size_of::<f32>() * x.len_f32);
        // SAFETY: lengths were checked above and the kernel stops past `rows`.
        unsafe {
            silu_gate_rmsnorm_kernel::launch_unchecked(
                &x.client,
                wrapped(OP, rows)?,
                CubeDim::new_1d(NORM_THREADS),
                BufferArg::from_raw_parts(gate.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(weight.clone_handle(), hidden),
                BufferArg::from_raw_parts(output.clone(), x.len_f32),
                rows,
                hidden,
                eps,
                NORM_THREADS as usize,
            );
        }
        swap(gate, output);
        Ok(())
    }

    /// `silu(gate) * up` for rows that hold `width` values of `gate`, then as many of
    /// `up`. `width` is a multiple of four.
    pub fn silu_gate_halves_d(&self, x: &DeviceTensor, width: usize) -> Result<DeviceTensor> {
        const OP: &str = "silu_gate_halves_d";
        let out = self.alloc(x.len() / 2)?;
        let (x, gated) = (resident(OP, "x", x)?, resident(OP, "out", &out)?);
        whole_rows(OP, x, 2 * width)?;
        if width % LANES != 0 {
            return Err(cubecl_wgpu_err(format!("{OP}: a width of {width}")));
        }
        // SAFETY: `x` is whole rows, and cells past the last end early.
        unsafe {
            silu_gate_halves_kernel::launch_unchecked(
                &x.client,
                cell_count(gated.len_f32 / LANES)?,
                cell_dim(),
                LANES,
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(gated.clone_handle(), gated.len_f32),
                width / LANES,
            );
        }
        Ok(out)
    }

    /// `rmsnorm_rows_d` written into `out` after the positions that `after` puts
    /// before these rows, or from its start, leaving the rest of it, as a cache
    /// wants. With `rope` the rows are rotated too.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_into_d(
        &self,
        x: &DeviceTensor,
        hidden: usize,
        weight: &DeviceTensor,
        eps: f32,
        rope: Option<Turn<'_>>,
        out: &DeviceTensor,
        after: Option<&TextSpans>,
    ) -> Result<()> {
        const OP: &str = "rmsnorm_into_d";
        let (x, out) = (resident(OP, "x", x)?, resident(OP, "out", out)?);
        let weight = resident(OP, "weight", weight)?;
        let rows = whole_rows(OP, x, hidden)?;
        check_len(OP, "weight", weight, Some(hidden))?;
        let (positions, past) = after.map_or((1, 0), |spans| (spans.rows, spans.past));
        let width = x.len_f32 / positions;
        let end = past
            .checked_mul(width)
            .and_then(|n| n.checked_add(x.len_f32));
        if x.len_f32 % positions != 0 || end.is_none_or(|n| n > out.len_f32) {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {} values for {positions} positions after {past}, into {}",
                x.len_f32, out.len_f32
            )));
        }
        let (cos, sin, heads, turned) = match rope {
            Some(Turn {
                cos,
                sin,
                heads,
                width: turned,
            }) => {
                let (cos, sin) = (resident(OP, "cos", cos)?, resident(OP, "sin", sin)?);
                if heads == 0 || turned == 0 || turned % 2 != 0 || turned > hidden {
                    return Err(cubecl_wgpu_err(format!(
                        "{OP}: {turned} values of {heads} heads of {hidden} turn"
                    )));
                }
                let needed = rows.div_ceil(heads) * turned / 2;
                for (name, table) in [("cos", cos), ("sin", sin)] {
                    if table.len_f32 < needed {
                        check_len(OP, name, table, Some(needed))?;
                    }
                }
                (cos, sin, heads, turned)
            }
            // Not read, but every binding needs a buffer.
            None => (weight, weight, 1, hidden),
        };
        let (spans, past_at) = match after {
            Some(spans) => spans.past_buffer(),
            None => (weight.clone_handle(), 0),
        };
        // SAFETY: lengths were checked above, `spans` holds `past` at `past_at`
        // where the kernel reads it, and the kernel stops past `rows`.
        unsafe {
            rmsnorm_into_kernel::launch_unchecked(
                &x.client,
                wrapped(OP, rows)?,
                CubeDim::new_1d(NORM_THREADS),
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(weight.clone_handle(), hidden),
                BufferArg::from_raw_parts(cos.clone_handle(), cos.len_f32),
                BufferArg::from_raw_parts(sin.clone_handle(), sin.len_f32),
                BufferArg::from_raw_parts(out.clone_handle(), out.len_f32),
                BufferArg::from_raw_parts(spans, past_at + 1),
                rows,
                width,
                past_at,
                hidden,
                heads,
                turned,
                rope.is_some(),
                after.is_some(),
                eps,
                NORM_THREADS as usize,
            );
        }
        Ok(())
    }

    /// `gate[r][c] = gelu(gate[r][c]) * table[r][offset + c]`, for a table of
    /// `stride` columns. Widths and `offset` are multiples of four.
    pub fn gelu_gate_columns_d(
        &self,
        gate: &DeviceTensor,
        rows: usize,
        table: &DeviceTensor,
        stride: usize,
        offset: usize,
    ) -> Result<()> {
        const OP: &str = "gelu_gate_columns_d";
        let (gate, table) = (resident(OP, "gate", gate)?, resident(OP, "table", table)?);
        let width = gate.len_f32.checked_div(rows).unwrap_or(0);
        if width == 0
            || gate.len_f32 != rows * width
            || offset + width > stride
            || [width, stride, offset].iter().any(|n| n % LANES != 0)
        {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {rows} rows of {} values at column {offset} of {stride}",
                gate.len_f32
            )));
        }
        check_len(OP, "table", table, rows.checked_mul(stride))?;
        let output = gate.client.empty(size_of::<f32>() * gate.len_f32);
        // SAFETY: the column window was checked to lie inside each table row.
        unsafe {
            gelu_gate_columns_kernel::launch_unchecked(
                &gate.client,
                cell_count(gate.len_f32 / LANES)?,
                cell_dim(),
                LANES,
                BufferArg::from_raw_parts(gate.clone_handle(), gate.len_f32),
                BufferArg::from_raw_parts(table.clone_handle(), table.len_f32),
                BufferArg::from_raw_parts(output.clone(), gate.len_f32),
                width / LANES,
                stride / LANES,
                offset / LANES,
            );
        }
        swap(gate, output);
        Ok(())
    }

    /// A copy of `x` from row `first` on. `width`, the values in a row, is a
    /// multiple of four.
    pub fn rows_from_d(
        &self,
        x: &DeviceTensor,
        width: usize,
        first: usize,
    ) -> Result<DeviceTensor> {
        const OP: &str = "rows_from_d";
        let x = resident(OP, "x", x)?;
        let skipped = first.checked_mul(width).filter(|n| *n < x.len_f32);
        let (Some(skipped), true) = (skipped, width != 0 && width % LANES == 0) else {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: row {first} of {} values, {width} in a row",
                x.len_f32
            )));
        };
        check_len(OP, "x", x, Some(x.len_f32 / width * width))?;
        let len = x.len_f32 - skipped;
        let out = self.alloc(len)?;
        // SAFETY: `skipped + len` is the length of `x`.
        unsafe {
            copy_from_kernel::launch_unchecked(
                &x.client,
                cell_count(len / LANES)?,
                cell_dim(),
                LANES,
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                BufferArg::from_raw_parts(resident(OP, "out", &out)?.clone_handle(), len),
                skipped / LANES,
            );
        }
        Ok(out)
    }

    /// Upload a `[out][in]` weight, `in_features` a multiple of four.
    ///
    /// F16 falls back to F32 where the device has no f16 arithmetic or the
    /// weight has a value f16 cannot hold.
    pub fn place_rows_weight(
        &self,
        weight_out_by_in: &[f32],
        in_features: usize,
        out_features: usize,
        precision: Precision,
    ) -> Result<RowsWeight> {
        if in_features == 0
            || out_features == 0
            || in_features % LANES != 0
            || out_features.checked_mul(in_features) != Some(weight_out_by_in.len())
        {
            return Err(cubecl_wgpu_err(format!(
                "place_rows_weight: {} weights are not {out_features}x{in_features} with a multiple of {LANES} inputs",
                weight_out_by_in.len()
            )));
        }
        let client = gpu_device().client();
        let fits = |w: &f32| w.abs() <= f16::MAX.to_f32();
        let half =
            precision == Precision::F16 && has_f16(&client) && weight_out_by_in.iter().all(fits);
        let (handle, precision) = if half {
            let narrow: Vec<f16> = weight_out_by_in.iter().map(|w| f16::from_f32(*w)).collect();
            (
                client.create_from_slice(f16::as_bytes(&narrow)),
                Precision::F16,
            )
        } else {
            let wide = f32::as_bytes(weight_out_by_in);
            (client.create_from_slice(wide), Precision::F32)
        };
        Ok(RowsWeight {
            handle,
            scales: None,
            in_features,
            out_features,
            precision,
            bf16: false,
        })
    }

    /// [`Self::place_rows_weight`] for bf16 `bits`, kept as they are: half the
    /// memory of f32, and half the reading for a product of one row. For more
    /// rows, each call widens the matrix into a transient f32 copy.
    pub fn place_rows_bf16(
        &self,
        bits: &[u16],
        in_features: usize,
        out_features: usize,
    ) -> Result<RowsWeight> {
        if in_features == 0
            || out_features == 0
            || in_features % LANES != 0
            || out_features.checked_mul(in_features) != Some(bits.len())
        {
            return Err(cubecl_wgpu_err(format!(
                "place_rows_bf16: {} weights are not {out_features}x{in_features} with a multiple of {LANES} inputs",
                bits.len()
            )));
        }
        let words: Vec<u32> = bits
            .chunks_exact(2)
            .map(|two| u32::from(two[0]) | (u32::from(two[1]) << 16))
            .collect();
        Ok(RowsWeight {
            handle: gpu_device()
                .client()
                .create_from_slice(u32::as_bytes(&words)),
            scales: None,
            in_features,
            out_features,
            precision: Precision::F32,
            bf16: true,
        })
    }

    /// Upload raw GGUF `block_q8_0` rows, kept in 8 bits on the device.
    pub fn place_rows_q8_0(
        &self,
        rows: &[u8],
        in_features: usize,
        out_features: usize,
    ) -> Result<RowsWeight> {
        let expected = (in_features / QK8_0)
            .checked_mul(Q8_0_BLOCK_BYTES)
            .and_then(|row| row.checked_mul(out_features));
        if in_features == 0
            || out_features == 0
            || in_features % QK8_0 != 0
            || expected != Some(rows.len())
        {
            return Err(cubecl_wgpu_err(format!(
                "place_rows_q8_0: {} bytes are not {out_features}x{in_features}",
                rows.len()
            )));
        }
        let blocks = || rows.chunks_exact(Q8_0_BLOCK_BYTES);
        let scales: Vec<f32> = blocks()
            .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect();
        let values: Vec<u8> = blocks().flat_map(|b| &b[2..]).copied().collect();
        let client = gpu_device().client();
        Ok(RowsWeight {
            handle: client.create_from_slice(&values),
            scales: Some(client.create_from_slice(f32::as_bytes(&scales))),
            in_features,
            out_features,
            precision: match has_f16(&client) {
                true => Precision::F16,
                false => Precision::F32,
            },
            bf16: false,
        })
    }

    /// `gate = gelu(gate) * up`, with the tanh form of GELU.
    pub fn gelu_gate_d(&self, gate: &DeviceTensor, up: &DeviceTensor) -> Result<()> {
        self.gate_d("gelu_gate_d", gate, up, Gate::Gelu)
    }

    /// `gate = silu(gate) * up`.
    pub fn silu_gate_d(&self, gate: &DeviceTensor, up: &DeviceTensor) -> Result<()> {
        self.gate_d("silu_gate_d", gate, up, Gate::Silu)
    }

    /// `gate = sigmoid(gate) * up`.
    pub fn sigmoid_gate_d(&self, gate: &DeviceTensor, up: &DeviceTensor) -> Result<()> {
        self.gate_d("sigmoid_gate_d", gate, up, Gate::Sigmoid)
    }

    fn gate_d(
        &self,
        op: &str,
        gate: &DeviceTensor,
        up: &DeviceTensor,
        activation: Gate,
    ) -> Result<()> {
        let (gate, up) = (resident(op, "gate", gate)?, resident(op, "up", up)?);
        check_len(op, "up", up, Some(gate.len_f32))?;
        if gate.len_f32 % LANES != 0 {
            return Err(cubecl_wgpu_err(format!(
                "{op}: {} values are not a multiple of {LANES}",
                gate.len_f32
            )));
        }
        let vectors = gate.len_f32 / LANES;
        let output = gate.client.empty(size_of::<f32>() * gate.len_f32);
        // SAFETY: the lengths are equal and the kernel stops past them.
        unsafe {
            gate_kernel::launch_unchecked(
                &gate.client,
                cell_count(vectors)?,
                cell_dim(),
                LANES,
                BufferArg::from_raw_parts(gate.clone_handle(), gate.len_f32),
                BufferArg::from_raw_parts(up.clone_handle(), gate.len_f32),
                BufferArg::from_raw_parts(output.clone(), gate.len_f32),
                activation,
            );
        }
        swap(gate, output);
        Ok(())
    }

    /// `linear_d` without a bias, reading four values per load. With Q8_0 weights
    /// it rounds `x` to 8 bits as well, except on WGSL.
    pub fn linear_rows_d(
        &self,
        x: &DeviceTensor,
        weight: &RowsWeight,
        out: &DeviceTensor,
    ) -> Result<()> {
        const OP: &str = "linear_rows_d";
        let (x, out) = (resident(OP, "x", x)?, resident(OP, "out", out)?);
        let (in_features, out_features) = (weight.in_features, weight.out_features);
        if x.len_f32 == 0 || x.len_f32 % in_features != 0 {
            return Err(cubecl_wgpu_err(format!(
                "{OP}: {} values are not rows of {in_features}",
                x.len_f32
            )));
        }
        let rows = x.len_f32 / in_features;
        check_len(OP, "out", out, rows.checked_mul(out_features))?;
        run_linear_rows(x, weight, rows, out)
    }

    /// The device counterpart of [`crate::CpuKernelBackend::attention_full`]:
    /// scores, softmax and weighted values as three kernels. Each text of
    /// `spans` attends only to itself; `shape.rows` is the rows of all of them.
    /// `head_dim` must be a multiple of four.
    ///
    /// With `shape.past`, `spans` holds one text, the new rows after as many
    /// (`text_spans_after`). `k` and `v` may be longer than `past + rows`: a
    /// cache with room left.
    ///
    /// Scores take `texts * q_heads * longest^2` values, so batch texts of
    /// similar length together.
    pub fn attention_full_d(
        &self,
        q: &DeviceTensor,
        k: &DeviceTensor,
        v: &DeviceTensor,
        spans: &TextSpans,
        shape: FullAttentionShape,
        out: &DeviceTensor,
    ) -> Result<()> {
        const OP: &str = "attention_full_d";
        let (q, k) = (resident(OP, "q", q)?, resident(OP, "k", k)?);
        let (v, out) = (resident(OP, "v", v)?, resident(OP, "out", out)?);
        let FullAttentionShape {
            rows,
            past,
            q_heads,
            kv_heads,
            head_dim,
            causal,
            window,
            scale,
        } = shape;
        if rows != spans.rows
            || !shape.is_valid()
            || head_dim % LANES != 0
            || past != spans.past
            || (past != 0 && spans.texts != 1)
        {
            return Err(cubecl_wgpu_err(format!("{OP}: invalid shape {shape:?}")));
        }
        let q_len = rows.checked_mul(q_heads * head_dim);
        let kv_len = past
            .checked_add(rows)
            .and_then(|n| n.checked_mul(kv_heads * head_dim));
        check_len(OP, "q", q, q_len)?;
        for (name, buf) in [("k", k), ("v", v)] {
            if kv_len.is_none_or(|n| buf.len_f32 < n) {
                check_len(OP, name, buf, kv_len)?;
            }
        }
        check_len(OP, "out", out, q_len)?;
        let (longest, grids) = (spans.longest, spans.texts * q_heads);
        // Columns of the scores: every key of the longest text.
        let columns = past + longest;
        // No window is one that holds every row.
        let window = window.unwrap_or(columns).min(columns);
        let cells = longest
            .checked_mul(columns)
            .and_then(|n| n.checked_mul(grids))
            .filter(|n| u32::try_from(*n).is_ok())
            .filter(|_| columns <= 65_535 && grids <= 65_535)
            .ok_or_else(|| {
                cubecl_wgpu_err(format!(
                    "{OP}: {} texts of up to {longest} rows is too many",
                    spans.texts
                ))
            })?;

        if causal && spans.texts == 1 && rows <= FEW_ROWS {
            return few_rows_attention(q, k, v, spans, shape, out);
        }
        let client = &q.client;
        let scores = client.empty(cells * size_of::<f32>());
        let probs = client.empty(cells * size_of::<f32>());
        let output = client.empty(out.len_f32 * size_of::<f32>());
        let (blocks, grids) = (longest.div_ceil(BLOCK) as u32, grids as u32);
        let across = columns.div_ceil(BLOCK) as u32;
        // SAFETY: `text_spans` wrote two values per text, and one more.
        let spans_arg =
            || unsafe { BufferArg::from_raw_parts(spans.handle.clone(), spans.texts * 2) };
        let side = (BLOCK / TILE) as u32;
        let vectors = head_dim / LANES;
        // SAFETY: lengths were checked above, and every kernel bounds the rows
        // and columns it touches by `rows` and `head_dim`.
        unsafe {
            attention_scores_kernel::launch_unchecked(
                client,
                CubeCount::Static(across, blocks, grids),
                CubeDim::new_2d(side, side),
                LANES,
                BufferArg::from_raw_parts(q.clone_handle(), q.len_f32),
                BufferArg::from_raw_parts(k.clone_handle(), k.len_f32),
                BufferArg::from_raw_parts(scores.clone(), cells),
                spans_arg(),
                columns,
                past,
                window,
                vectors,
                q_heads,
                kv_heads,
                causal,
                scale,
            );
            attention_softmax_kernel::launch_unchecked(
                client,
                CubeCount::Static(longest as u32, grids, 1),
                CubeDim::new_1d(NORM_THREADS),
                BufferArg::from_raw_parts(scores, cells),
                BufferArg::from_raw_parts(probs.clone(), cells),
                spans_arg(),
                columns,
                past,
                window,
                q_heads,
                causal,
            );
            attention_values_kernel::launch_unchecked(
                client,
                CubeCount::Static(vectors.div_ceil(BLOCK) as u32, blocks, grids),
                CubeDim::new_2d(side, side),
                LANES,
                BufferArg::from_raw_parts(probs, cells),
                BufferArg::from_raw_parts(v.clone_handle(), v.len_f32),
                BufferArg::from_raw_parts(output.clone(), out.len_f32),
                spans_arg(),
                columns,
                past,
                window,
                vectors,
                q_heads,
                kv_heads,
                causal,
            );
        }
        swap(out, output);
        Ok(())
    }
}

/// [`CubeClKernelBackend::linear_rows_d`] for one row. Its smallest block is 16
/// rows and costs the same for one. Lengths were checked there, and there are
/// at most 65,535 outputs. Two rows would read the weights twice, which loses
/// on a matrix too big for the cache.
fn linear_one_row(x: &WgpuDeviceBuffer, weight: &RowsWeight, out: &WgpuDeviceBuffer) {
    let (in_features, out_features) = (weight.in_features, weight.out_features);
    let client = &x.client;
    let output = client.empty(size_of::<f32>() * out.len_f32);
    let count = CubeCount::Static(out_features as u32, 1, 1);
    let dim = CubeDim::new_1d(NORM_THREADS);
    // SAFETY: each length is what its buffer holds; a cube reads one row of
    // weights and writes the one output that is its own.
    unsafe {
        let x = BufferArg::from_raw_parts(x.clone_handle(), x.len_f32);
        let values = in_features * out_features;
        let w = |len| BufferArg::from_raw_parts(weight.handle.clone(), len);
        let o = BufferArg::from_raw_parts(output.clone(), out.len_f32);
        let vectors = in_features / LANES;
        match weight.precision {
            Precision::F32 if weight.bf16 => linear_one_row_bf16_kernel::launch_unchecked(
                client,
                count,
                dim,
                LANES,
                LANES / 2,
                x,
                w(values / 2),
                o,
                vectors,
            ),
            Precision::F32 => linear_one_row_kernel::launch_unchecked::<f32>(
                client,
                count,
                dim,
                LANES,
                x,
                w(values),
                o,
                vectors,
            ),
            Precision::F16 => linear_one_row_kernel::launch_unchecked::<f16>(
                client,
                count,
                dim,
                LANES,
                x,
                w(values),
                o,
                vectors,
            ),
        }
    }
    swap(out, output);
}

/// One cube per output; its threads share out the inner dimension.
#[cube(launch_unchecked)]
fn linear_one_row_kernel<W: Float, N: Size>(
    x: &[Vector<f32, N>],
    weight: &[Vector<W, N>],
    output: &mut [f32],
    vectors: usize,
) {
    let column = CUBE_POS_X as usize;
    let tid = UNIT_POS as usize;
    let threads = CUBE_DIM as usize;
    let mut acc = Vector::<f32, N>::new(0.0);
    for k in range_stepped(tid, vectors, threads) {
        let w = Vector::<f32, N>::cast_from(weight[column * vectors + k]);
        acc = fma(x[k], w, acc);
    }
    add_up_one_row(acc, output, column);
}

/// [`linear_one_row_kernel`] for bf16 weights, two to a word, adding in the same
/// order.
#[cube(launch_unchecked)]
fn linear_one_row_bf16_kernel<N: Size, H: Size>(
    x: &[Vector<f32, N>],
    weight: &[Vector<u32, H>],
    output: &mut [f32],
    vectors: usize,
) {
    let column = CUBE_POS_X as usize;
    let mut acc = Vector::<f32, N>::new(0.0);
    for k in range_stepped(UNIT_POS as usize, vectors, CUBE_DIM as usize) {
        acc = fma(x[k], widened(weight[column * vectors + k]), acc);
    }
    add_up_one_row(acc, output, column);
}

/// Four bf16 values as f32. The bits of one are the upper half of the other's.
#[cube]
fn widened<N: Size, H: Size>(pairs: Vector<u32, H>) -> Vector<f32, N> {
    let mut wide = Vector::<f32, N>::new(0.0);
    #[unroll]
    for w in 0..LANES / 2 {
        let pair = pairs.extract(w);
        wide.insert(w * 2, f32::reinterpret(pair << 16));
        wide.insert(w * 2 + 1, f32::reinterpret(pair & 0xffff_0000));
    }
    wide
}

#[cube(launch_unchecked)]
fn widen_kernel<N: Size, H: Size>(bits: &[Vector<u32, H>], out: &mut [Vector<f32, N>]) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        out[i] = widened(bits[i]);
    }
}

/// Add up the cube's `acc` and write output `column`.
#[cube]
fn add_up_one_row<N: Size>(acc: Vector<f32, N>, output: &mut [f32], column: usize) {
    let tid = UNIT_POS as usize;
    let threads = CUBE_DIM as usize;
    let mut sum = f32::new(0.0);
    #[unroll]
    for l in 0..N::value() {
        sum += acc.extract(l);
    }
    let mut sums = Shared::<[f32]>::new_slice(64usize);
    sums[tid] = sum;
    sync_cube();
    tree_sum_shared(&mut sums, tid, threads);
    if tid == 0 {
        output[column] = sums[0];
    }
}

/// [`CubeClKernelBackend::linear_rows_d`], whose lengths have been checked.
pub(super) fn run_linear_rows(
    x: &WgpuDeviceBuffer,
    weight: &RowsWeight,
    rows: usize,
    out: &WgpuDeviceBuffer,
) -> Result<()> {
    let (in_features, out_features) = (weight.in_features, weight.out_features);
    let hardware = &x.client.properties().hardware;
    let LinearTiles { block, tile, stage } =
        LinearTiles::pick(rows, hardware.max_shared_memory_size, weight.precision);
    if let Some(scales) = weight.scales.as_ref().filter(|_| has_byte_dot(&x.client)) {
        return linear_rows_dot(x, weight, scales, rows, out);
    }
    if rows == 1 && weight.scales.is_none() && out_features <= 65_535 {
        linear_one_row(x, weight, out);
        return Ok(());
    }
    if weight.bf16 {
        let values = in_features * out_features;
        let wide = x.client.empty(size_of::<f32>() * values);
        // SAFETY: `in_features` is a multiple of four, so the weight is whole
        // vectors, and both lengths are what the buffers hold.
        unsafe {
            widen_kernel::launch_unchecked(
                &x.client,
                cell_count(values / LANES)?,
                cell_dim(),
                LANES,
                LANES / 2,
                BufferArg::from_raw_parts(weight.handle.clone(), values / 2),
                BufferArg::from_raw_parts(wide.clone(), values),
            );
        }
        let wide = RowsWeight::unpacked(wide, in_features, out_features, Precision::F32);
        return run_linear_rows(x, &wide, rows, out);
    }
    let (down, across) = (block.0 / tile.0, block.1 / tile.1);
    let (values, blocks) = (
        in_features * out_features,
        in_features * out_features / QK8_0,
    );
    // The kernel is compiled to read either the first of these or the other
    // two. What it does not read is bound to a buffer that is there.
    let array = |handle: &cubecl::server::Handle, len: usize| {
        // SAFETY: each length below is what that buffer holds, or fewer.
        unsafe { BufferArg::from_raw_parts(handle.clone(), len) }
    };
    // Q8_0 weights are a byte each: as `W`, which is four at most, a quarter as many.
    let unpacked = if weight.scales.is_some() {
        values / LANES
    } else {
        values
    };
    let weights = || array(&weight.handle, unpacked);
    let words = || array(&weight.handle, values / LANES);
    let scales = || array(weight.scales.as_ref().unwrap_or(&weight.handle), blocks);
    let output = x.client.empty(size_of::<f32>() * out.len_f32);
    // SAFETY: lengths were checked above, and the kernel bounds every row
    // and output it reads or writes.
    unsafe {
        match weight.precision {
            Precision::F32 => linear_rows_kernel::launch_unchecked::<f32>(
                &x.client,
                tile_groups(rows, out_features, block)?,
                CubeDim::new_2d(across as u32, down as u32),
                LANES,
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                weights(),
                words(),
                scales(),
                BufferArg::from_raw_parts(output.clone(), out.len_f32),
                rows,
                in_features / LANES,
                out_features,
                block.0,
                block.1,
                tile.0,
                tile.1,
                down * across,
                stage,
                weight.scales.is_some(),
            ),
            Precision::F16 => linear_rows_kernel::launch_unchecked::<f16>(
                &x.client,
                tile_groups(rows, out_features, block)?,
                CubeDim::new_2d(across as u32, down as u32),
                LANES,
                BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
                weights(),
                words(),
                scales(),
                BufferArg::from_raw_parts(output.clone(), out.len_f32),
                rows,
                in_features / LANES,
                out_features,
                block.0,
                block.1,
                tile.0,
                tile.1,
                down * across,
                stage,
                weight.scales.is_some(),
            ),
        }
    }
    swap(out, output);
    Ok(())
}

/// [`CubeClKernelBackend::linear_rows_d`] for Q8_0 weights where bytes multiply
/// fast: round the inputs to 8 bits too, in blocks of 32. `out` has been checked
/// to hold `rows` rows.
fn linear_rows_dot(
    x: &WgpuDeviceBuffer,
    weight: &RowsWeight,
    scales: &cubecl::server::Handle,
    rows: usize,
    out: &WgpuDeviceBuffer,
) -> Result<()> {
    let weight_bytes = Rounded {
        bytes: weight.handle.clone(),
        scales: scales.clone(),
        group: QK8_0,
    };
    let shape = (rows, weight.in_features, weight.out_features);
    let output = run_linear_dot(&x.client, round_rows(x, QK8_0)?, weight_bytes, QK8_0, shape)?;
    swap(out, output);
    Ok(())
}

/// `x[rows][k] · w[width][k]ᵀ` with the integer dot instruction, for a device
/// that [`has_byte_dot`]. Inputs share a scale by 32, weights by `group`, which
/// is a multiple of that and divides `k`.
pub(super) fn run_linear_dot(
    client: &Client,
    x: Rounded,
    w: Rounded,
    group: usize,
    (rows, k, width): (usize, usize, usize),
) -> Result<cubecl::server::Handle> {
    let vectors = k / (LANES * LANES);
    let LinearTiles { block, tile, stage } = LinearTiles::pick_bytes(rows, vectors);
    let (down, across) = (block.0 / tile.0, block.1 / tile.1);
    let output = client.empty(size_of::<f32>() * rows * width);
    // SAFETY: each length is what its buffer holds, and the kernel bounds every
    // row and output it reads or writes.
    unsafe {
        linear_dot_kernel::launch_unchecked(
            client,
            tile_groups(rows, width, block)?,
            CubeDim::new_2d(across as u32, down as u32),
            LANES,
            BufferArg::from_raw_parts(x.bytes, rows * k / LANES),
            BufferArg::from_raw_parts(x.scales, rows * k / QK8_0),
            BufferArg::from_raw_parts(w.bytes, width * k / LANES),
            BufferArg::from_raw_parts(w.scales, width * k / group),
            BufferArg::from_raw_parts(output.clone(), rows * width),
            rows,
            vectors,
            width,
            block.0,
            block.1,
            tile.0,
            tile.1,
            down * across,
            stage,
            group / QK8_0,
            // CubeCL spells the dot out for LLVM, which then takes seconds a
            // pipeline to compile this unrolled, for code that is no faster.
            client.name() != "hip",
        );
    }
    Ok(output)
}

/// `x` in signed bytes, each `group` values with one scale. A NaN or an infinity among
/// them ends up in the scale, so it reaches every product of its group.
pub(super) fn round_rows(x: &WgpuDeviceBuffer, group: usize) -> Result<Rounded> {
    let (client, blocks) = (&x.client, x.len_f32 / group);
    let rounded = Rounded {
        bytes: client.empty(x.len_f32),
        scales: client.empty(blocks * size_of::<f32>()),
        group,
    };
    // SAFETY: each length is what its buffer holds, and the kernel stops at
    // `blocks`.
    unsafe {
        round_rows_kernel::launch_unchecked(
            client,
            cell_count(blocks)?,
            cell_dim(),
            LANES,
            BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
            BufferArg::from_raw_parts(rounded.bytes.clone(), x.len_f32 / LANES),
            BufferArg::from_raw_parts(rounded.scales.clone(), blocks),
            blocks,
            group,
        );
    }
    Ok(rounded)
}

/// Up to this many rows a causal text is attended by [`few_rows_attention`].
const FEW_ROWS: usize = 4;
/// Threads of [`few_rows_softmax_kernel`], each with its own keys.
const KEY_THREADS: usize = 256;
/// Threads of [`few_rows_scores_kernel`] that share out one key, and the keys
/// it scores at once.
const SCORE_THREADS: usize = 32;
const SCORE_KEYS: usize = 8;
/// Keys of one of its cubes.
const CUBE_KEYS: usize = 64;
/// Threads of [`few_rows_values_kernel`]: vectors of the output by shares of
/// the keys.
const OUT_THREADS: usize = 16;
const SHARES: usize = 16;

/// [`CubeClKernelBackend::attention_full_d`] for a few new rows, as a decoder
/// with a cache makes. The blocked kernels compute 64 rows whatever they are
/// given; these split one row's keys over a cube. Shapes were checked there.
fn few_rows_attention(
    q: &WgpuDeviceBuffer,
    k: &WgpuDeviceBuffer,
    v: &WgpuDeviceBuffer,
    spans: &TextSpans,
    shape: FullAttentionShape,
    out: &WgpuDeviceBuffer,
) -> Result<()> {
    let FullAttentionShape {
        rows,
        q_heads,
        kv_heads,
        head_dim,
        window,
        scale,
        ..
    } = shape;
    let client = &q.client;
    // Every row `k` has room for, not only those read so far: an argument or a
    // length that changes with each token fills CubeCL's cache of arguments.
    let columns = k.len_f32 / (kv_heads * head_dim);
    let window = window.unwrap_or(columns).min(columns);
    let probs_len = columns
        .checked_mul(rows * q_heads)
        .filter(|n| u32::try_from(*n).is_ok())
        .ok_or_else(|| cubecl_wgpu_err("attention_full_d: too much room in the cache"))?;
    let probs = client.empty(probs_len * size_of::<f32>());
    let output = client.empty(out.len_f32 * size_of::<f32>());
    let vectors = head_dim / LANES;
    // For as many keys as a row can ever see. Those it does not see yet cost a
    // cube each that has nothing to do.
    let blocks = u32::try_from(window.div_ceil(CUBE_KEYS))
        .ok()
        .filter(|n| *n <= 65_535)
        .ok_or_else(|| cubecl_wgpu_err("attention_full_d: too many keys for one dispatch"))?;
    // `text_spans_after` put `past` behind its one text.
    let spans_arg = || unsafe { BufferArg::from_raw_parts(spans.handle.clone(), 3) };
    // SAFETY: the caller checked every length against the shape, and the
    // kernels bound keys by `past` and the row, and vectors by `vectors`.
    unsafe {
        few_rows_scores_kernel::launch_unchecked(
            client,
            CubeCount::Static(blocks, q_heads as u32, rows as u32),
            CubeDim::new_1d((SCORE_THREADS * SCORE_KEYS) as u32),
            LANES,
            BufferArg::from_raw_parts(q.clone_handle(), q.len_f32),
            BufferArg::from_raw_parts(k.clone_handle(), k.len_f32),
            BufferArg::from_raw_parts(probs.clone(), probs_len),
            spans_arg(),
            columns,
            window,
            vectors,
            q_heads,
            kv_heads,
            scale,
        );
        few_rows_softmax_kernel::launch_unchecked(
            client,
            CubeCount::Static(q_heads as u32, rows as u32, 1),
            CubeDim::new_1d(KEY_THREADS as u32),
            BufferArg::from_raw_parts(probs.clone(), probs_len),
            spans_arg(),
            columns,
            window,
            q_heads,
        );
        few_rows_values_kernel::launch_unchecked(
            client,
            CubeCount::Static(
                vectors.div_ceil(OUT_THREADS) as u32,
                q_heads as u32,
                rows as u32,
            ),
            CubeDim::new_1d((OUT_THREADS * SHARES) as u32),
            LANES,
            BufferArg::from_raw_parts(probs, probs_len),
            BufferArg::from_raw_parts(v.clone_handle(), v.len_f32),
            BufferArg::from_raw_parts(output.clone(), out.len_f32),
            spans_arg(),
            columns,
            window,
            vectors,
            q_heads,
            kv_heads,
        );
    }
    swap(out, output);
    Ok(())
}

/// `q . k * scale` for the keys a row sees, 64 to a cube.
///
/// Threads side by side read vectors side by side, all of one key. With a key to
/// each thread they read 4 KiB apart, and this took five times as long as adding
/// up as many values.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn few_rows_scores_kernel<N: Size>(
    q: &[Vector<f32, N>],
    k: &[Vector<f32, N>],
    scores: &mut [f32],
    spans: &[u32],
    columns: usize,
    window: usize,
    #[comptime] vectors: usize,
    #[comptime] q_heads: usize,
    #[comptime] kv_heads: usize,
    scale: f32,
) {
    let past = spans[2] as usize;
    let h = CUBE_POS_Y as usize;
    let row = CUBE_POS_Z as usize;
    let seen = past + row + 1;
    let first = first_seen(past + row, window, true) + CUBE_POS_X as usize * CUBE_KEYS;
    if first >= seen {
        terminate!();
    }
    let kh = h / (q_heads / kv_heads);
    let base = (row * q_heads + h) * columns;
    let from = (row * q_heads + h) * vectors;
    let tid = UNIT_POS as usize;
    let (part, mine) = (tid % SCORE_THREADS, tid / SCORE_THREADS);
    let mut parts = Shared::<[f32]>::new_slice(CUBE_KEYS * SCORE_THREADS);
    #[unroll]
    for step in 0..CUBE_KEYS / SCORE_KEYS {
        let slot = step * SCORE_KEYS + mine;
        let mut acc = Vector::<f32, N>::new(0.0);
        if first + slot < seen {
            let key = ((first + slot) * kv_heads + kh) * vectors;
            #[unroll]
            for turn in 0..vectors.div_ceil(SCORE_THREADS) {
                let c = turn * SCORE_THREADS + part;
                if c < vectors {
                    acc = fma(q[from + c], k[key + c], acc);
                }
            }
        }
        let mut sum = f32::new(0.0);
        #[unroll]
        for l in 0..N::value() {
            sum += acc.extract(l);
        }
        parts[slot * SCORE_THREADS + part] = sum;
    }
    sync_cube();
    // Four threads to a key, then one.
    let (slot, quarter) = (tid % CUBE_KEYS, tid / CUBE_KEYS);
    let share = comptime!(CUBE_KEYS * SCORE_THREADS / (SCORE_THREADS * SCORE_KEYS));
    let mut sum = f32::new(0.0);
    #[unroll]
    for i in 0..share {
        sum += parts[slot * SCORE_THREADS + quarter * share + i];
    }
    sync_cube();
    parts[tid] = sum;
    sync_cube();
    if quarter == 0 && first + slot < seen {
        let mut score = parts[slot];
        #[unroll]
        for other in 1..comptime!(SCORE_THREADS * SCORE_KEYS / CUBE_KEYS) {
            score += parts[other * CUBE_KEYS + slot];
        }
        scores[base + first + slot] = score * scale;
    }
}

/// Softmax over the scores of the keys a row sees, in place, one cube per head
/// and row. A thread reads back only what it wrote.
#[cube(launch_unchecked)]
fn few_rows_softmax_kernel(
    probs: &mut [f32],
    spans: &[u32],
    columns: usize,
    window: usize,
    #[comptime] q_heads: usize,
) {
    let past = spans[2] as usize;
    let row = CUBE_POS_Y as usize;
    let tid = UNIT_POS as usize;
    let threads = CUBE_DIM as usize;
    let seen = past + row + 1;
    let start = first_seen(past + row, window, true);
    let base = (row * q_heads + CUBE_POS_X as usize) * columns;
    let mut red = Shared::<[f32]>::new_slice(KEY_THREADS);
    let mut max = f32::new(-3.0e38);
    for j in range_stepped(start + tid, seen, threads) {
        max = f32::max(max, probs[base + j]);
    }
    red[tid] = max;
    sync_cube();
    tree_max_shared(&mut red, tid, threads);
    let max = red[0];
    sync_cube();
    let mut sum = f32::new(0.0);
    for j in range_stepped(start + tid, seen, threads) {
        let p = f32::exp(probs[base + j] - max);
        probs[base + j] = p;
        sum += p;
    }
    red[tid] = sum;
    sync_cube();
    tree_sum_shared(&mut red, tid, threads);
    let inv = f32::new(1.0) / red[0];
    for j in range_stepped(start + tid, seen, threads) {
        probs[base + j] *= inv;
    }
}

/// `out[row][h] = sum_j probs[row][h][j] * v_j`. Each thread sums a share of the
/// keys for one vector of the head, and the shares are added in shared memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn few_rows_values_kernel<N: Size>(
    probs: &[f32],
    v: &[Vector<f32, N>],
    out: &mut [Vector<f32, N>],
    spans: &[u32],
    columns: usize,
    window: usize,
    #[comptime] vectors: usize,
    #[comptime] q_heads: usize,
    #[comptime] kv_heads: usize,
) {
    let past = spans[2] as usize;
    let tid = UNIT_POS as usize;
    let (lane, share) = (tid % OUT_THREADS, tid / OUT_THREADS);
    let c = CUBE_POS_X as usize * OUT_THREADS + lane;
    let h = CUBE_POS_Y as usize;
    let row = CUBE_POS_Z as usize;
    let kh = h / (q_heads / kv_heads);
    let base = (row * q_heads + h) * columns;
    let start = first_seen(past + row, window, true);
    let mut acc = Vector::<f32, N>::new(0.0);
    if c < vectors {
        for j in range_stepped(start + share, past + row + 1, SHARES) {
            let p = Vector::new(probs[base + j]);
            acc = fma(p, v[(j * kv_heads + kh) * vectors + c], acc);
        }
    }
    let mut shares = Shared::<[Vector<f32, N>]>::new_slice(OUT_THREADS * SHARES);
    shares[tid] = acc;
    sync_cube();
    if share == 0 && c < vectors {
        let mut sum = Vector::<f32, N>::new(0.0);
        #[unroll]
        for s in 0..SHARES {
            sum += shares[s * OUT_THREADS + lane];
        }
        out[(row * q_heads + h) * vectors + c] = sum;
    }
}

/// The rows of `hidden` values in `x`, which must be whole.
fn whole_rows(op: &str, x: &WgpuDeviceBuffer, hidden: usize) -> Result<usize> {
    if hidden == 0 || x.len_f32 == 0 || x.len_f32 % hidden != 0 {
        return Err(cubecl_wgpu_err(format!(
            "{op}: {} values are not rows of {hidden}",
            x.len_f32
        )));
    }
    Ok(x.len_f32 / hidden)
}

/// The row a cube of the norm kernels works on.
#[cube]
fn cube_row() -> usize {
    CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize
}

/// Threads for a norm of `rows` rows, a power of two. Two rows and more keep the
/// 64 that their sums have always been split over.
fn norm_threads(client: &Client, rows: usize) -> u32 {
    if rows > 1 {
        return NORM_THREADS;
    }
    let hardware = &client.properties().hardware;
    let most = hardware.max_units_per_cube.min(hardware.max_cube_dim.0);
    // The largest power of two within `most`.
    let most = 1 << most.max(1).ilog2();
    ONE_ROW_NORM_THREADS.min(most).max(NORM_THREADS)
}

/// `1 / rms` of the row at `start`. Each thread of the cube sums the squares of
/// a strided slice and the partials are summed by halving, as in
/// `layer_norm_row_f32`.
#[cube]
fn inverse_rms(
    x: &[f32],
    start: usize,
    #[comptime] hidden: usize,
    eps: f32,
    #[comptime] room: usize,
) -> f32 {
    let tid = UNIT_POS as usize;
    let threads = CUBE_DIM as usize;
    let mut sums = Shared::<[f32]>::new_slice(room);
    let mut sum = f32::new(0.0);
    for c in range_stepped(tid, hidden, threads) {
        let v = x[start + c];
        sum += v * v;
    }
    sums[tid] = sum;
    sync_cube();
    tree_sum_shared(&mut sums, tid, threads);
    f32::new(1.0) / f32::sqrt(sums[0] / f32::cast_from(hidden as u32) + eps)
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn rmsnorm_add_kernel(
    x: &[f32],
    weight: &[f32],
    residual: &[f32],
    output: &mut [f32],
    rows: usize,
    #[comptime] hidden: usize,
    eps: f32,
    #[comptime] threads: usize,
) {
    let row = cube_row();
    if row >= rows {
        terminate!();
    }
    let start = row * hidden;
    let inv = inverse_rms(x, start, hidden, eps, threads);
    for c in range_stepped(UNIT_POS as usize, hidden, CUBE_DIM as usize) {
        output[start + c] = residual[start + c] + x[start + c] * inv * weight[c];
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn add_rmsnorm_kernel(
    x: &[f32],
    y: &[f32],
    weight: &[f32],
    sum: &mut [f32],
    output: &mut [f32],
    rows: usize,
    #[comptime] hidden: usize,
    eps: f32,
    #[comptime] threads: usize,
) {
    let row = cube_row();
    if row >= rows {
        terminate!();
    }
    let start = row * hidden;
    let tid = UNIT_POS as usize;
    let mut sums = Shared::<[f32]>::new_slice(threads);
    let mut squares = f32::new(0.0);
    for c in range_stepped(tid, hidden, threads) {
        let v = x[start + c] + y[start + c];
        squares += v * v;
    }
    sums[tid] = squares;
    sync_cube();
    tree_sum_shared(&mut sums, tid, threads);
    let inv = f32::new(1.0) / f32::sqrt(sums[0] / f32::cast_from(hidden as u32) + eps);
    for c in range_stepped(tid, hidden, threads) {
        let v = x[start + c] + y[start + c];
        sum[start + c] = v;
        output[start + c] = v * inv * weight[c];
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn silu_gate_rmsnorm_kernel(
    gate: &[f32],
    x: &[f32],
    weight: &[f32],
    output: &mut [f32],
    rows: usize,
    #[comptime] hidden: usize,
    eps: f32,
    #[comptime] threads: usize,
) {
    let row = cube_row();
    if row >= rows {
        terminate!();
    }
    let start = row * hidden;
    let inv = inverse_rms(x, start, hidden, eps, threads);
    for c in range_stepped(UNIT_POS as usize, hidden, CUBE_DIM as usize) {
        output[start + c] = silu(gate[start + c]) * (x[start + c] * inv * weight[c]);
    }
}

#[cube(launch_unchecked)]
fn silu_gate_halves_kernel<N: Size>(
    x: &[Vector<f32, N>],
    out: &mut [Vector<f32, N>],
    #[comptime] vectors: usize,
) {
    let i = ABSOLUTE_POS;
    if i >= out.len() {
        terminate!();
    }
    let at = i / vectors * 2 * vectors + i % vectors;
    let one = Vector::new(1.0);
    // As in `gate_kernel`.
    let z = <Vector<f32, N> as FloatOps>::max(x[at], Vector::<f32, N>::new(-88.0));
    let minus_z = Vector::new(0.0) - z;
    out[i] = z / (one + Vector::exp(minus_z)) * x[at + vectors];
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn rmsnorm_into_kernel(
    x: &[f32],
    weight: &[f32],
    cos: &[f32],
    sin: &[f32],
    output: &mut [f32],
    spans: &[u32],
    rows: usize,
    width: usize,
    past_at: usize,
    #[comptime] hidden: usize,
    #[comptime] heads: usize,
    #[comptime] turned: usize,
    #[comptime] rotate: bool,
    #[comptime] follows: bool,
    eps: f32,
    #[comptime] threads: usize,
) {
    let row = cube_row();
    if row >= rows {
        terminate!();
    }
    let mut offset = 0;
    if follows {
        offset = spans[past_at] as usize * width;
    }
    let start = row * hidden;
    let inv = inverse_rms(x, start, hidden, eps, threads);
    if rotate {
        // As `rope_tables_rows_f32`: value c turns with value half + c.
        let half = turned / 2;
        let angles = row / heads * half;
        for c in range_stepped(UNIT_POS as usize, half, CUBE_DIM as usize) {
            let low = x[start + c] * inv * weight[c];
            let high = x[start + half + c] * inv * weight[half + c];
            let (cos, sin) = (cos[angles + c], sin[angles + c]);
            output[offset + start + c] = low * cos - high * sin;
            output[offset + start + half + c] = low * sin + high * cos;
        }
        if comptime!(turned < hidden) {
            for c in range_stepped(turned + UNIT_POS as usize, hidden, CUBE_DIM as usize) {
                output[offset + start + c] = x[start + c] * inv * weight[c];
            }
        }
    } else {
        for c in range_stepped(UNIT_POS as usize, hidden, CUBE_DIM as usize) {
            output[offset + start + c] = x[start + c] * inv * weight[c];
        }
    }
}

/// One workgroup per row.
#[cube(launch_unchecked)]
fn rmsnorm_rows_kernel(
    x: &[f32],
    weight: &[f32],
    output: &mut [f32],
    rows: usize,
    #[comptime] hidden: usize,
    eps: f32,
    #[comptime] threads: usize,
) {
    let row = cube_row();
    if row >= rows {
        terminate!();
    }
    let start = row * hidden;
    let inv = inverse_rms(x, start, hidden, eps, threads);
    for c in range_stepped(UNIT_POS as usize, hidden, CUBE_DIM as usize) {
        output[start + c] = x[start + c] * inv * weight[c];
    }
}

/// Where shared memory keeps vector `k` of `line`, for lines read by threads
/// that each hold `tile` of them.
///
/// Neighbouring threads must land on neighbouring vectors. AMD interleaves
/// shared memory over 32 banks a word at a time, so with the lines laid end to
/// end every thread of a row would read the same bank and wait in turn.
#[cube]
fn staged(k: usize, line: usize, #[comptime] block: usize, #[comptime] tile: usize) -> usize {
    (k * tile + line % tile) * (block / tile) + line / tile
}

/// A workgroup computes a `block` of the output and each thread a `tile` of
/// that, held in registers. The inner dimension passes through shared memory
/// `stage` vectors at a time.
///
/// `W` is the type of shared memory, and of the weights unless they are `q8`. Sums are f32 either
/// way: with f16 the gain is in half the memory traffic, and AMD multiplies f16
/// into an f32 sum in one instruction.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn linear_rows_kernel<W: Float, N: Size>(
    x: &[Vector<f32, N>],
    weight: &[Vector<W, N>],
    words: &[u32],
    scales: &[f32],
    output: &mut [f32],
    rows: usize,
    #[comptime] in_vectors: usize,
    #[comptime] out_features: usize,
    #[comptime] block_rows: usize,
    #[comptime] block_cols: usize,
    #[comptime] tile_rows: usize,
    #[comptime] tile_cols: usize,
    #[comptime] threads: usize,
    #[comptime] stage: usize,
    #[comptime] q8: bool,
) {
    let tid = UNIT_POS as usize;
    let row0 = CUBE_POS_Y as usize * block_rows;
    let col0 = CUBE_POS_X as usize * block_cols;
    // This thread's first row and column within the block.
    let my_row = UNIT_POS_Y as usize * tile_rows;
    let my_col = UNIT_POS_X as usize * tile_cols;
    let mut xs = Shared::<[Vector<W, N>]>::new_slice(block_rows * stage);
    let mut ws = Shared::<[Vector<W, N>]>::new_slice(block_cols * stage);
    let mut acc = Array::<f32>::new(tile_rows * tile_cols);
    #[unroll]
    for i in 0..tile_rows * tile_cols {
        acc[i] = f32::new(0.0);
    }
    for step in 0..in_vectors.div_ceil(stage) {
        #[unroll]
        for l in 0..block_rows * stage / threads {
            let e = tid + l * threads;
            let (line, k) = (e / stage, step * stage + e % stage);
            let mut value = Vector::new(W::new(0.0));
            if k < in_vectors && row0 + line < rows {
                value = Vector::cast_from(x[(row0 + line) * in_vectors + k]);
            }
            xs[staged(e % stage, line, block_rows, tile_rows)] = value;
        }
        #[unroll]
        for l in 0..block_cols * stage / threads {
            let e = tid + l * threads;
            let (line, k) = (e / stage, step * stage + e % stage);
            let mut value = Vector::new(W::new(0.0));
            if k < in_vectors && col0 + line < out_features {
                let at = (col0 + line) * in_vectors + k;
                if q8 {
                    let word = words[at];
                    let scale = scales[at / (QK8_0 / LANES)];
                    #[unroll]
                    for lane in 0..LANES {
                        let q = signed_byte((word >> (lane as u32 * 8)) & 0xff);
                        value.insert(lane, W::cast_from(q * scale));
                    }
                } else {
                    value = weight[at];
                }
            }
            ws[staged(e % stage, line, block_cols, tile_cols)] = value;
        }
        sync_cube();
        #[unroll]
        for k in 0..stage {
            let mut wr = Array::<Vector<W, N>>::new(tile_cols);
            #[unroll]
            for j in 0..tile_cols {
                wr[j] = ws[staged(k, my_col + j, block_cols, tile_cols)];
            }
            #[unroll]
            for i in 0..tile_rows {
                let xr = xs[staged(k, my_row + i, block_rows, tile_rows)];
                #[unroll]
                for j in 0..tile_cols {
                    let w = wr[j];
                    let at = i * tile_cols + j;
                    #[unroll]
                    for lane in 0..N::value() {
                        let (a, b) = (
                            f32::cast_from(xr.extract(lane)),
                            f32::cast_from(w.extract(lane)),
                        );
                        acc[at] = fma(a, b, acc[at]);
                    }
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for i in 0..tile_rows {
        #[unroll]
        for j in 0..tile_cols {
            let row = row0 + my_row + i;
            let col = col0 + my_col + j;
            if row < rows && col < out_features {
                output[row * out_features + col] = acc[i * tile_cols + j];
            }
        }
    }
}

/// `0.5 v (1 + tanh(sqrt(2/pi) (v + 0.044715 v^3)))`.
#[cube]
fn gelu_tanh<N: Size>(v: Vector<f32, N>) -> Vector<f32, N> {
    let one = Vector::new(1.0);
    // tanh saturates long before 10; past it some drivers overflow to NaN.
    let (low, high) = (Vector::<f32, N>::new(-10.0), Vector::<f32, N>::new(10.0));
    let z = <Vector<f32, N> as FloatOps>::clamp(v, low, high);
    let cubic = one + Vector::new(0.044_715) * z * z;
    let t = Vector::tanh(Vector::new(0.797_884_6) * z * cubic);
    // `1 + t` need not be exactly 0, so bound what it multiplies too.
    let v = <Vector<f32, N> as FloatOps>::max(v, low);
    Vector::new(0.5) * v * (one + t)
}

/// `skipped` in vectors.
#[cube(launch_unchecked)]
fn copy_from_kernel<N: Size>(x: &[Vector<f32, N>], out: &mut [Vector<f32, N>], skipped: usize) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        out[i] = x[skipped + i];
    }
}

/// Widths in vectors.
#[cube(launch_unchecked)]
fn gelu_gate_columns_kernel<N: Size>(
    gate: &[Vector<f32, N>],
    table: &[Vector<f32, N>],
    out: &mut [Vector<f32, N>],
    width: usize,
    stride: usize,
    offset: usize,
) {
    let i = ABSOLUTE_POS;
    if i >= out.len() {
        terminate!();
    }
    out[i] = gelu_tanh(gate[i]) * table[i / width * stride + offset + i % width];
}

/// Round each `group` values to signed bytes, four to a word, with one scale.
#[cube(launch_unchecked)]
fn round_rows_kernel<N: Size>(
    x: &[Vector<f32, N>],
    bytes: &mut [Vector<i32, N>],
    scales: &mut [f32],
    blocks: usize,
    #[comptime] group: usize,
) {
    let block = ABSOLUTE_POS;
    if block < blocks {
        let mut values = Array::<Vector<f32, N>>::new(group / LANES);
        let mut most = f32::new(0.0);
        let mut total = f32::new(0.0);
        #[unroll]
        for i in 0..group / LANES {
            let v = x[block * comptime!(group / LANES) + i];
            values[i] = v;
            #[unroll]
            for lane in 0..LANES {
                let a = v.extract(lane).abs();
                most = most.max(a);
                total += a;
            }
        }
        let scale = most / 127.0;
        let mut inverse = f32::new(0.0);
        if scale > 0.0 {
            inverse = 1.0 / scale;
        }
        // `max` may drop a NaN, which would turn a broken row into zeros.
        scales[block] = select(total <= f32::new(f32::MAX as f64), scale, total);
        #[unroll]
        for part in 0..group / (LANES * LANES) {
            let mut packed = Vector::<i32, N>::new(0);
            #[unroll]
            for word in 0..LANES {
                let v = values[part * LANES + word];
                let mut bits = 0i32;
                #[unroll]
                for lane in 0..LANES {
                    let q = i32::cast_from((v.extract(lane) * inverse).round());
                    bits |= (q & 0xff) << (lane as i32 * 8);
                }
                packed.insert(word, bits);
            }
            bytes[block * comptime!(group / (LANES * LANES)) + part] = packed;
        }
    }
}

/// [`linear_rows_kernel`] on bytes. A vector here holds sixteen values, and
/// every two of them share a scale: of the weights, `pairs_per_scale` pairs do.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn linear_dot_kernel<N: Size>(
    x: &[Vector<i32, N>],
    x_scales: &[f32],
    weight: &[Vector<i32, N>],
    w_scales: &[f32],
    output: &mut [f32],
    rows: usize,
    #[comptime] in_vectors: usize,
    #[comptime] out_features: usize,
    #[comptime] block_rows: usize,
    #[comptime] block_cols: usize,
    #[comptime] tile_rows: usize,
    #[comptime] tile_cols: usize,
    #[comptime] threads: usize,
    #[comptime] stage: usize,
    #[comptime] pairs_per_scale: usize,
    #[comptime] unrolled: bool,
) {
    let tid = UNIT_POS as usize;
    let row0 = CUBE_POS_Y as usize * block_rows;
    let col0 = CUBE_POS_X as usize * block_cols;
    let my_row = UNIT_POS_Y as usize * tile_rows;
    let my_col = UNIT_POS_X as usize * tile_cols;
    let pairs = stage / 2;
    let mut xs = Shared::<[Vector<i32, N>]>::new_slice(block_rows * stage);
    let mut ws = Shared::<[Vector<i32, N>]>::new_slice(block_cols * stage);
    let mut xf = Shared::<[f32]>::new_slice(block_rows * stage / 2);
    let mut wf = Shared::<[f32]>::new_slice(block_cols * stage / 2);
    let mut acc = Array::<f32>::new(tile_rows * tile_cols);
    #[unroll]
    for i in 0..tile_rows * tile_cols {
        acc[i] = f32::new(0.0);
    }
    for step in 0..in_vectors.div_ceil(stage) {
        #[unroll]
        for l in 0..(block_rows * stage).div_ceil(threads) {
            let e = tid + l * threads;
            if e < block_rows * stage {
                let (line, k) = (e / stage, step * stage + e % stage);
                let mut value = Vector::new(0i32);
                if k < in_vectors && row0 + line < rows {
                    value = x[(row0 + line) * in_vectors + k];
                }
                xs[staged(e % stage, line, block_rows, tile_rows)] = value;
            }
        }
        #[unroll]
        for l in 0..(block_cols * stage).div_ceil(threads) {
            let e = tid + l * threads;
            if e < block_cols * stage {
                let (line, k) = (e / stage, step * stage + e % stage);
                let mut value = Vector::new(0i32);
                if k < in_vectors && col0 + line < out_features {
                    value = weight[(col0 + line) * in_vectors + k];
                }
                ws[staged(e % stage, line, block_cols, tile_cols)] = value;
            }
        }
        #[unroll]
        for l in 0..(block_rows * stage / 2).div_ceil(threads) {
            let e = tid + l * threads;
            if e < block_rows * stage / 2 {
                let (line, k) = (e / pairs, step * pairs + e % pairs);
                let mut value = f32::new(0.0);
                if k < in_vectors / 2 && row0 + line < rows {
                    value = x_scales[(row0 + line) * (in_vectors / 2) + k];
                }
                xf[staged(e % pairs, line, block_rows, tile_rows)] = value;
            }
        }
        #[unroll]
        for l in 0..(block_cols * stage / 2).div_ceil(threads) {
            let e = tid + l * threads;
            if e < block_cols * stage / 2 {
                let (line, k) = (e / pairs, step * pairs + e % pairs);
                let mut value = f32::new(0.0);
                if k < in_vectors / 2 && col0 + line < out_features {
                    let scales = comptime!(in_vectors / 2 / pairs_per_scale);
                    value = w_scales[(col0 + line) * scales + k / pairs_per_scale];
                }
                wf[staged(e % pairs, line, block_cols, tile_cols)] = value;
            }
        }
        sync_cube();
        #[unroll(unrolled)]
        for pair in 0..stage / 2 {
            let mut wr = Array::<Vector<i32, N>>::new(tile_cols * 2);
            let mut wk = Array::<f32>::new(tile_cols);
            #[unroll]
            for j in 0..tile_cols {
                wr[j * 2] = ws[staged(pair * 2, my_col + j, block_cols, tile_cols)];
                wr[j * 2 + 1] = ws[staged(pair * 2 + 1, my_col + j, block_cols, tile_cols)];
                wk[j] = wf[staged(pair, my_col + j, block_cols, tile_cols)];
            }
            #[unroll]
            for i in 0..tile_rows {
                let x0 = xs[staged(pair * 2, my_row + i, block_rows, tile_rows)];
                let x1 = xs[staged(pair * 2 + 1, my_row + i, block_rows, tile_rows)];
                let xk = xf[staged(pair, my_row + i, block_rows, tile_rows)];
                #[unroll]
                for j in 0..tile_cols {
                    let (w0, w1) = (wr[j * 2], wr[j * 2 + 1]);
                    let mut sum = 0i32;
                    #[unroll]
                    for lane in 0..LANES {
                        sum = dp4a(x0.extract(lane), w0.extract(lane), sum);
                        sum = dp4a(x1.extract(lane), w1.extract(lane), sum);
                    }
                    let at = i * tile_cols + j;
                    acc[at] = fma(f32::cast_from(sum), xk * wk[j], acc[at]);
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for i in 0..tile_rows {
        #[unroll]
        for j in 0..tile_cols {
            let row = row0 + my_row + i;
            let col = col0 + my_col + j;
            if row < rows && col < out_features {
                output[row * out_features + col] = acc[i * tile_cols + j];
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Gate {
    Gelu,
    Silu,
    Sigmoid,
}

/// `gate[i] = activation(gate[i]) * up[i]`.
#[cube(launch_unchecked)]
fn gate_kernel<N: Size>(
    gate: &[Vector<f32, N>],
    up: &[Vector<f32, N>],
    out: &mut [Vector<f32, N>],
    #[comptime] activation: Gate,
) {
    let i = ABSOLUTE_POS;
    if i >= out.len() {
        terminate!();
    }
    let v = gate[i];
    let one = Vector::new(1.0);
    if comptime!(activation == Gate::Gelu) {
        out[i] = gelu_tanh(v) * up[i];
    } else {
        // Below -88 silu is 0 to f32 precision and `exp(-v)` overflows.
        let z = <Vector<f32, N> as FloatOps>::max(v, Vector::<f32, N>::new(-88.0));
        // `-z` on a vector does not compile on CubeCL 0.10's HIP backend.
        let minus_z = Vector::new(0.0) - z;
        if comptime!(activation == Gate::Silu) {
            out[i] = z / (one + Vector::exp(minus_z)) * up[i];
        } else {
            out[i] = one / (one + Vector::exp(minus_z)) * up[i];
        }
    }
}

/// `scores[text, h][i][j] = q_i . k_j * scale`, blocked like [`linear_rows_kernel`].
/// Blocks no row of which is seen are skipped.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn attention_scores_kernel<N: Size>(
    q: &[Vector<f32, N>],
    k: &[Vector<f32, N>],
    scores: &mut [f32],
    spans: &[u32],
    columns: usize,
    past: usize,
    window: usize,
    #[comptime] vectors: usize,
    #[comptime] q_heads: usize,
    #[comptime] kv_heads: usize,
    #[comptime] causal: bool,
    scale: f32,
) {
    let (tx, ty) = (UNIT_POS_X as usize, UNIT_POS_Y as usize);
    let tid = UNIT_POS as usize;
    let row0 = CUBE_POS_Y as usize * BLOCK;
    let col0 = CUBE_POS_X as usize * BLOCK;
    let grid = CUBE_POS_Z as usize;
    let h = grid % q_heads;
    let first = spans[grid / q_heads * 2] as usize;
    let rows = spans[grid / q_heads * 2 + 1] as usize;
    let kh = h / (q_heads / kv_heads);
    let total = past + rows;
    if row0 >= rows || col0 >= total {
        terminate!();
    }
    // After every row of the block, or before all that its first row sees.
    if causal
        && (col0 >= past + row0 + BLOCK || col0 + BLOCK <= first_seen(past + row0, window, causal))
    {
        terminate!();
    }
    let mut qs = Shared::<[Vector<f32, N>]>::new_slice(BLOCK * STAGE);
    let mut ks = Shared::<[Vector<f32, N>]>::new_slice(BLOCK * STAGE);
    let mut acc = Array::<Vector<f32, N>>::new(TILE * TILE);
    let zero = Vector::new(0.0);
    #[unroll]
    for i in 0..TILE * TILE {
        acc[i] = zero;
    }
    for stage in 0..vectors.div_ceil(STAGE) {
        #[unroll]
        for l in 0..BLOCK * STAGE / 256 {
            let e = tid + l * 256;
            let line = e / STAGE;
            let c = stage * STAGE + e % STAGE;
            let mut qv = zero;
            let mut kv = zero;
            if c < vectors {
                if row0 + line < rows {
                    qv = q[((first + row0 + line) * q_heads + h) * vectors + c];
                }
                if col0 + line < total {
                    kv = k[((first + col0 + line) * kv_heads + kh) * vectors + c];
                }
            }
            let at = staged(e % STAGE, line, BLOCK, TILE);
            qs[at] = qv;
            ks[at] = kv;
        }
        sync_cube();
        #[unroll]
        for c in 0..STAGE {
            let mut kr = Array::<Vector<f32, N>>::new(TILE);
            #[unroll]
            for j in 0..TILE {
                kr[j] = ks[staged(c, tx * TILE + j, BLOCK, TILE)];
            }
            #[unroll]
            for i in 0..TILE {
                let qr = qs[staged(c, ty * TILE + i, BLOCK, TILE)];
                #[unroll]
                for j in 0..TILE {
                    acc[i * TILE + j] = fma(qr, kr[j], acc[i * TILE + j]);
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for i in 0..TILE {
        #[unroll]
        for j in 0..TILE {
            let row = row0 + ty * TILE + i;
            let col = col0 + tx * TILE + j;
            if row < rows && col < total {
                let a = acc[i * TILE + j];
                let mut sum = f32::new(0.0);
                #[unroll]
                for l in 0..N::value() {
                    sum += a.extract(l);
                }
                scores[(grid * rows_held(columns, past) + row) * columns + col] = sum * scale;
            }
        }
    }
}

/// Rows a grid of scores has room for: those of the longest text.
#[cube]
fn rows_held(columns: usize, past: usize) -> usize {
    columns - past
}

/// The first column the row at `position` sees.
#[cube]
fn first_seen(position: usize, window: usize, causal: bool) -> usize {
    let mut first = 0;
    if causal {
        first = usize::saturating_sub(position + 1, window);
    }
    first
}

/// The first stage of columns [`attention_values_kernel`] reads for the block
/// of `row`: the one its first row starts to see in.
#[cube]
fn first_stage(row: usize, past: usize, window: usize, causal: bool) -> usize {
    first_seen(past + row / BLOCK * BLOCK, window, causal) / STAGE
}

/// One past the last column [`attention_values_kernel`] reads for `row`: the
/// end of its block when causal, otherwise every row.
#[cube]
fn columns_read(row: usize, past: usize, rows: usize, causal: bool) -> usize {
    let total = past + rows;
    let mut end = total;
    if causal {
        end = past + (row / BLOCK + 1) * BLOCK;
        if end > total {
            end = total;
        }
    }
    end
}

/// Softmax over the columns each row sees, one workgroup per text, head and row.
/// Hidden columns that the next kernel reads are written as zero.
#[cube(launch_unchecked)]
fn attention_softmax_kernel(
    scores: &[f32],
    probs: &mut [f32],
    spans: &[u32],
    columns: usize,
    past: usize,
    window: usize,
    #[comptime] q_heads: usize,
    #[comptime] causal: bool,
) {
    let row = CUBE_POS_X as usize;
    let grid = CUBE_POS_Y as usize;
    let rows = spans[grid / q_heads * 2 + 1] as usize;
    if row >= rows {
        terminate!();
    }
    let base = (grid * rows_held(columns, past) + row) * columns;
    let tid = UNIT_POS as usize;
    let threads = CUBE_DIM as usize;
    let start = first_seen(past + row, window, causal);
    let mut seen = past + rows;
    if causal {
        seen = past + row + 1;
    }
    let mut red = Shared::<[f32]>::new_slice(64usize);
    let mut max = f32::new(-3.0e38);
    for j in range_stepped(start + tid, seen, threads) {
        max = f32::max(max, scores[base + j]);
    }
    red[tid] = max;
    sync_cube();
    tree_max_shared(&mut red, tid, threads);
    let max = red[0];
    sync_cube();
    let mut sum = f32::new(0.0);
    for j in range_stepped(start + tid, seen, threads) {
        sum += f32::exp(scores[base + j] - max);
    }
    red[tid] = sum;
    sync_cube();
    tree_sum_shared(&mut red, tid, threads);
    let inv = f32::new(1.0) / red[0];
    let read_from = first_stage(row, past, window, causal) * STAGE;
    for j in range_stepped(
        read_from + tid,
        columns_read(row, past, rows, causal),
        threads,
    ) {
        let mut p = f32::new(0.0);
        if j >= start && j < seen {
            p = f32::exp(scores[base + j] - max) * inv;
        }
        probs[base + j] = p;
    }
}

/// `out[i][h] = sum_j probs[text, h][i][j] * v_j`. A thread holds four rows by four
/// vectors of the head; the sum over `j` passes through shared memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn attention_values_kernel<N: Size>(
    probs: &[f32],
    v: &[Vector<f32, N>],
    out: &mut [Vector<f32, N>],
    spans: &[u32],
    columns: usize,
    past: usize,
    window: usize,
    #[comptime] vectors: usize,
    #[comptime] q_heads: usize,
    #[comptime] kv_heads: usize,
    #[comptime] causal: bool,
) {
    let (tx, ty) = (UNIT_POS_X as usize, UNIT_POS_Y as usize);
    let tid = UNIT_POS as usize;
    let row0 = CUBE_POS_Y as usize * BLOCK;
    let col0 = CUBE_POS_X as usize * BLOCK;
    let grid = CUBE_POS_Z as usize;
    let h = grid % q_heads;
    let first = spans[grid / q_heads * 2] as usize;
    let rows = spans[grid / q_heads * 2 + 1] as usize;
    let kh = h / (q_heads / kv_heads);
    if row0 >= rows {
        terminate!();
    }
    let mut ps = Shared::<[f32]>::new_slice(BLOCK * STAGE);
    let mut vs = Shared::<[Vector<f32, N>]>::new_slice(BLOCK * STAGE);
    let mut acc = Array::<Vector<f32, N>>::new(TILE * TILE);
    let zero = Vector::new(0.0);
    #[unroll]
    for i in 0..TILE * TILE {
        acc[i] = zero;
    }
    let end = columns_read(row0, past, rows, causal);
    for stage in first_stage(row0, past, window, causal)..end.div_ceil(STAGE) {
        #[unroll]
        for l in 0..BLOCK * STAGE / 256 {
            let e = tid + l * 256;
            // Neighbouring threads read neighbouring columns of `probs` and
            // neighbouring vectors of `v`.
            let (line, pj) = (e / STAGE, stage * STAGE + e % STAGE);
            let mut p = f32::new(0.0);
            if row0 + line < rows && pj < end {
                p = probs[(grid * rows_held(columns, past) + row0 + line) * columns + pj];
            }
            ps[staged(e % STAGE, line, BLOCK, TILE)] = p;
            let (c, vj) = (e % BLOCK, stage * STAGE + e / BLOCK);
            let mut value = zero;
            if col0 + c < vectors && vj < end {
                value = v[((first + vj) * kv_heads + kh) * vectors + col0 + c];
            }
            vs[staged(e / BLOCK, c, BLOCK, TILE)] = value;
        }
        sync_cube();
        #[unroll]
        for j in 0..STAGE {
            let mut vr = Array::<Vector<f32, N>>::new(TILE);
            #[unroll]
            for c in 0..TILE {
                vr[c] = vs[staged(j, tx * TILE + c, BLOCK, TILE)];
            }
            #[unroll]
            for i in 0..TILE {
                let p = Vector::new(ps[staged(j, ty * TILE + i, BLOCK, TILE)]);
                #[unroll]
                for c in 0..TILE {
                    acc[i * TILE + c] = fma(p, vr[c], acc[i * TILE + c]);
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for i in 0..TILE {
        #[unroll]
        for c in 0..TILE {
            let row = row0 + ty * TILE + i;
            let col = col0 + tx * TILE + c;
            if row < rows && col < vectors {
                out[((first + row) * q_heads + h) * vectors + col] = acc[i * TILE + c];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_tiles_are_used_only_where_shared_memory_holds_them() {
        use LinearTiles as T;
        assert_eq!(LinearTiles::LONG.shared_bytes(), 32 * 1024);
        assert_eq!(T::pick(2048, 32 * 1024, Precision::F32), T::LONG);
        assert_eq!(T::pick(2048, 32 * 1024 - 1, Precision::F32), T::LONG_SMALL);
        // Every loop count in the kernel divides exactly.
        for t in [T::TINY, T::SHORT, T::MIDDLE, T::LONG, T::LONG_SMALL] {
            let threads = t.block.0 / t.tile.0 * (t.block.1 / t.tile.1);
            assert!(threads <= 256, "{t:?}");
            for (block, tile) in [(t.block.0, t.tile.0), (t.block.1, t.tile.1)] {
                assert_eq!((block % tile, block * t.stage % threads), (0, 0), "{t:?}");
            }
        }
    }
}
