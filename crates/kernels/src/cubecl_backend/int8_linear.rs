//! The integer tensor-core linear for CUDA: inputs and weights in signed bytes,
//! sums in i32. These cores do four times as many of those a second as of f16
//! products with f32 sums, and the f16 linear already runs at their limit.
//!
//! Inputs are rounded with one scale per [`GROUP`] values and weights with one
//! per [`WEIGHT_BLOCK`], each the largest value over 127. What is left in f32 is
//! one conversion and one multiply-add a cell for every [`GROUP`] values.
//! docs/validation/parity.md has what the rounding costs.

use cubecl::cmma::{MatrixIdent, MmaDefinition};
use cubecl::features::MmaConfig;
use cubecl::ir::{ElemType, IntKind};
use cubecl::prelude::*;
use ocelotl_core::Result;

use super::Client;
use super::decoder_ops::{cell_count, cell_dim};
use super::dispatch::grid;
use super::packed_linear::{byte_of, group_scale_and_min, half_from_bits, signed_byte, word_at};

type Handle = cubecl::server::Handle;

/// Values of the inner dimension one matrix instruction takes.
const INNER: usize = 32;
/// Inputs that share a scale. On Q4_K_M, 64 is as close to the original weights as
/// 32 (mean KL divergence 0.1305 and 0.1302, llama.cpp 0.1328), for half of the
/// conversions; 128 is not (0.1345).
pub(super) const GROUP: usize = 2 * INNER;
/// Weights that share a scale: those of a Q4_K, Q5_K or Q6_K block.
pub(super) const WEIGHT_BLOCK: usize = 256;
/// Bytes per vector load.
const BYTES: usize = 16;
/// Values staged through shared memory at a time. With 64 the feed-forward
/// products of Gemma4 take 14% longer, waiting for memory twice as often.
const STAGE: usize = 128;
/// Vectors from one staged line to the next. Without the spare one, lines start
/// on the same shared-memory bank and the same products take 35% longer.
const LINE: usize = STAGE / BYTES + 1;
/// Threads of a warp, which one matrix instruction needs.
const PLANE: usize = 32;
/// Rows and columns of the output one matrix instruction computes.
const TILE_ROWS: usize = 16;
const TILE_COLS: usize = 8;
/// Tiles a plane computes, and planes across a cube's columns.
const ROW_TILES: usize = 2;
const COL_TILES: usize = 8;
const COL_PLANES: usize = 2;

/// Signed bytes and the scale of each group of them, on the device.
#[derive(Clone)]
pub(super) struct Rounded {
    pub(super) bytes: Handle,
    pub(super) scales: Handle,
    /// Values that share one.
    pub(super) group: usize,
}

/// Whether [`run_gemm_i8`] takes an `[out_features][in_features]` weight here.
pub(super) fn fits(client: &Client, out_features: usize, in_features: usize) -> bool {
    // The registers are laid out as CUDA's instruction has them.
    client.name() == "cuda"
        && client.properties().hardware.plane_size_max as usize == PLANE
        && in_features % WEIGHT_BLOCK == 0
        && out_features % TILE_COLS == 0
        && client.features().matmul.mma.contains(&MmaConfig {
            a_type: ElemType::Int(IntKind::I8),
            b_type: ElemType::Int(IntKind::I8),
            cd_type: ElemType::Int(IntKind::I32),
            m: TILE_ROWS as u32,
            n: TILE_COLS as u32,
            k: INNER as u32,
        })
}

/// Weights `4 * word..` and the next three of block `block`, of Q4_K, Q5_K or Q6_K by
/// its `bits`. The formats are `packed_linear`'s.
#[cube]
fn four_weights<N: Size>(
    data: &[u32],
    block: usize,
    word: usize,
    #[comptime] bits: usize,
) -> Vector<f32, N> {
    let mut values = Vector::<f32, N>::new(0.0);
    if comptime!(bits == 6) {
        let base = block * 210;
        let byte = word % 8 * 4;
        let half = word / 32;
        let run = word % 32 / 8;
        let run_bits = run as u32;
        let lows = word_at(data, base + half * 64 + run % 2 * 32 + byte) >> (run_bits / 2 * 4);
        let highs = word_at(data, base + 128 + half * 32 + byte) >> (run_bits * 2);
        let scale = signed_byte(word_at(data, base + 192 + word / 4) & 0xff);
        let scale = half_from_bits(word_at(data, base + 208) & 0xffff) * scale;
        #[unroll]
        for lane in 0..4usize {
            let (low, high) = (byte_of(lows, lane as u32), byte_of(highs, lane as u32));
            let quant = (low & 0x0f) | ((high & 0x03) << 4);
            values.insert(lane, scale * (f32::cast_from(quant) - 32.0));
        }
    } else {
        let fifth = comptime!(bits == 5);
        let (words, nibbles) = comptime!(if fifth { (44usize, 12usize) } else { (36, 4) });
        let base = block * words;
        let group = (word / 8) as u32;
        let (scale, min) = group_scale_and_min(data, base, group);
        let packed = data[base + nibbles + word / 16 * 8 + word % 8] >> (group % 2 * 4);
        let mut fifths = 0u32;
        if fifth {
            fifths = data[base + 4 + word % 8] >> group;
        }
        #[unroll]
        for lane in 0..4usize {
            let mut quant = byte_of(packed, lane as u32) & 0x0f;
            if fifth {
                quant |= (byte_of(fifths, lane as u32) & 1) << 4;
            }
            values.insert(lane, scale * f32::cast_from(quant) - min);
        }
    }
    values
}

/// The scale of each block. Never zero: [`carry`] divides by it.
#[cube(launch_unchecked)]
fn weight_scales_kernel<N: Size>(data: &[u32], scales: &mut [f32], #[comptime] bits: usize) {
    let block = ABSOLUTE_POS;
    if block < scales.len() {
        let mut most = Vector::<f32, N>::new(1e-30);
        for word in 0..WEIGHT_BLOCK / 4 {
            most = most.max(four_weights::<N>(data, block, word, bits).abs());
        }
        let low = most.extract(0usize).max(most.extract(1usize));
        let high = most.extract(2usize).max(most.extract(3usize));
        scales[block] = low.max(high) / 127.0;
    }
}

#[cube(launch_unchecked)]
fn weight_bytes_kernel<N: Size>(
    data: &[u32],
    scales: &[f32],
    bytes: &mut [Vector<u32, N>],
    vectors: usize,
    #[comptime] bits: usize,
) {
    let at = ABSOLUTE_POS;
    if at < vectors {
        let block = at / (WEIGHT_BLOCK / BYTES);
        let inverse = Vector::<f32, N>::new(1.0 / scales[block]);
        let mut words = Vector::<u32, N>::new(0);
        #[unroll]
        for word in 0..4usize {
            let first = at % (WEIGHT_BLOCK / BYTES) * 4 + word;
            let four = four_weights::<N>(data, block, first, bits) * inverse;
            let mut bits = 0u32;
            #[unroll]
            for lane in 0..4usize {
                let quant = i32::cast_from(four.extract(lane).round());
                bits |= (u32::cast_from(quant) & 0xff) << (lane as u32 * 8);
            }
            words.insert(word, bits);
        }
        bytes[at] = words;
    }
}

/// `out[rows][width] = x[rows][k] · w[width][k]ᵀ`.
///
/// A cube of `row_planes x COL_PLANES` planes computes one block of the output,
/// `ROW_TILES x COL_TILES` tiles each. Of a tile, a thread holds the rows
/// `lane / 4` and that plus 8, in the columns `lane % 4 * 2` and the next.
///
/// Totals are kept in the scale of the weight block they are in, and carried
/// over into the next one's, so no cell needs a third register.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_i8<N: Size, P: Size>(
    x: &[Vector<u32, N>],
    x_scales: &[f32],
    w: &[Vector<u32, N>],
    w_scales: &[f32],
    out: &mut [Vector<f32, P>],
    rows: usize,
    k: usize,
    width: usize,
    #[comptime] row_planes: usize,
) {
    let block_rows = comptime!(row_planes * ROW_TILES * TILE_ROWS);
    let block_cols = comptime!(COL_PLANES * COL_TILES * TILE_COLS);
    let threads = comptime!(row_planes * COL_PLANES * PLANE);
    let per_line = comptime!(STAGE / BYTES);
    let row0 = CUBE_POS_Y as usize * block_rows;
    let col0 = CUBE_POS_X as usize * block_cols;
    let tid = UNIT_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let vectors = k / BYTES;
    let blocks = k / WEIGHT_BLOCK;
    let plane_row = PLANE_POS as usize / COL_PLANES * ROW_TILES * TILE_ROWS;
    let plane_col = PLANE_POS as usize % COL_PLANES * COL_TILES * TILE_COLS;

    let mut xs = Shared::<[Vector<u32, N>]>::new_aligned_slice(block_rows * LINE, BYTES);
    let mut ws = Shared::<[Vector<u32, N>]>::new_aligned_slice(block_cols * LINE, BYTES);
    let mma = MmaDefinition::<i8, i8, i32>::new(TILE_ROWS, TILE_COLS, INNER);

    // Two pairs of cells for each tile.
    let mut sums = Sequence::<Array<Vector<i32, P>>>::new();
    let mut totals = Sequence::<Array<Vector<f32, P>>>::new();
    #[unroll]
    for _ in 0..ROW_TILES * COL_TILES {
        let mut sum = Array::<Vector<i32, P>>::new(2usize);
        let mut total = Array::<Vector<f32, P>>::new(2usize);
        #[unroll]
        for half in 0..2usize {
            sum[half] = Vector::new(0);
            total[half] = Vector::new(0.0);
        }
        sums.push(sum);
        totals.push(total);
    }

    for stage in 0..k / STAGE {
        let v0 = stage * per_line;
        for e in range_stepped(tid, block_rows * per_line, threads) {
            let (line, v) = (e / per_line, e % per_line);
            let mut value = Vector::new(0u32);
            if row0 + line < rows {
                value = x[(row0 + line) * vectors + v0 + v];
            }
            xs[line * LINE + v] = value;
        }
        for e in range_stepped(tid, block_cols * per_line, threads) {
            let (line, v) = (e / per_line, e % per_line);
            let mut value = Vector::new(0u32);
            if col0 + line < width {
                value = w[(col0 + line) * vectors + v0 + v];
            }
            ws[line * LINE + v] = value;
        }
        sync_cube();

        // The totals enter a new weight block.
        if stage > 0 && stage % (WEIGHT_BLOCK / STAGE) == 0 {
            let block = stage / (WEIGHT_BLOCK / STAGE);
            #[unroll]
            for j in 0..COL_TILES {
                let col = col0 + plane_col + j * TILE_COLS + lane % 4 * 2;
                if col < width {
                    let ratio = carry::<P>(w_scales, col * blocks + block, blocks);
                    #[unroll]
                    for i in 0..ROW_TILES {
                        let total = totals.index_mut(i * COL_TILES + j);
                        total[0usize] *= ratio;
                        total[1usize] *= ratio;
                    }
                }
            }
        }

        #[unroll]
        for group in 0..STAGE / GROUP {
            #[unroll]
            for part in 0..GROUP / INNER {
                let at = (group * comptime!(GROUP / INNER) + part) * comptime!(INNER / BYTES);
                let mut bs = Sequence::<Array<Vector<i8, N>>>::new();
                #[unroll]
                for pair in 0..COL_TILES / 2 {
                    // Lanes 0 to 15 load one tile's eight columns, the others the
                    // next tile's.
                    let col = plane_col + pair * 2 * TILE_COLS + lane / 16 * TILE_COLS + lane % 8;
                    let from = col * LINE + at + lane / 8 % 2;
                    let words = mma.load_matrix::<Vector<u32, N>, Const<1>>(
                        ws.slice(from, from + 1),
                        MatrixIdent::B,
                        4usize,
                        false,
                    );
                    #[unroll]
                    for tile in 0..2usize {
                        let mut operand = Array::<Vector<i8, N>>::new(2usize);
                        #[unroll]
                        for r in 0..2usize {
                            operand[r] = Vector::reinterpret(words[tile * 2 + r]);
                        }
                        bs.push(operand);
                    }
                }
                #[unroll]
                for i in 0..ROW_TILES {
                    let from = (plane_row + i * TILE_ROWS + lane % 16) * LINE + at + lane / 16;
                    let words = mma.load_matrix::<Vector<u32, N>, Const<1>>(
                        xs.slice(from, from + 1),
                        MatrixIdent::A,
                        4usize,
                        false,
                    );
                    let mut a = Array::<Vector<i8, N>>::new(4usize);
                    #[unroll]
                    for r in 0..4usize {
                        a[r] = Vector::reinterpret(words[r]);
                    }
                    #[unroll]
                    for j in 0..COL_TILES {
                        mma.execute_inplace(&a, bs.index(j), sums.index_mut(i * COL_TILES + j));
                    }
                }
            }
            let scale_at = stage * comptime!(STAGE / GROUP) + group;
            #[unroll]
            for i in 0..ROW_TILES {
                #[unroll]
                for half in 0..2usize {
                    let row = row0 + plane_row + i * TILE_ROWS + half * 8 + lane / 4;
                    let mut scale = 0.0f32;
                    if row < rows {
                        scale = x_scales[row * (k / GROUP) + scale_at];
                    }
                    let scale = Vector::<f32, P>::new(scale);
                    #[unroll]
                    for j in 0..COL_TILES {
                        let sum = sums.index_mut(i * COL_TILES + j);
                        let total = totals.index_mut(i * COL_TILES + j);
                        total[half] = fma(Vector::cast_from(sum[half]), scale, total[half]);
                        sum[half] = Vector::new(0);
                    }
                }
            }
        }
        sync_cube();
    }

    #[unroll]
    for j in 0..COL_TILES {
        let col = col0 + plane_col + j * TILE_COLS + lane % 4 * 2;
        if col < width {
            let mut scale = Vector::<f32, P>::new(0.0);
            #[unroll]
            for i in 0..2usize {
                scale.insert(i, w_scales[(col + i + 1) * blocks - 1]);
            }
            #[unroll]
            for i in 0..ROW_TILES {
                #[unroll]
                for half in 0..2usize {
                    let row = row0 + plane_row + i * TILE_ROWS + half * 8 + lane / 4;
                    if row < rows {
                        let total = totals.index(i * COL_TILES + j)[half];
                        out[(row * width + col) / 2] = total * scale;
                    }
                }
            }
        }
    }
}

/// The scale of the block before `at` over that of `at`, for a column and the
/// next, whose scales start `blocks` later.
#[cube]
fn carry<P: Size>(w_scales: &[f32], at: usize, blocks: usize) -> Vector<f32, P> {
    let mut ratio = Vector::<f32, P>::new(0.0);
    #[unroll]
    for i in 0..2usize {
        let block = at + i * blocks;
        ratio.insert(i, w_scales[block - 1] / w_scales[block]);
    }
    ratio
}

/// One scale for each of `blocks` packed blocks of Q4_K, Q5_K or Q6_K, by its `bits`.
pub(super) fn weight_scales(
    client: &Client,
    (data, words): (Handle, usize),
    blocks: usize,
    bits: usize,
) -> Result<Handle> {
    let scales = client.empty(blocks * size_of::<f32>());
    // SAFETY: the caller checked that `data` holds `blocks` blocks.
    unsafe {
        weight_scales_kernel::launch_unchecked(
            client,
            cell_count(blocks)?,
            cell_dim(),
            4,
            BufferArg::from_raw_parts(data, words),
            BufferArg::from_raw_parts(scales.clone(), blocks),
            bits,
        );
    }
    Ok(scales)
}

/// The same blocks as signed bytes in those `scales`.
pub(super) fn weight_bytes(
    client: &Client,
    (data, words): (Handle, usize),
    scales: Handle,
    blocks: usize,
    bits: usize,
) -> Result<Rounded> {
    let vectors = blocks * (WEIGHT_BLOCK / BYTES);
    let bytes = client.empty(blocks * WEIGHT_BLOCK);
    // SAFETY: as in `weight_scales`.
    unsafe {
        weight_bytes_kernel::launch_unchecked(
            client,
            cell_count(vectors)?,
            cell_dim(),
            4,
            BufferArg::from_raw_parts(data, words),
            BufferArg::from_raw_parts(scales.clone(), blocks),
            BufferArg::from_raw_parts(bytes.clone(), vectors * 4),
            vectors,
            bits,
        );
    }
    Ok(Rounded {
        bytes,
        scales,
        group: WEIGHT_BLOCK,
    })
}

/// `x[rows][k] · w[width][k]ᵀ`, for a weight that [`fits`].
pub(super) fn run_gemm_i8(
    client: &Client,
    x: Rounded,
    w: Rounded,
    (rows, k, width): (usize, usize, usize),
) -> Result<Handle> {
    let out = client.empty(rows * width * size_of::<f32>());
    // A short input gets a block no taller than it needs.
    let row_planes = rows.div_ceil(ROW_TILES * TILE_ROWS).min(2);
    let groups = grid(
        client,
        "linear_i8",
        [
            width.div_ceil(COL_PLANES * COL_TILES * TILE_COLS),
            rows.div_ceil(row_planes * ROW_TILES * TILE_ROWS),
            1,
        ],
    )?;
    // SAFETY: the lengths are the allocated ones, and the kernel bounds every
    // row and column it reads or writes.
    unsafe {
        gemm_i8::launch_unchecked(
            client,
            groups,
            CubeDim::new_1d((row_planes * COL_PLANES * PLANE) as u32),
            4,
            2,
            BufferArg::from_raw_parts(x.bytes, rows * k / 4),
            BufferArg::from_raw_parts(x.scales, rows * k / GROUP),
            BufferArg::from_raw_parts(w.bytes, width * k / 4),
            BufferArg::from_raw_parts(w.scales, width * k / WEIGHT_BLOCK),
            BufferArg::from_raw_parts(out.clone(), rows * width),
            rows,
            k,
            width,
            row_planes,
        );
    }
    Ok(out)
}
