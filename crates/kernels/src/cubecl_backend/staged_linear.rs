//! The f16 tensor-core linear for CUDA: blocks of 4x4 tiles per plane, operands
//! staged through shared memory, as llama.cpp's cooperative-matrix shader does.
//!
//! The one-tile kernel in the parent module is what Vulkan runs. This one is
//! faster there too, but only for the first ten seconds or so of steady work: on
//! an RTX 4080 SUPER with driver 617.14 it then stalls and runs many times
//! slower, as llama.cpp does through VK_KHR_cooperative_matrix. CUDA does not.

use cubecl::prelude::*;
use ocelotl_core::Result;

use super::{CMMA_TILE, CmmaF16Weight, WgpuDeviceBuffer};

/// Values of the inner dimension staged through shared memory at a time.
const CMMA_STAGE: usize = 32;
/// Values per vector load.
const CMMA_LANES: usize = 4;
/// Vectors from one staged line to the next. The two spare ones keep lines from
/// starting on the same shared-memory bank, as llama.cpp's shader does.
const CMMA_LINE: usize = CMMA_STAGE / CMMA_LANES + 2;
/// Output tiles one plane computes along the columns, and planes per cube.
const CMMA_COL_TILES: usize = 4;
const CMMA_COL_PLANES: usize = 2;

/// `out[rows][width] = f16(x[rows][k]) · w[width][k]ᵀ (+ bias)`.
///
/// A cube of `row_planes x CMMA_COL_PLANES` planes computes one block of the
/// output, `row_tiles x CMMA_COL_TILES` 16x16 tiles each. It copies its lines of
/// `x` and `w` to shared memory [`CMMA_STAGE`] values at a time and the planes
/// load their operands from there.
///
/// Every tile sums over `k` in order, whatever the block.
#[cube(launch_unchecked)]
fn gemm_f16_cmma<N: Size>(
    x: &[Vector<f32, N>],
    w: &[Vector<half::f16, N>],
    bias: &[f32],
    out: &mut [f32],
    rows: usize,
    k: usize,
    width: usize,
    #[comptime] row_planes: usize,
    #[comptime] row_tiles: usize,
    #[comptime] plane: usize,
    #[comptime] has_bias: bool,
) {
    let block_rows = comptime!(row_planes * row_tiles * 16);
    let block_cols = comptime!(CMMA_COL_PLANES * CMMA_COL_TILES * 16);
    let threads = comptime!(row_planes * CMMA_COL_PLANES * plane);
    let per_line = comptime!(CMMA_STAGE / CMMA_LANES);
    let row0 = CUBE_POS_Y as usize * block_rows;
    let col0 = CUBE_POS_X as usize * block_cols;
    let tid = UNIT_POS as usize;
    let vectors = k / CMMA_LANES;

    let mut xs = Shared::<[Vector<half::f16, N>]>::new_slice(block_rows * CMMA_LINE);
    let mut ws = Shared::<[Vector<half::f16, N>]>::new_slice(block_cols * CMMA_LINE);
    let plane_row = PLANE_POS as usize / CMMA_COL_PLANES * row_tiles * 16;
    let plane_col = PLANE_POS as usize % CMMA_COL_PLANES * CMMA_COL_TILES * 16;
    let stride = comptime!((CMMA_LINE * CMMA_LANES) as u32);

    let mut accs = Sequence::<cmma::Matrix<f32>>::new();
    #[unroll]
    for _ in 0..row_tiles * CMMA_COL_TILES {
        accs.push(cmma::Matrix::<f32>::from_value(
            cmma::MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::Undefined,
            0.0,
        ));
    }
    let zero = Vector::<half::f16, N>::cast_from(0.0f32);
    for stage in 0..k.div_ceil(CMMA_STAGE) {
        let v0 = stage * per_line;
        for e in range_stepped(tid, block_rows * per_line, threads) {
            let (line, v) = (e / per_line, e % per_line);
            let mut value = zero;
            if row0 + line < rows && v0 + v < vectors {
                value = Vector::cast_from(x[(row0 + line) * vectors + v0 + v]);
            }
            xs[line * CMMA_LINE + v] = value;
        }
        for e in range_stepped(tid, block_cols * per_line, threads) {
            let (line, v) = (e / per_line, e % per_line);
            let mut value = zero;
            if col0 + line < width && v0 + v < vectors {
                value = w[(col0 + line) * vectors + v0 + v];
            }
            ws[line * CMMA_LINE + v] = value;
        }
        sync_cube();
        #[unroll]
        for half in 0..CMMA_STAGE / 16 {
            let at = half * 16 / CMMA_LANES;
            let mut b = Sequence::<cmma::Matrix<half::f16>>::new();
            #[unroll]
            for j in 0..CMMA_COL_TILES {
                let mut operand = unsafe {
                    cmma::Matrix::<half::f16>::uninitialized(
                        cmma::MatrixIdent::B,
                        16usize,
                        16usize,
                        16usize,
                        cmma::MatrixLayout::ColMajor,
                    )
                };
                let from = (plane_col + j * 16) * CMMA_LINE + at;
                cmma::load(
                    &mut operand,
                    &ws.slice(from, block_cols * CMMA_LINE),
                    stride,
                );
                b.push(operand);
            }
            #[unroll]
            for i in 0..row_tiles {
                let mut a = unsafe {
                    cmma::Matrix::<half::f16>::uninitialized(
                        cmma::MatrixIdent::A,
                        16usize,
                        16usize,
                        16usize,
                        cmma::MatrixLayout::RowMajor,
                    )
                };
                let from = (plane_row + i * 16) * CMMA_LINE + at;
                cmma::load(&mut a, &xs.slice(from, block_rows * CMMA_LINE), stride);
                #[unroll]
                for j in 0..CMMA_COL_TILES {
                    let acc = accs.index(i * CMMA_COL_TILES + j);
                    cmma::execute::<half::f16, half::f16, f32, f32, _>(&a, b.index(j), acc, acc);
                }
            }
        }
        sync_cube();
    }

    let mut tiles = Shared::<[f32]>::new_slice(comptime!(row_planes * CMMA_COL_PLANES * 256));
    let mine = PLANE_POS as usize * 256;
    #[unroll]
    for t in 0..row_tiles * CMMA_COL_TILES {
        cmma::store(
            &mut tiles.slice_mut(mine, mine + 256),
            accs.index(t),
            16u32,
            cmma::MatrixLayout::RowMajor,
        );
        sync_cube();
        let tile_row = row0 + plane_row + t / CMMA_COL_TILES * 16;
        let tile_col = col0 + plane_col + t % CMMA_COL_TILES * 16;
        for e in range_stepped(UNIT_POS_PLANE as usize, 256usize, plane) {
            let (row, col) = (tile_row + e / 16, tile_col + e % 16);
            if row < rows && col < width {
                let mut v = tiles[mine + e];
                if has_bias {
                    v += bias[col];
                }
                out[row * width + col] = v;
            }
        }
        sync_cube();
    }
}

pub(super) fn run_linear_cmma_f16(
    x_buf: &WgpuDeviceBuffer,
    rows: usize,
    weight: &CmmaF16Weight,
    in_features: usize,
    out_features: usize,
    bias_buf: Option<&WgpuDeviceBuffer>,
    out_buf: &WgpuDeviceBuffer,
) -> Result<()> {
    let client = &weight.client;
    let plane = client.properties().hardware.plane_size_max;
    // A short input gets a block no taller than it needs.
    let tiles = rows.div_ceil(CMMA_TILE).next_power_of_two();
    let (row_planes, row_tiles) = (tiles.div_ceil(4).min(2), tiles.min(4));
    let block_rows = row_planes * row_tiles * CMMA_TILE;
    let block_cols = CMMA_COL_PLANES * CMMA_COL_TILES * CMMA_TILE;
    let (bias_handle, bias_len, has_bias) = match bias_buf {
        Some(b) => (b.clone_handle(), b.len_f32, true),
        None => (
            client.create_from_slice(f32::as_bytes(&[0.0_f32])),
            1,
            false,
        ),
    };
    let output = client.empty(rows * out_features * size_of::<f32>());
    unsafe {
        gemm_f16_cmma::launch_unchecked(
            client,
            CubeCount::Static(
                out_features.div_ceil(block_cols) as u32,
                rows.div_ceil(block_rows) as u32,
                1,
            ),
            CubeDim::new_1d((row_planes * CMMA_COL_PLANES) as u32 * plane),
            CMMA_LANES,
            BufferArg::from_raw_parts(x_buf.clone_handle(), rows * in_features / CMMA_LANES),
            BufferArg::from_raw_parts(
                weight.handle.clone(),
                out_features * in_features / CMMA_LANES,
            ),
            BufferArg::from_raw_parts(bias_handle, bias_len),
            BufferArg::from_raw_parts(output.clone(), rows * out_features),
            rows,
            in_features,
            out_features,
            row_planes,
            row_tiles,
            plane as usize,
            has_bias,
        );
    }
    *out_buf
        .handle
        .lock()
        .expect("WgpuDeviceBuffer handle mutex poisoned") = output;
    Ok(())
}
