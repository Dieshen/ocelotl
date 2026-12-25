//! The f16 tensor-core linear for Vulkan devices with NVIDIA's
//! `VK_NV_cooperative_matrix2`: one matrix per workgroup, which the driver
//! splits among its threads and stages through shared memory itself.
//!
//! This is the extension llama.cpp uses on these cards. Blocks of tiles written
//! with `VK_KHR_cooperative_matrix` alone stall after about ten seconds of
//! steady work (docs/benchmarks/gemma4-gpu.md); other devices keep the one-tile
//! kernel in the parent module.

use cubecl::cmma::Cube;
use cubecl::ir::features::CubeMmaConfig;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use ocelotl_core::Result;

use super::Client;
use super::decoder_ops::{cell_count, cell_dim};

/// Threads in a workgroup, and the `rows x columns` of output it computes,
/// `inner` values of the inner dimension at a time.
#[derive(Clone, Copy)]
pub(super) struct Block {
    threads: u32,
    rows: usize,
    cols: usize,
    inner: usize,
}

/// The first is for more than [`SHORT_ROWS`] rows. On an RTX 4080 SUPER it is
/// faster than llama.cpp's 256x128 for every matrix of Gemma4 at 512 and at 1,024
/// rows: a 2560x512 matrix makes 16 of those, for 80 cores.
const BLOCK: Block = Block {
    threads: 256,
    rows: 64,
    cols: 128,
    inner: 64,
};
const SHORT_BLOCK: Block = Block {
    threads: 256,
    rows: SHORT_ROWS,
    cols: 64,
    inner: 128,
};
const SHORT_ROWS: usize = 32;

/// The block for a product of `rows` rows. `None` where the device has no
/// workgroup matrices of f16 in that size.
pub(super) fn block_for(client: &Client, rows: usize) -> Option<Block> {
    let matmul = &client.features().matmul;
    let block = if rows > SHORT_ROWS {
        BLOCK
    } else {
        SHORT_BLOCK
    };
    let runs = matmul.cube_mma.iter().any(|config| fits(config, &block));
    (matmul.cmma_tensor_addressing && runs).then_some(block)
}

fn fits(config: &CubeMmaConfig, block: &Block) -> bool {
    let whole = |size: usize, granularity: u32, max: u32| {
        granularity > 0 && size % granularity as usize == 0 && size <= max as usize
    };
    config.a_type == ElemType::Float(FloatKind::F16)
        && config.b_type == ElemType::Float(FloatKind::F16)
        && config.cd_type == ElemType::Float(FloatKind::F32)
        && config.units_per_block == Some(block.threads)
        && whole(block.rows, config.m_granularity, config.m_max)
        && whole(block.cols, config.n_granularity, config.n_max)
        && whole(block.inner, config.k_granularity, config.k_max)
}

/// `out[rows][width] = x[rows][k] · w[width][k]ᵀ`, one block of `out` per
/// workgroup. Loads past an edge give zero and stores past one are dropped.
#[cube(launch_unchecked)]
fn gemm_f16_workgroup(
    x: &[half::f16],
    w: &[half::f16],
    out: &mut [f32],
    rows: u32,
    k: u32,
    width: u32,
    #[comptime] block: (usize, usize, usize),
) {
    let (m, n, inner) = block;
    let row0 = CUBE_POS_Y * m as u32;
    let col0 = CUBE_POS_X * n as u32;

    let x = TensorView::new(x, seq![rows, k]).finish();
    let w = TensorView::new(w, seq![width, k]).finish();
    let out = TensorView::new(&*out, seq![rows, width]).finish();

    let acc = cmma::Matrix::<f32, Cube>::from_value(
        cmma::MatrixIdent::Accumulator,
        m,
        n,
        inner,
        cmma::MatrixLayout::Undefined,
        0.0,
    );
    let mut a = unsafe {
        cmma::Matrix::<half::f16, Cube>::uninitialized(
            cmma::MatrixIdent::A,
            m,
            n,
            inner,
            cmma::MatrixLayout::Undefined,
        )
    };
    let mut b = unsafe {
        cmma::Matrix::<half::f16, Cube>::uninitialized(
            cmma::MatrixIdent::B,
            m,
            n,
            inner,
            cmma::MatrixLayout::Undefined,
        )
    };
    for at in range_stepped(0, k, inner as u32) {
        let lines = x.slice(seq![row0, at], seq![m as u32, inner as u32]);
        cmma::load_tensor(&mut a, &lines);
        let lines = w.slice(seq![col0, at], seq![n as u32, inner as u32]);
        cmma::load_tensor(&mut b, &lines.permuted(seq![1, 0]));
        cmma::execute(&a, &b, &acc, &acc);
    }
    let mut mine = out.slice(seq![row0, col0], seq![m as u32, n as u32]);
    cmma::store_tensor(&mut mine, &acc);
}

/// `out[row][col] += bias[col]`.
#[cube(launch_unchecked)]
fn add_to_rows(bias: &[f32], out: &mut [f32]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] += bias[ABSOLUTE_POS % bias.len()];
    }
}

/// Handles of one product; every length is implied by the three sizes.
pub(super) struct Product {
    pub(super) x: cubecl::server::Handle,
    pub(super) w: cubecl::server::Handle,
    /// `width` values.
    pub(super) bias: Option<cubecl::server::Handle>,
    pub(super) out: cubecl::server::Handle,
    pub(super) rows: usize,
    pub(super) k: usize,
    pub(super) width: usize,
}

pub(super) fn run_gemm_f16_workgroup(
    client: &Client,
    block: Block,
    product: Product,
) -> Result<()> {
    let Product {
        x,
        w,
        bias,
        out,
        rows,
        k,
        width,
    } = product;
    // SAFETY: the caller allocated `rows * k`, `width * k` and `rows * width`
    // values, and the tensor views keep every access within those shapes.
    unsafe {
        gemm_f16_workgroup::launch_unchecked(
            client,
            CubeCount::Static(
                width.div_ceil(block.cols) as u32,
                rows.div_ceil(block.rows) as u32,
                1,
            ),
            CubeDim::new_1d(block.threads),
            BufferArg::from_raw_parts(x, rows * k),
            BufferArg::from_raw_parts(w, width * k),
            BufferArg::from_raw_parts(out.clone(), rows * width),
            rows as u32,
            k as u32,
            width as u32,
            (block.rows, block.cols, block.inner),
        );
        if let Some(bias) = bias {
            add_to_rows::launch_unchecked(
                client,
                cell_count(rows * width)?,
                cell_dim(),
                BufferArg::from_raw_parts(bias, width),
                BufferArg::from_raw_parts(out, rows * width),
            );
        }
    }
    Ok(())
}
