//! A packed matrix times a few rows, read straight from its GGUF blocks.
//!
//! `run_packed_linear` unpacks the whole matrix first. That pays off over many
//! rows; writing one token, it costs more than the product. Here the threads of
//! a cube share out the blocks of an output's weights, so each packed byte is
//! read once and no dense copy is made. Everything is f32.
//!
//! Reading is what limits these products, so the K formats load vectors of 16
//! bytes, weights and inputs both, and a cube computes several outputs. The
//! idea of both is from llama.cpp's `mul_mat_vec_q4_k.comp`.

use cubecl::prelude::*;
use ocelotl_core::Result;

use super::packed_linear::{
    PackedFormat, PackedWeight, byte_of, half_from_bits, signed_byte, word_at,
};
use super::{WgpuDeviceBuffer, cubecl_wgpu_err};

const THREADS: usize = 64;
/// Outputs of a K format one cube computes, each with its share of the threads.
/// Milliseconds for the products of one Gemma 4 E4B token on an RX 6600, every
/// matrix its own, Vulkan and ROCm: one output, 15.5 and 15.9; two, 14.3 and
/// 14.5; four, 13.2 and 13.4. Eight took longer. Cubes of 32 threads were slower.
const OUTPUTS: usize = 4;
/// The same for Q6_K. Its big product there, 10240 -> 2560, varies from run to
/// run on Vulkan: 174 to 190 us with four outputs, 133 to 171 with eight, 144 to
/// 171 with sixteen. On ROCm it took 124, 118 and 113. The smallest product,
/// 2560 -> 512, is fastest with four, by one or two microseconds.
const SIX_BIT_OUTPUTS: usize = 8;
/// Values per vector load.
const LANES: usize = 4;

/// `out = x · wᵀ`, for `x` of `rows` rows.
pub(super) fn run_packed_rows(
    x: &WgpuDeviceBuffer,
    rows: usize,
    weight: &PackedWeight,
    in_features: usize,
    out_features: usize,
    out: &WgpuDeviceBuffer,
) -> Result<()> {
    if x.len_f32 != rows * in_features || out.len_f32 != rows * out_features {
        return Err(cubecl_wgpu_err(format!(
            "packed rows: x={} out={} for {rows} rows of {in_features}->{out_features}",
            x.len_f32, out.len_f32
        )));
    }
    let outputs = match weight.format {
        PackedFormat::Q8_0 => 1,
        PackedFormat::Q6K => SIX_BIT_OUTPUTS,
        PackedFormat::Q4K | PackedFormat::Q5K => OUTPUTS,
    };
    let outputs = if out_features % outputs == 0 {
        outputs
    } else {
        1
    };
    let cubes = u32::try_from(out_features / outputs)
        .ok()
        .filter(|n| *n <= 65_535)
        .ok_or_else(|| cubecl_wgpu_err("packed rows: too many outputs for one dispatch"))?;
    let (cubes, dim) = (
        CubeCount::Static(cubes, 1, 1),
        CubeDim::new_1d(THREADS as u32),
    );
    let client = &weight.client;
    // NVIDIA converts integers at a fraction of the speed it multiplies floats. AMD
    // converts any byte of a word at full speed.
    let by_bits = client.name() == "cuda";
    let output = client.empty(size_of::<f32>() * out.len_f32);
    // SAFETY, of all three: `x` and the output have the lengths checked above,
    // and the block bytes were checked against the matrix when it was placed. A
    // K format's rows are whole blocks of 256, so `x` is whole vectors, and so
    // are the blocks of Q4_K and Q5_K.
    let x_arg = || unsafe { BufferArg::from_raw_parts(x.clone_handle(), x.len_f32) };
    let out_arg = || unsafe { BufferArg::from_raw_parts(output.clone(), out.len_f32) };
    let data_arg = |words| unsafe { BufferArg::from_raw_parts(weight.handle.clone(), words) };
    match weight.format {
        PackedFormat::Q4K | PackedFormat::Q5K => unsafe {
            packed_nibbles_kernel::launch_unchecked(
                client,
                cubes,
                dim,
                LANES,
                x_arg(),
                data_arg(weight.words / LANES * LANES),
                out_arg(),
                in_features,
                out_features,
                rows,
                outputs,
                weight.format == PackedFormat::Q5K,
                by_bits,
            );
        },
        PackedFormat::Q6K => unsafe {
            packed_six_kernel::launch_unchecked(
                client,
                cubes,
                dim,
                LANES,
                x_arg(),
                data_arg(weight.words),
                out_arg(),
                in_features,
                out_features,
                rows,
                outputs,
                by_bits,
            );
        },
        PackedFormat::Q8_0 => unsafe {
            packed_bytes_kernel::launch_unchecked(
                client,
                cubes,
                dim,
                x_arg(),
                data_arg(weight.words),
                out_arg(),
                in_features,
                out_features,
                rows,
            );
        },
    }
    super::decoder_ops::swap(out, output);
    Ok(())
}

/// Q4_K, and Q5_K with `fifth`. A thread takes 16 bytes of nibbles at a time,
/// which are 16 values of each of two groups.
///
/// A block is 36 words: two halves, 12 bytes of 6-bit scales and mins, and 32
/// words of nibbles, of which each 8 hold two groups of 32 values. Q5_K has 8
/// words more, before the nibbles: bit `g` of byte `i` is the fifth bit of value
/// `i` in group `g`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn packed_nibbles_kernel<N: Size>(
    x: &[Vector<f32, N>],
    data: &[Vector<u32, N>],
    out: &mut [f32],
    k: usize,
    width: usize,
    #[comptime] rows: usize,
    #[comptime] outputs: usize,
    #[comptime] fifth: bool,
    #[comptime] by_bits: bool,
) {
    let share = comptime!(THREADS / outputs);
    let tid = UNIT_POS as usize;
    let output = CUBE_POS_X as usize * outputs + tid / share;
    // In vectors.
    let (block, nibbles) = comptime!(if fifth { (11usize, 3usize) } else { (9, 1) });
    let bits = comptime!(if fifth { 5u32 } else { 4 });
    let steps = comptime!(if fifth { 32.0f32 } else { 16.0 });
    let mut sums = zeros(rows);
    for unit in range_stepped(tid % share, k / 32, share) {
        let base = (output * (k / 256) + unit / 8) * block;
        let (pair, half) = (unit % 8 / 2, unit % 2);
        let header = data[base];
        let packed = data[base + nibbles + unit % 8];
        let mut fifths = Vector::<u32, N>::new(0);
        if fifth {
            fifths = data[base + 1 + half];
        }
        let (scale, min) = (
            half_from_bits(header.extract(0usize) & 0xffff),
            half_from_bits(header.extract(0usize) >> 16),
        );
        let at = unit / 8 * 64 + pair * 16 + half * 4;
        #[unroll]
        for high in 0..2u32 {
            let group = pair as u32 * 2 + high;
            // ggml's packing, as `group_scale_and_min` reads it.
            let first = byte_of(header.extract(1usize), group % 4);
            let second = byte_of(header.extract(2usize), group % 4);
            let mut s = first & 0x3f;
            let mut m = second & 0x3f;
            if group >= 4 {
                let low = byte_of(header.extract(3usize), group % 4);
                s = (low & 0x0f) | ((first >> 6) << 4);
                m = (low >> 4) | ((second >> 6) << 4);
            }
            let (s, m) = (scale * f32::cast_from(s), min * f32::cast_from(m));
            let mut dots = zeros(rows);
            let mut totals = zeros(rows);
            #[unroll]
            for w in 0..LANES {
                let mut word = (packed.extract(w) >> (high * 4)) & 0x0f0f_0f0f;
                if fifth {
                    word |= ((fifths.extract(w) >> group) & 0x0101_0101) << 4;
                }
                #[unroll]
                for r in 0..rows {
                    let xs = x[r * (k / LANES) + at + high as usize * 8 + w];
                    #[unroll]
                    for i in 0..LANES {
                        let mut q = f32::cast_from(byte_of(word, i as u32));
                        if by_bits {
                            q = one_and_a_part(word, i as u32, bits);
                        }
                        dots[r] = fma(q, xs.extract(i), dots[r]);
                        totals[r] += xs.extract(i);
                    }
                }
            }
            #[unroll]
            for r in 0..rows {
                let mut dot = dots[r];
                if by_bits {
                    dot = (dot - totals[r]) * steps;
                }
                sums[r] += s * dot - m * totals[r];
            }
        }
    }
    add_up(&sums, out, output, width, rows, share);
}

/// Q6_K. A thread takes 16 lanes of the four runs of half a block at a time, 64
/// values. A block is 210 bytes: 128 of low nibbles, 64 of high pairs of bits, 16
/// scales and a half, so every other one starts in the middle of a word.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn packed_six_kernel<N: Size>(
    x: &[Vector<f32, N>],
    data: &[u32],
    out: &mut [f32],
    k: usize,
    width: usize,
    #[comptime] rows: usize,
    #[comptime] outputs: usize,
    #[comptime] by_bits: bool,
) {
    let share = comptime!(THREADS / outputs);
    let tid = UNIT_POS as usize;
    let output = CUBE_POS_X as usize * outputs + tid / share;
    let mut sums = zeros(rows);
    for unit in range_stepped(tid % share, k / 64, share) {
        let base = (output * (k / 256) + unit / 4) * 210;
        let (half, part) = (unit % 4 / 2, unit % 2);
        let lows = base + half * 64 + part * 16;
        let even = sixteen_bytes(data, lows);
        let odd = sixteen_bytes(data, lows + 32);
        let highs = sixteen_bytes(data, base + 128 + half * 32 + part * 16);
        let scale = half_from_bits(word_at(data, base + 208) & 0xffff);
        let scales = base + 192 + half * 8;
        let (first, second) = (word_at(data, scales), word_at(data, scales + 4));
        // In vectors.
        let at = unit / 4 * 64 + half * 32 + part * 4;
        #[unroll]
        for run in 0..4usize {
            let bits = run as u32;
            let pair = if run < 2 { first } else { second };
            let s = scale * signed_byte(byte_of(pair, bits % 2 * 2 + part as u32));
            let mut dots = zeros(rows);
            #[unroll]
            for w in 0..LANES {
                let low = if run % 2 == 0 { even[w] } else { odd[w] };
                let word = ((low >> (bits / 2 * 4)) & 0x0f0f_0f0f)
                    | (((highs[w] >> (bits * 2)) & 0x0303_0303) << 4);
                #[unroll]
                for r in 0..rows {
                    let xs = x[r * (k / LANES) + at + run * 8 + w];
                    #[unroll]
                    for i in 0..LANES {
                        let mut q = f32::cast_from(byte_of(word, i as u32)) - 32.0;
                        if by_bits {
                            // 64ths, and 32 of them less.
                            q = one_and_a_part(word, i as u32, 6u32) - 1.5;
                        }
                        dots[r] = fma(q, xs.extract(i), dots[r]);
                    }
                }
            }
            #[unroll]
            for r in 0..rows {
                let mut dot = dots[r];
                if by_bits {
                    dot *= 64.0;
                }
                sums[r] += s * dot;
            }
        }
    }
    add_up(&sums, out, output, width, rows, share);
}

/// Q8_0, one output per cube. Threads side by side must read words side by side:
/// with a whole block to a thread, a big product took 135 us, not 50.
#[cube(launch_unchecked)]
fn packed_bytes_kernel(
    x: &[f32],
    data: &[u32],
    out: &mut [f32],
    k: usize,
    width: usize,
    #[comptime] rows: usize,
) {
    let output = CUBE_POS_X as usize;
    let mut sums = zeros(rows);
    for unit in range_stepped(UNIT_POS as usize, k / 8, THREADS) {
        // 34 bytes: a half and 32 signed bytes, so every other block starts in
        // the middle of a word.
        let base = (output * (k / 32) + unit / 4) * 34;
        let scale = half_from_bits(word_at(data, base) & 0xffff);
        let first = (base + 2) / 4 + unit % 4 * 2;
        let aligned = base % 4 == 2;
        let mut low = data[first];
        #[unroll]
        for w in 0..2usize {
            let high = data[first + w + 1];
            let word = if aligned {
                low
            } else {
                (low >> 16) | (high << 16)
            };
            low = high;
            #[unroll]
            for i in 0..4usize {
                let value = scale * signed_byte(byte_of(word, i as u32));
                #[unroll]
                for r in 0..rows {
                    sums[r] += value * x[r * k + unit * 8 + w * 4 + i];
                }
            }
        }
    }
    add_up(&sums, out, output, width, rows, THREADS);
}

/// `1 + n / 2^bits` for the number `n` of `bits` bits in byte `index` of `word`, exactly:
/// the bits of `n` are the first of the fraction. No conversion, which would take longer
/// than the multiplication it is for.
#[cube]
fn one_and_a_part(word: u32, index: u32, #[comptime] bits: u32) -> f32 {
    let fraction = (word >> (index * 8)) << comptime!(23 - bits);
    let kept = comptime!(((1u32 << bits) - 1) << (23 - bits));
    f32::reinterpret((fraction & kept) | 0x3f80_0000)
}

#[cube]
fn zeros(#[comptime] len: usize) -> Array<f32> {
    let mut values = Array::<f32>::new(len);
    #[unroll]
    for i in 0..len {
        values[i] = 0.0;
    }
    values
}

/// Sixteen bytes from byte `at` on, which is even.
#[cube]
fn sixteen_bytes(data: &[u32], at: usize) -> Array<u32> {
    let mut words = Array::<u32>::new(4usize);
    let mut low = data[at / 4];
    #[unroll]
    for w in 0..4usize {
        let high = data[at / 4 + w + 1];
        words[w] = select(at % 4 == 0, low, (low >> 16) | (high << 16));
        low = high;
    }
    words
}

/// Add up `sums` over each `share` threads of the cube, and write column `output`
/// of `rows` rows of `width`.
#[cube]
fn add_up(
    sums: &Array<f32>,
    out: &mut [f32],
    output: usize,
    width: usize,
    #[comptime] rows: usize,
    #[comptime] share: usize,
) {
    let tid = UNIT_POS as usize;
    let mut shared = Shared::<[f32]>::new_slice(comptime!(THREADS * rows));
    #[unroll]
    for r in 0..rows {
        shared[r * THREADS + tid] = sums[r];
    }
    sync_cube();
    // From the built-in: a counter that starts as a constant cannot change.
    let mut half = CUBE_DIM as usize / (THREADS / share * 2);
    while half > 0 {
        if tid % share < half {
            #[unroll]
            for r in 0..rows {
                shared[r * THREADS + tid] += shared[r * THREADS + tid + half];
            }
        }
        sync_cube();
        half /= 2;
    }
    if tid % share == 0 {
        #[unroll]
        for r in 0..rows {
            out[r * width + output] = shared[r * THREADS + tid];
        }
    }
}
