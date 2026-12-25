//! A packed matrix times a few rows, read straight from its GGUF blocks.
//!
//! `run_packed_linear` unpacks the whole matrix first. That pays off over many
//! rows; writing one token, it costs more than the product. Here a cube computes
//! one output and its threads share out the blocks of that output's weights, so
//! each packed byte is read once and no dense copy is made. Everything is f32.

use cubecl::prelude::*;
use ocelotl_core::Result;

use super::packed_linear::{PackedFormat, PackedWeight, half_from_bits, signed_byte};
use super::{WgpuDeviceBuffer, cubecl_wgpu_err};

const THREADS: usize = 64;

/// The kernel compiles one of these in.
const Q4K: u32 = 0;
const Q6K: u32 = 1;
const Q8_0: u32 = 2;
const Q5K: u32 = 3;

/// `out = x · wᵀ`, for `x` of `rows` rows.
pub(super) fn run_packed_rows(
    x: &WgpuDeviceBuffer,
    rows: usize,
    weight: &PackedWeight,
    in_features: usize,
    out_features: usize,
    out: &WgpuDeviceBuffer,
) -> Result<()> {
    let count = u32::try_from(out_features)
        .ok()
        .filter(|n| *n <= 65_535)
        .ok_or_else(|| cubecl_wgpu_err("packed rows: too many outputs for one dispatch"))?;
    if x.len_f32 != rows * in_features || out.len_f32 != rows * out_features {
        return Err(cubecl_wgpu_err(format!(
            "packed rows: x={} out={} for {rows} rows of {in_features}->{out_features}",
            x.len_f32, out.len_f32
        )));
    }
    let (format, unit) = match weight.format {
        PackedFormat::Q4K => (Q4K, 8),
        PackedFormat::Q5K => (Q5K, 8),
        PackedFormat::Q6K => (Q6K, 16),
        PackedFormat::Q8_0 => (Q8_0, 8),
    };
    let client = &weight.client;
    let output = client.empty(size_of::<f32>() * out.len_f32);
    // SAFETY: `x` and the output have the lengths checked above, and the block
    // bytes were checked against the matrix when it was placed.
    unsafe {
        packed_rows_kernel::launch_unchecked(
            client,
            CubeCount::Static(count, 1, 1),
            CubeDim::new_1d(THREADS as u32),
            BufferArg::from_raw_parts(x.clone_handle(), x.len_f32),
            BufferArg::from_raw_parts(weight.handle.clone(), weight.words),
            BufferArg::from_raw_parts(output.clone(), out.len_f32),
            in_features,
            out_features,
            in_features / unit,
            rows,
            format,
        );
    }
    super::decoder_ops::swap(out, output);
    Ok(())
}

/// Four bytes from any byte offset.
#[cube]
fn word_at(data: &[u32], byte: usize) -> u32 {
    let shift = (byte % 4) as u32 * 8;
    let low = data[byte / 4];
    if shift == 0 {
        low
    } else {
        (low >> shift) | (data[byte / 4 + 1] << (32 - shift))
    }
}

/// Byte `index` of the four in `word`.
#[cube]
fn byte_of(word: u32, index: u32) -> u32 {
    (word >> (index * 8)) & 0xff
}

/// One cube per output. A unit is the values one step reads together: 8 for
/// Q4_K, Q5_K and Q8_0, 16 for Q6_K. Threads side by side must read words side by
/// side: with a whole Q8_0 block to a thread, a big product took 135 us, not 50.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn packed_rows_kernel(
    x: &[f32],
    data: &[u32],
    out: &mut [f32],
    k: usize,
    n: usize,
    units: usize,
    #[comptime] rows: usize,
    #[comptime] format: u32,
) {
    let output = CUBE_POS_X as usize;
    let tid = UNIT_POS as usize;
    let mut sums = Array::<f32>::new(rows);
    #[unroll]
    for r in 0..rows {
        sums[r] = 0.0;
    }
    for unit in range_stepped(tid, units, THREADS) {
        if format == Q4K || format == Q5K {
            // 36 words: two halves, 12 bytes of 6-bit scales and mins, and 32
            // words of nibbles. Each 8 words hold two groups of 32 values.
            // Q5_K has 8 words more, before the nibbles: bit `g` of byte `i` is
            // the fifth bit of value `i` in group `g`.
            let (words, nibbles) = comptime!(if format == Q5K {
                (44usize, 12usize)
            } else {
                (36, 4)
            });
            let base = (output * (k / 256) + unit / 32) * words;
            let w = unit % 32;
            let halves = data[base];
            let scale = half_from_bits(halves & 0xffff);
            let min = half_from_bits(halves >> 16);
            let packed = data[base + nibbles + w];
            let mut fifths = 0u32;
            if format == Q5K {
                fifths = data[base + 4 + w % 8];
            }
            let group = (w / 8 * 2) as u32;
            let at = unit / 32 * 256 + w / 8 * 64 + w % 8 * 4;
            #[unroll]
            for high in 0..2u32 {
                let g = group + high;
                // ggml's packing: groups 4 to 7 have their top two bits in the
                // spare bits of the first four.
                let (first, second) = (data[base + 1], data[base + 2]);
                let mut s = byte_of(first, g % 4) & 0x3f;
                let mut m = byte_of(second, g % 4) & 0x3f;
                if g >= 4 {
                    let low = byte_of(data[base + 3], g % 4);
                    s = (low & 0x0f) | ((byte_of(first, g % 4) >> 6) << 4);
                    m = (low >> 4) | ((byte_of(second, g % 4) >> 6) << 4);
                }
                let (s, m) = (scale * f32::cast_from(s), min * f32::cast_from(m));
                #[unroll]
                for i in 0..4usize {
                    let mut q = (packed >> (i as u32 * 8 + high * 4)) & 0x0f;
                    if format == Q5K {
                        q |= ((fifths >> (i as u32 * 8 + g)) & 1) << 4;
                    }
                    let value = s * f32::cast_from(q) - m;
                    #[unroll]
                    for r in 0..rows {
                        sums[r] += value * x[r * k + at + high as usize * 32 + i];
                    }
                }
            }
        } else if format == Q6K {
            // 210 bytes: 128 of low nibbles, 64 of high pairs of bits, 16
            // scales and a half. Four lanes of all four 32-value runs.
            let base = (output * (k / 256) + unit / 16) * 210;
            let half = unit % 16 / 8;
            let lane = unit % 8 * 4;
            let scale = half_from_bits(word_at(data, base + 208) & 0xffff);
            let lows = base + half * 64 + lane;
            let (even, odd) = (word_at(data, lows), word_at(data, lows + 32));
            let highs = word_at(data, base + 128 + half * 32 + lane);
            let at = unit / 16 * 256 + half * 128 + lane;
            #[unroll]
            for run in 0..4usize {
                let index = base + 192 + half * 8 + run * 2 + lane / 16;
                let s = scale * signed_byte(word_at(data, index) & 0xff);
                let low = if run % 2 == 0 { even } else { odd };
                let run_bits = run as u32;
                #[unroll]
                for i in 0..4usize {
                    let nibble = (byte_of(low, i as u32) >> (run_bits / 2 * 4)) & 0x0f;
                    let pair = (byte_of(highs, i as u32) >> (run_bits * 2)) & 0x03;
                    let value = s * (f32::cast_from(nibble | (pair << 4)) - 32.0);
                    #[unroll]
                    for r in 0..rows {
                        sums[r] += value * x[r * k + at + run * 32 + i];
                    }
                }
            }
        } else {
            // 34 bytes: a half and 32 signed bytes, so every other block starts
            // in the middle of a word.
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
    }
    let mut shared = Shared::<[f32]>::new_slice(comptime!(THREADS * rows));
    #[unroll]
    for r in 0..rows {
        shared[r * THREADS + tid] = sums[r];
    }
    sync_cube();
    // From the built-in: a counter that starts as a constant cannot change.
    let mut half = CUBE_DIM as usize / 2;
    while half > 0 {
        if tid < half {
            #[unroll]
            for r in 0..rows {
                shared[r * THREADS + tid] += shared[r * THREADS + tid + half];
            }
        }
        sync_cube();
        half /= 2;
    }
    if tid == 0 {
        #[unroll]
        for r in 0..rows {
            out[r * n + output] = shared[r * THREADS];
        }
    }
}
