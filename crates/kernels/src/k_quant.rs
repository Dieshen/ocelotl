use ocelotl_core::Result;

use crate::{checked_len_product, kernel_err};

const QK_K: usize = 256;
const Q4_K_BLOCK_BYTES: usize = 144;
const Q5_K_BLOCK_BYTES: usize = 176;
const Q6_K_BLOCK_BYTES: usize = 210;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlKQuantKind {
    Q4K,
    Q5K,
    Q6K,
}

#[derive(Debug, Clone, Copy)]
pub struct GgmlKQuantMatrixRef<'a> {
    /// GGUF logical input width. Must be block-aligned.
    pub input_features: usize,
    /// GGUF logical output width.
    pub output_features: usize,
    pub kind: GgmlKQuantKind,
    /// Raw GGUF K-quant tensor bytes in output-row order.
    pub data: &'a [u8],
}

impl GgmlKQuantMatrixRef<'_> {
    fn row_bytes(&self) -> usize {
        let block_bytes = match self.kind {
            GgmlKQuantKind::Q4K => Q4_K_BLOCK_BYTES,
            GgmlKQuantKind::Q5K => Q5_K_BLOCK_BYTES,
            GgmlKQuantKind::Q6K => Q6_K_BLOCK_BYTES,
        };
        (self.input_features / QK_K) * block_bytes
    }

    /// The same matrix restricted to output rows `start..start + count`. Each
    /// output row is stored whole, so a slice of rows is a slice of bytes.
    pub(crate) fn rows(&self, start: usize, count: usize) -> GgmlKQuantMatrixRef<'_> {
        let row_bytes = self.row_bytes();
        GgmlKQuantMatrixRef {
            input_features: self.input_features,
            output_features: count,
            kind: self.kind,
            data: &self.data[start * row_bytes..(start + count) * row_bytes],
        }
    }
}

pub fn linear_q8_k_k_quant(
    x: &[f32],
    rows: usize,
    matrix: GgmlKQuantMatrixRef<'_>,
    out: &mut [f32],
) -> Result<()> {
    validate_k_quant_linear(x, rows, matrix, out)?;
    linear_q8_k_k_quant_compute(x, rows, matrix, out)
}

/// The compute body, after validation. Every output cell is one
/// `vec_dot_*_q8_k` over that output row and that input row's Q8_K blocks, so
/// computing any subset of cells, on any thread, gives the same bits.
pub(crate) fn linear_q8_k_k_quant_compute(
    x: &[f32],
    rows: usize,
    matrix: GgmlKQuantMatrixRef<'_>,
    out: &mut [f32],
) -> Result<()> {
    match matrix.kind {
        GgmlKQuantKind::Q4K => linear_q8_k_q4_k(x, rows, matrix, out),
        GgmlKQuantKind::Q5K => linear_q8_k_q5_k(x, rows, matrix, out),
        GgmlKQuantKind::Q6K => linear_q8_k_q6_k(x, rows, matrix, out),
    }
}

pub(crate) fn validate_k_quant_linear(
    x: &[f32],
    rows: usize,
    matrix: GgmlKQuantMatrixRef<'_>,
    out: &[f32],
) -> Result<()> {
    if matrix.input_features == 0 || matrix.output_features == 0 {
        return Err(kernel_err(
            "linear_q8_k_k_quant dimensions must be non-zero",
        ));
    }
    if matrix.input_features % QK_K != 0 {
        return Err(kernel_err(format!(
            "linear_q8_k_k_quant input_features {} is not divisible by Q8_K/K-quant block size {QK_K}",
            matrix.input_features
        )));
    }
    let x_expected =
        checked_len_product("linear_q8_k_k_quant", "x", &[rows, matrix.input_features])?;
    let out_expected = checked_len_product(
        "linear_q8_k_k_quant",
        "out",
        &[rows, matrix.output_features],
    )?;
    if x.len() != x_expected {
        return Err(kernel_err(format!(
            "linear_q8_k_k_quant x.len()={} does not match rows*input_features={}*{}={x_expected}",
            x.len(),
            rows,
            matrix.input_features
        )));
    }
    if out.len() != out_expected {
        return Err(kernel_err(format!(
            "linear_q8_k_k_quant out.len()={} does not match rows*output_features={}*{}={out_expected}",
            out.len(),
            rows,
            matrix.output_features
        )));
    }

    let block_bytes = match matrix.kind {
        GgmlKQuantKind::Q4K => Q4_K_BLOCK_BYTES,
        GgmlKQuantKind::Q5K => Q5_K_BLOCK_BYTES,
        GgmlKQuantKind::Q6K => Q6_K_BLOCK_BYTES,
    };
    let blocks_per_output = matrix.input_features / QK_K;
    let expected_blocks = matrix
        .output_features
        .checked_mul(blocks_per_output)
        .ok_or_else(|| kernel_err("linear_q8_k_k_quant block count overflows usize"))?;
    let expected_bytes = expected_blocks
        .checked_mul(block_bytes)
        .ok_or_else(|| kernel_err("linear_q8_k_k_quant raw weight byte length overflows usize"))?;
    if matrix.data.len() != expected_bytes {
        return Err(kernel_err(format!(
            "linear_q8_k_k_quant raw weight bytes {} do not match expected {expected_bytes}",
            matrix.data.len()
        )));
    }
    Ok(())
}

fn linear_q8_k_q4_k(
    x: &[f32],
    rows: usize,
    matrix: GgmlKQuantMatrixRef<'_>,
    out: &mut [f32],
) -> Result<()> {
    let blocks_per_output = matrix.input_features / QK_K;
    let row_bytes = blocks_per_output * Q4_K_BLOCK_BYTES;

    for row in 0..rows {
        let x_start = row * matrix.input_features;
        let q8_blocks = quantize_row_q8_k(&x[x_start..x_start + matrix.input_features])?;
        for output in 0..matrix.output_features {
            let weight_start = output * row_bytes;
            out[row * matrix.output_features + output] = vec_dot_q4_k_q8_k(
                &matrix.data[weight_start..weight_start + row_bytes],
                &q8_blocks,
            );
        }
    }
    Ok(())
}

fn linear_q8_k_q5_k(
    x: &[f32],
    rows: usize,
    matrix: GgmlKQuantMatrixRef<'_>,
    out: &mut [f32],
) -> Result<()> {
    let blocks_per_output = matrix.input_features / QK_K;
    let row_bytes = blocks_per_output * Q5_K_BLOCK_BYTES;

    for row in 0..rows {
        let x_start = row * matrix.input_features;
        let q8_blocks = quantize_row_q8_k(&x[x_start..x_start + matrix.input_features])?;
        for output in 0..matrix.output_features {
            let weight_start = output * row_bytes;
            out[row * matrix.output_features + output] = vec_dot_q5_k_q8_k(
                &matrix.data[weight_start..weight_start + row_bytes],
                &q8_blocks,
            );
        }
    }
    Ok(())
}

fn linear_q8_k_q6_k(
    x: &[f32],
    rows: usize,
    matrix: GgmlKQuantMatrixRef<'_>,
    out: &mut [f32],
) -> Result<()> {
    let blocks_per_output = matrix.input_features / QK_K;
    let row_bytes = blocks_per_output * Q6_K_BLOCK_BYTES;

    for row in 0..rows {
        let x_start = row * matrix.input_features;
        let q8_blocks = quantize_row_q8_k(&x[x_start..x_start + matrix.input_features])?;
        for output in 0..matrix.output_features {
            let weight_start = output * row_bytes;
            out[row * matrix.output_features + output] = vec_dot_q6_k_q8_k(
                &matrix.data[weight_start..weight_start + row_bytes],
                &q8_blocks,
            );
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct Q8KBlock {
    d: f32,
    qs: [i8; QK_K],
    sums16: [i32; QK_K / 16],
}

fn quantize_row_q8_k(input: &[f32]) -> Result<Vec<Q8KBlock>> {
    debug_assert_eq!(input.len() % QK_K, 0);
    let mut blocks = Vec::with_capacity(input.len() / QK_K);
    for block_input in input.chunks_exact(QK_K) {
        let mut max = 0.0_f32;
        let mut amax = 0.0_f32;
        for value in block_input {
            if !value.is_finite() {
                return Err(kernel_err(
                    "linear_q8_k_k_quant input contains non-finite value",
                ));
            }
            let abs = value.abs();
            if abs > amax {
                amax = abs;
                max = *value;
            }
        }

        let mut block = Q8KBlock {
            d: 0.0,
            qs: [0; QK_K],
            sums16: [0; QK_K / 16],
        };
        if amax == 0.0 {
            blocks.push(block);
            continue;
        }

        let iscale = -127.0 / max;
        for (idx, value) in block_input.iter().enumerate() {
            let scaled = iscale * *value;
            if !scaled.is_finite() || scaled.abs() > 4_194_303.0 {
                return Err(kernel_err(
                    "linear_q8_k_k_quant Q8_K scaled value is out of range",
                ));
            }
            let quant = nearest_int(scaled).min(127);
            if !(-128..=127).contains(&quant) {
                return Err(kernel_err("linear_q8_k_k_quant Q8_K value does not fit i8"));
            }
            block.qs[idx] = quant as i8;
        }
        for group in 0..QK_K / 16 {
            let start = group * 16;
            block.sums16[group] = block.qs[start..start + 16]
                .iter()
                .map(|value| i32::from(*value))
                .sum();
        }
        block.d = 1.0 / iscale;
        blocks.push(block);
    }
    Ok(blocks)
}

fn vec_dot_q4_k_q8_k(raw_q4_k_row: &[u8], q8_blocks: &[Q8KBlock]) -> f32 {
    debug_assert_eq!(raw_q4_k_row.len(), q8_blocks.len() * Q4_K_BLOCK_BYTES);
    let mut accumulator = [0.0_f32; 8];
    let mut min_accumulator = [0.0_f32; 4];

    for (raw_block, q8) in raw_q4_k_row
        .chunks_exact(Q4_K_BLOCK_BYTES)
        .zip(q8_blocks.iter())
    {
        let d = q8.d * f16_le_at(raw_block, 0);
        let dmin = -q8.d * f16_le_at(raw_block, 2);
        let scales = &raw_block[4..16];
        let qs = &raw_block[16..144];

        for (lane, min_acc) in min_accumulator.iter_mut().enumerate() {
            let group0 = lane * 2;
            let group1 = group0 + 1;
            let (_, min0) = get_scale_min_k4(group0, scales);
            let (_, min1) = get_scale_min_k4(group1, scales);
            let sum0 = q8.sums16[group0 * 2] + q8.sums16[group0 * 2 + 1];
            let sum1 = q8.sums16[group1 * 2] + q8.sums16[group1 * 2 + 1];
            let min_product = i32::from(min0) * sum0 + i32::from(min1) * sum1;
            *min_acc = dmin.mul_add(min_product as f32, *min_acc);
        }

        let mut aux32 = [0_i32; 8];
        for group64 in 0..QK_K / 64 {
            let (low_scale, _) = get_scale_min_k4(group64 * 2, scales);
            let (high_scale, _) = get_scale_min_k4(group64 * 2 + 1, scales);
            let q_start = group64 * 32;
            let value_start = group64 * 64;
            for (lane, aux) in aux32.iter_mut().enumerate() {
                let chunk_start = lane * 4;
                let mut low_sum = 0_i32;
                let mut high_sum = 0_i32;
                for offset in 0..4 {
                    let packed = qs[q_start + chunk_start + offset];
                    low_sum += i32::from(q8.qs[value_start + chunk_start + offset])
                        * i32::from(packed & 0x0f);
                    high_sum += i32::from(q8.qs[value_start + 32 + chunk_start + offset])
                        * i32::from(packed >> 4);
                }
                *aux += i32::from(low_scale) * low_sum + i32::from(high_scale) * high_sum;
            }
        }

        for (lane, aux) in aux32.iter().enumerate() {
            accumulator[lane] = d.mul_add(*aux as f32, accumulator[lane]);
        }
    }

    hsum_float_8_avx(accumulator) + hsum_float_4_sse(min_accumulator)
}

fn vec_dot_q5_k_q8_k(raw_q5_k_row: &[u8], q8_blocks: &[Q8KBlock]) -> f32 {
    debug_assert_eq!(raw_q5_k_row.len(), q8_blocks.len() * Q5_K_BLOCK_BYTES);
    let mut accumulator = [0.0_f32; 8];
    let mut min_sum = 0.0_f32;

    for (raw_block, q8) in raw_q5_k_row
        .chunks_exact(Q5_K_BLOCK_BYTES)
        .zip(q8_blocks.iter())
    {
        let d = q8.d * f16_le_at(raw_block, 0);
        let dmin = -q8.d * f16_le_at(raw_block, 2);
        let scales = &raw_block[4..16];
        let qh = &raw_block[16..48];
        let qs = &raw_block[48..176];
        let mut quants = [0_i32; QK_K];
        let mut aux32 = [0_i32; 8];

        let mut high_bit = 1_u8;
        for pair in 0..QK_K / 64 {
            let q_base = pair * 32;
            let value_base = pair * 64;
            for lane in 0..32 {
                quants[value_base + lane] = i32::from(qs[q_base + lane] & 0x0f)
                    + if (qh[lane] & high_bit) != 0 { 16 } else { 0 };
            }
            high_bit <<= 1;
            for lane in 0..32 {
                quants[value_base + 32 + lane] = i32::from(qs[q_base + lane] >> 4)
                    + if (qh[lane] & high_bit) != 0 { 16 } else { 0 };
            }
            high_bit <<= 1;
        }

        let mut sumi = 0_i32;
        for group16 in 0..QK_K / 16 {
            let (_, min) = get_scale_min_k4(group16 / 2, scales);
            sumi += q8.sums16[group16] * i32::from(min);
        }
        min_sum = dmin.mul_add(sumi as f32, min_sum);

        for group32 in 0..QK_K / 32 {
            let (scale, _) = get_scale_min_k4(group32, scales);
            let value_start = group32 * 32;
            for (lane, aux) in aux32.iter_mut().enumerate() {
                let chunk_start = value_start + lane * 4;
                let chunk_sum = (0..4)
                    .map(|offset| {
                        i32::from(q8.qs[chunk_start + offset]) * quants[chunk_start + offset]
                    })
                    .sum::<i32>();
                *aux += i32::from(scale) * chunk_sum;
            }
        }

        for (lane, aux) in aux32.iter().enumerate() {
            accumulator[lane] = d.mul_add(*aux as f32, accumulator[lane]);
        }
    }

    hsum_float_8_avx(accumulator) + min_sum
}

/// ggml's `hsum_float_8`: lanes 0-3 plus 4-7, then (0+2)+(1+3).
pub(crate) fn hsum_float_8_avx(values: [f32; 8]) -> f32 {
    let pair0 = values[4] + values[0];
    let pair1 = values[5] + values[1];
    let pair2 = values[6] + values[2];
    let pair3 = values[7] + values[3];
    (pair0 + pair2) + (pair1 + pair3)
}

fn hsum_float_4_sse(values: [f32; 4]) -> f32 {
    (values[0] + values[2]) + (values[1] + values[3])
}

fn vec_dot_q6_k_q8_k(raw_q6_k_row: &[u8], q8_blocks: &[Q8KBlock]) -> f32 {
    debug_assert_eq!(raw_q6_k_row.len(), q8_blocks.len() * Q6_K_BLOCK_BYTES);
    let mut accumulator = [0.0_f32; 8];

    for (raw_block, q8) in raw_q6_k_row
        .chunks_exact(Q6_K_BLOCK_BYTES)
        .zip(q8_blocks.iter())
    {
        let ql = &raw_block[0..128];
        let qh = &raw_block[128..192];
        let scales = &raw_block[192..208];
        let mut quants = [0_i32; QK_K];

        for super_group in 0..2 {
            let ql_base = super_group * 64;
            let qh_base = super_group * 32;
            let value_base = super_group * 128;
            for l in 0..32 {
                let high = qh[qh_base + l];
                quants[value_base + l] = i32::from((ql[ql_base + l] & 0x0f) | ((high & 0x03) << 4));
                quants[value_base + l + 32] =
                    i32::from((ql[ql_base + l + 32] & 0x0f) | (((high >> 2) & 0x03) << 4));
                quants[value_base + l + 64] =
                    i32::from((ql[ql_base + l] >> 4) | (((high >> 4) & 0x03) << 4));
                quants[value_base + l + 96] =
                    i32::from((ql[ql_base + l + 32] >> 4) | (((high >> 6) & 0x03) << 4));
            }
        }

        let mut aux32 = [0_i32; 8];
        for group32 in 0..QK_K / 32 {
            let value_start = group32 * 32;
            let low_scale = i32::from(i8::from_ne_bytes([scales[group32 * 2]]));
            let high_scale = i32::from(i8::from_ne_bytes([scales[group32 * 2 + 1]]));
            for (lane, aux) in aux32.iter_mut().enumerate() {
                let chunk_start = value_start + lane * 4;
                let chunk_sum = (0..4)
                    .map(|offset| {
                        i32::from(q8.qs[chunk_start + offset]) * quants[chunk_start + offset]
                    })
                    .sum::<i32>();
                let scale = if lane < 4 { low_scale } else { high_scale };
                *aux += scale * chunk_sum;
            }
        }

        for (lane, aux) in aux32.iter_mut().enumerate() {
            let scale0 = i32::from(i8::from_ne_bytes([scales[lane * 2]]));
            let scale1 = i32::from(i8::from_ne_bytes([scales[lane * 2 + 1]]));
            let zero_point = (q8.sums16[lane * 2] * scale0 + q8.sums16[lane * 2 + 1] * scale1) * 32;
            *aux -= zero_point;
        }

        let d = q8.d * f16_le_at(raw_block, 208);
        for (lane, aux) in aux32.iter().enumerate() {
            accumulator[lane] = d.mul_add(*aux as f32, accumulator[lane]);
        }
    }

    hsum_float_8_avx(accumulator)
}

fn get_scale_min_k4(index: usize, scales: &[u8]) -> (u8, u8) {
    debug_assert_eq!(scales.len(), 12);
    debug_assert!(index < 8);
    if index < 4 {
        (scales[index] & 0x3f, scales[index + 4] & 0x3f)
    } else {
        (
            (scales[index + 4] & 0x0f) | ((scales[index - 4] >> 6) << 4),
            (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4),
        )
    }
}

fn nearest_int(value: f32) -> i32 {
    let bits = (value + 12_582_912.0).to_bits();
    ((bits & 0x007f_ffff) as i32) - 0x0040_0000
}

fn f16_le_at(data: &[u8], offset: usize) -> f32 {
    let bits = u16::from_le_bytes([data[offset], data[offset + 1]]);
    f16_bits_to_f32(bits)
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = (bits & 0x03ff) as u32;

    let f32_bits = match exp {
        0 => {
            if frac == 0 {
                sign
            } else {
                let mut frac_norm = frac;
                let mut exp_unbiased = -14_i32;
                while (frac_norm & 0x0400) == 0 {
                    frac_norm <<= 1;
                    exp_unbiased -= 1;
                }
                frac_norm &= 0x03ff;
                let exp32 = (exp_unbiased + 127) as u32;
                sign | (exp32 << 23) | (frac_norm << 13)
            }
        }
        0x1f => sign | 0x7f80_0000 | (frac << 13),
        _ => {
            let exp32 = u32::from(exp) + (127 - 15);
            sign | (exp32 << 23) | (frac << 13)
        }
    };
    f32::from_bits(f32_bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ocelotl_core::OcelotlError;

    fn q4_single_weight_block() -> Vec<u8> {
        let mut block = vec![0_u8; Q4_K_BLOCK_BYTES];
        block[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        block[4] = 1;
        block[16] = 0x01;
        block
    }

    fn q4_single_min_block() -> Vec<u8> {
        let mut block = vec![0_u8; Q4_K_BLOCK_BYTES];
        block[2..4].copy_from_slice(&0x3c00_u16.to_le_bytes());
        block[8] = 1;
        block
    }

    fn q6_single_weight_block() -> Vec<u8> {
        let mut block = vec![0_u8; Q6_K_BLOCK_BYTES];
        block[0] = 0x01;
        block[128] = 0x02;
        block[192] = 1;
        block[208..210].copy_from_slice(&0x3c00_u16.to_le_bytes());
        block
    }

    fn q5_single_weight_block() -> Vec<u8> {
        let mut block = vec![0_u8; Q5_K_BLOCK_BYTES];
        block[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        block[4] = 1;
        block[48] = 0x01;
        block
    }

    fn q5_single_min_block() -> Vec<u8> {
        let mut block = vec![0_u8; Q5_K_BLOCK_BYTES];
        block[2..4].copy_from_slice(&0x3c00_u16.to_le_bytes());
        block[8] = 1;
        block
    }

    /// Random K-quant rows with finite, small f16 scales, so every dot product
    /// is a long, order-sensitive float sum: any change in summation order
    /// shows up in the low bits.
    fn random_k_quant(kind: GgmlKQuantKind, outputs: usize, inputs: usize, seed: u64) -> Vec<u8> {
        let (block_bytes, scale_offsets): (usize, &[usize]) = match kind {
            GgmlKQuantKind::Q4K => (Q4_K_BLOCK_BYTES, &[0, 2]),
            GgmlKQuantKind::Q5K => (Q5_K_BLOCK_BYTES, &[0, 2]),
            GgmlKQuantKind::Q6K => (Q6_K_BLOCK_BYTES, &[208]),
        };
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let mut data: Vec<u8> = (0..outputs * (inputs / QK_K) * block_bytes)
            .map(|_| next() as u8)
            .collect();
        for block in data.chunks_exact_mut(block_bytes) {
            for &offset in scale_offsets {
                // f16 exponent 0x08..0x0B: magnitudes around 1e-4 to 1e-3.
                let bits = 0x2000_u16 | (next() as u16 & 0x0fff);
                block[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        data
    }

    fn random_inputs(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn threaded_k_quant_linear_matches_serial_bit_for_bit() {
        use crate::{CpuKernelBackend, CpuKernelMode, KernelBackend};
        // (rows, inputs, outputs): one decode row split by output columns, a
        // prefill block split by rows, and an uneven column split.
        let shapes = [(1, 2560, 10240), (64, 512, 40), (3, 1024, 1031)];
        for kind in [
            GgmlKQuantKind::Q4K,
            GgmlKQuantKind::Q5K,
            GgmlKQuantKind::Q6K,
        ] {
            for (rows, inputs, outputs) in shapes {
                let data = random_k_quant(kind, outputs, inputs, 11);
                let x = random_inputs(rows * inputs, 12);
                let matrix = GgmlKQuantMatrixRef {
                    input_features: inputs,
                    output_features: outputs,
                    kind,
                    data: &data,
                };
                let mut serial = vec![0.0_f32; rows * outputs];
                CpuKernelBackend::scalar()
                    .linear_q8_k_k_quant(&x, rows, matrix, &mut serial)
                    .expect("serial K-quant linear");
                for threads in [2, 7, 16] {
                    let backend =
                        CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Scalar, threads)
                            .expect("threaded backend");
                    assert!(backend.cpu_thread_pool().is_some());
                    let mut via_backend = vec![f32::NAN; rows * outputs];
                    backend
                        .linear_q8_k_k_quant(&x, rows, matrix, &mut via_backend)
                        .expect("threaded K-quant linear");
                    let mut via_pool = vec![f32::NAN; rows * outputs];
                    crate::linear_q8_k_k_quant_backend(
                        backend.cpu_thread_pool(),
                        &x,
                        rows,
                        matrix,
                        &mut via_pool,
                    )
                    .expect("pool K-quant linear");
                    for (label, threaded) in [("backend", &via_backend), ("pool", &via_pool)] {
                        let differing = serial
                            .iter()
                            .zip(threaded)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                        assert_eq!(
                            differing, 0,
                            "{kind:?} {rows}x{inputs}->{outputs} on {threads} threads \
                             ({label}): {differing} outputs differ from serial"
                        );
                    }
                }
            }
        }
    }

    fn single_output_matrix(data: &[u8], kind: GgmlKQuantKind) -> GgmlKQuantMatrixRef<'_> {
        GgmlKQuantMatrixRef {
            input_features: QK_K,
            output_features: 1,
            kind,
            data,
        }
    }

    #[test]
    fn q4_k_q8_k_projection_matches_hand_checked_single_weight() {
        let weight = q4_single_weight_block();
        let mut x = vec![0.0_f32; QK_K * 2];
        x[0] = 1.0;
        x[QK_K] = 2.0;
        let mut out = vec![0.0_f32; 2];

        linear_q8_k_k_quant(
            &x,
            2,
            single_output_matrix(&weight, GgmlKQuantKind::Q4K),
            &mut out,
        )
        .expect("Q4_K x Q8_K projection must succeed");

        assert_eq!(out, vec![1.0, 2.0]);
    }

    #[test]
    fn q4_k_q8_k_projection_applies_min_term() {
        let weight = q4_single_min_block();
        let mut x = vec![0.0_f32; QK_K];
        x[0] = 1.0;
        let mut out = vec![0.0_f32; 1];

        linear_q8_k_k_quant(
            &x,
            1,
            single_output_matrix(&weight, GgmlKQuantKind::Q4K),
            &mut out,
        )
        .expect("Q4_K min term projection must succeed");

        assert_eq!(out, vec![-1.0]);
    }

    #[test]
    fn q4_k_q8_k_projection_matches_pinned_llama_cpp_avx2_reduction_order() {
        const BLOCKS: usize = 8;
        let mut state = 0xa341_316c_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let mut weight = vec![0_u8; BLOCKS * Q4_K_BLOCK_BYTES];
        for block in 0..BLOCKS {
            let start = block * Q4_K_BLOCK_BYTES;
            let d = 0x2400_u16 + (next() % 0x1400) as u16;
            let dmin = 0x2400_u16 + (next() % 0x1400) as u16;
            weight[start..start + 2].copy_from_slice(&d.to_le_bytes());
            weight[start + 2..start + 4].copy_from_slice(&dmin.to_le_bytes());
            for byte in &mut weight[start + 4..start + Q4_K_BLOCK_BYTES] {
                *byte = (next() >> 24) as u8;
            }
        }
        let input = (0..BLOCKS * QK_K)
            .map(|_| {
                let numerator = (next() % 20_001) as i32 - 10_000;
                let denominator = next() % 997 + 3;
                numerator as f32 / denominator as f32
            })
            .collect::<Vec<_>>();
        let mut out = [0.0_f32; 1];

        linear_q8_k_k_quant(
            &input,
            1,
            GgmlKQuantMatrixRef {
                input_features: BLOCKS * QK_K,
                output_features: 1,
                kind: GgmlKQuantKind::Q4K,
                data: &weight,
            },
            &mut out,
        )
        .expect("pinned eight-block Q4_K x Q8_K tripwire must project");

        // llama.cpp 856c3adac, x86 AVX2/FMA ggml_vec_dot_q4_K_q8_K.
        assert_eq!(out[0].to_bits(), 0x47d5_bab8);
    }

    #[test]
    fn q6_k_q8_k_projection_matches_hand_checked_single_weight() {
        let weight = q6_single_weight_block();
        let mut x = vec![0.0_f32; QK_K * 2];
        x[0] = 1.0;
        x[QK_K] = 2.0;
        let mut out = vec![0.0_f32; 2];

        linear_q8_k_k_quant(
            &x,
            2,
            single_output_matrix(&weight, GgmlKQuantKind::Q6K),
            &mut out,
        )
        .expect("Q6_K x Q8_K projection must succeed");

        assert_eq!(out, vec![1.0, 2.0]);
    }

    #[test]
    fn q6_k_q8_k_projection_matches_pinned_llama_cpp_avx2_reduction_order() {
        const BLOCKS: usize = 8;
        let mut state = 0x517c_c1b7_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let mut weight = vec![0_u8; BLOCKS * Q6_K_BLOCK_BYTES];
        for block in 0..BLOCKS {
            let start = block * Q6_K_BLOCK_BYTES;
            for byte in &mut weight[start..start + Q6_K_BLOCK_BYTES] {
                *byte = (next() >> 24) as u8;
            }
            let d = 0x2400_u16 + (next() % 0x1400) as u16;
            weight[start + 208..start + 210].copy_from_slice(&d.to_le_bytes());
        }
        let input = (0..BLOCKS * QK_K)
            .map(|_| {
                let numerator = (next() % 20_001) as i32 - 10_000;
                let denominator = next() % 997 + 3;
                numerator as f32 / denominator as f32
            })
            .collect::<Vec<_>>();
        let mut out = [0.0_f32; 1];

        linear_q8_k_k_quant(
            &input,
            1,
            GgmlKQuantMatrixRef {
                input_features: BLOCKS * QK_K,
                output_features: 1,
                kind: GgmlKQuantKind::Q6K,
                data: &weight,
            },
            &mut out,
        )
        .expect("pinned eight-block Q6_K x Q8_K tripwire must project");

        // llama.cpp 856c3adac, x86 AVX2/FMA ggml_vec_dot_q6_K_q8_K.
        assert_eq!(out[0].to_bits(), 0xc91b_7a91);
    }

    #[test]
    fn q5_k_q8_k_projection_matches_hand_checked_single_weight() {
        let weight = q5_single_weight_block();
        let mut x = vec![0.0_f32; QK_K * 2];
        x[0] = 1.0;
        x[QK_K] = 2.0;
        let mut out = vec![0.0_f32; 2];

        linear_q8_k_k_quant(
            &x,
            2,
            single_output_matrix(&weight, GgmlKQuantKind::Q5K),
            &mut out,
        )
        .expect("Q5_K x Q8_K projection must succeed");

        assert_eq!(out, vec![1.0, 2.0]);
    }

    #[test]
    fn q5_k_q8_k_projection_applies_min_term() {
        let weight = q5_single_min_block();
        let mut x = vec![0.0_f32; QK_K];
        x[0] = 1.0;
        let mut out = vec![0.0_f32; 1];

        linear_q8_k_k_quant(
            &x,
            1,
            single_output_matrix(&weight, GgmlKQuantKind::Q5K),
            &mut out,
        )
        .expect("Q5_K min term projection must succeed");

        assert_eq!(out, vec![-1.0]);
    }

    #[test]
    fn q5_k_q8_k_projection_matches_pinned_llama_cpp_avx2_reduction_order() {
        const BLOCKS: usize = 8;
        let mut state = 0x9e37_79b9_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let mut weight = vec![0_u8; BLOCKS * Q5_K_BLOCK_BYTES];
        for block in 0..BLOCKS {
            let start = block * Q5_K_BLOCK_BYTES;
            let d = 0x2400_u16 + (next() % 0x1400) as u16;
            let dmin = 0x2400_u16 + (next() % 0x1400) as u16;
            weight[start..start + 2].copy_from_slice(&d.to_le_bytes());
            weight[start + 2..start + 4].copy_from_slice(&dmin.to_le_bytes());
            for byte in &mut weight[start + 4..start + Q5_K_BLOCK_BYTES] {
                *byte = (next() >> 24) as u8;
            }
        }
        let input = (0..BLOCKS * QK_K)
            .map(|_| {
                let numerator = (next() % 20_001) as i32 - 10_000;
                let denominator = next() % 997 + 3;
                numerator as f32 / denominator as f32
            })
            .collect::<Vec<_>>();
        let mut out = [0.0_f32; 1];

        linear_q8_k_k_quant(
            &input,
            1,
            GgmlKQuantMatrixRef {
                input_features: BLOCKS * QK_K,
                output_features: 1,
                kind: GgmlKQuantKind::Q5K,
                data: &weight,
            },
            &mut out,
        )
        .expect("pinned eight-block Q5_K x Q8_K tripwire must project");

        // llama.cpp 856c3adac, x86 AVX2/FMA ggml_vec_dot_q5_K_q8_K.
        assert_eq!(out[0].to_bits(), 0x48f1_f1cd);
    }

    #[test]
    fn q6_k_q8_k_projection_rejects_bad_weight_byte_length() {
        let weight = vec![0_u8; Q6_K_BLOCK_BYTES - 1];
        let x = vec![0.0_f32; QK_K];
        let mut out = vec![0.0_f32; 1];

        let err = linear_q8_k_k_quant(
            &x,
            1,
            single_output_matrix(&weight, GgmlKQuantKind::Q6K),
            &mut out,
        )
        .expect_err("bad Q6_K byte length must fail");

        match err {
            OcelotlError::Kernel(kernel) => assert!(kernel.message.contains("raw weight bytes")),
            other => panic!("expected KernelError for bad Q6_K bytes, got {other:?}"),
        }
    }

    #[test]
    fn q6_k_q8_k_projection_rejects_unaligned_input_width() {
        let weight = q6_single_weight_block();
        let matrix = GgmlKQuantMatrixRef {
            input_features: QK_K - 1,
            output_features: 1,
            kind: GgmlKQuantKind::Q6K,
            data: &weight,
        };
        let x = vec![0.0_f32; QK_K - 1];
        let mut out = vec![0.0_f32; 1];

        let err = linear_q8_k_k_quant(&x, 1, matrix, &mut out)
            .expect_err("unaligned input width must fail");

        match err {
            OcelotlError::Kernel(kernel) => assert!(kernel.message.contains("block size")),
            other => panic!("expected KernelError for bad input width, got {other:?}"),
        }
    }

    #[test]
    fn q4_k_q8_k_projection_rejects_bad_weight_byte_length() {
        let q4_weight = vec![0_u8; Q4_K_BLOCK_BYTES - 1];
        let x = vec![0.0_f32; QK_K];
        let mut out = vec![0.0_f32; 1];

        let err = linear_q8_k_k_quant(
            &x,
            1,
            single_output_matrix(&q4_weight, GgmlKQuantKind::Q4K),
            &mut out,
        )
        .expect_err("bad Q4_K byte length must fail");

        match err {
            OcelotlError::Kernel(kernel) => assert!(kernel.message.contains("raw weight bytes")),
            other => panic!("expected KernelError for bad Q4_K bytes, got {other:?}"),
        }
    }
}
