//! `linear_out_by_in` with ggml `block_q8_0` weights and f32 activations.
//!
//! Each weight row is `in_features / 32` blocks of an f16 scale `d` followed by
//! 32 int8 values; a weight is `d * q`. Activations stay f32: the int8 values
//! are widened in registers, so the win is weight bytes (34 per 32 weights
//! against 128 for f32), which is what bounds a short-row GEMM and a GEMV.
//!
//! # Numerical contract
//!
//! The reference is "dequantize to f32, then the f32 linear". This kernel sums
//! `x * q` inside each block and applies `d` once per block, which rounds
//! differently from multiplying every weight by `d` first, so it is not
//! bit-identical to that reference. It is pinned within `1e-5` of the output
//! scale (see the tests), the same bound the AVX2 f32 linear holds against
//! Scalar. Threaded and serial runs of one mode are bit-identical.

use ocelotl_core::Result;

use crate::{checked_len_product, kernel_err};

/// Values per `block_q8_0`.
pub const QK8_0: usize = 32;
/// Bytes per `block_q8_0`: f16 scale + 32 int8.
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// A `[output_features][input_features]` weight matrix in raw GGUF
/// `block_q8_0` bytes, output-row order (the `linear_out_by_in` layout).
#[derive(Debug, Clone, Copy)]
pub struct Q8_0MatrixRef<'a> {
    pub input_features: usize,
    pub output_features: usize,
    pub data: &'a [u8],
}

impl Q8_0MatrixRef<'_> {
    /// Bytes per output row.
    pub fn row_bytes(&self) -> usize {
        self.input_features / QK8_0 * Q8_0_BLOCK_BYTES
    }

    /// The same matrix restricted to output rows `start..start + count`.
    pub(crate) fn rows(&self, start: usize, count: usize) -> Q8_0MatrixRef<'_> {
        let rb = self.row_bytes();
        Q8_0MatrixRef {
            input_features: self.input_features,
            output_features: count,
            data: &self.data[start * rb..(start + count) * rb],
        }
    }
}

/// Raw `block_q8_0` bytes as f32 values.
pub fn dequantize_rows(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(Q8_0_BLOCK_BYTES)
        .flat_map(|block| {
            let scale = block_scale(block);
            block[2..].iter().map(move |q| f32::from(*q as i8) * scale)
        })
        .collect()
}

/// Shape check shared by every mode.
pub(crate) fn validate_linear_q8_0(
    x: &[f32],
    rows: usize,
    matrix: Q8_0MatrixRef<'_>,
    bias: Option<&[f32]>,
    out: &[f32],
) -> Result<()> {
    let (inp, outp) = (matrix.input_features, matrix.output_features);
    if inp == 0 || outp == 0 {
        return Err(kernel_err("linear_q8_0 dimensions must be non-zero"));
    }
    if inp % QK8_0 != 0 {
        return Err(kernel_err(format!(
            "linear_q8_0 input_features {inp} is not divisible by the Q8_0 block size {QK8_0}"
        )));
    }
    let x_expected = checked_len_product("linear_q8_0", "x", &[rows, inp])?;
    let out_expected = checked_len_product("linear_q8_0", "out", &[rows, outp])?;
    let data_expected = checked_len_product("linear_q8_0", "data", &[outp, matrix.row_bytes()])?;
    if x.len() != x_expected {
        return Err(kernel_err(format!(
            "linear_q8_0 x.len()={} does not match rows*input_features={x_expected}",
            x.len()
        )));
    }
    if out.len() != out_expected {
        return Err(kernel_err(format!(
            "linear_q8_0 out.len()={} does not match rows*output_features={out_expected}",
            out.len()
        )));
    }
    if matrix.data.len() != data_expected {
        return Err(kernel_err(format!(
            "linear_q8_0 raw weight bytes {} do not match output_features*row_bytes={data_expected}",
            matrix.data.len()
        )));
    }
    if let Some(b) = bias {
        if b.len() != outp {
            return Err(kernel_err(format!(
                "linear_q8_0 bias.len()={} does not match output_features={outp}",
                b.len()
            )));
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn block_scale(block: &[u8]) -> f32 {
    half::f16::from_le_bytes([block[0], block[1]]).to_f32()
}

/// Scalar compute body, no validation. One output at a time: sum `x * q` per
/// block in f32, then scale by the block's `d`.
pub(crate) fn linear_q8_0_compute(
    x: &[f32],
    rows: usize,
    matrix: Q8_0MatrixRef<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let (inp, outp, rb) = (
        matrix.input_features,
        matrix.output_features,
        matrix.row_bytes(),
    );
    for r in 0..rows {
        let xr = &x[r * inp..(r + 1) * inp];
        for o in 0..outp {
            let w = &matrix.data[o * rb..(o + 1) * rb];
            let mut acc = bias.map_or(0.0, |b| b[o]);
            for (block, xb) in w.chunks_exact(Q8_0_BLOCK_BYTES).zip(xr.chunks_exact(QK8_0)) {
                let mut sum = 0.0_f32;
                for (q, xv) in block[2..].iter().zip(xb.iter()) {
                    sum += *xv * f32::from(*q as i8);
                }
                acc += block_scale(block) * sum;
            }
            out[r * outp + o] = acc;
        }
    }
}

/// How activations meet Q8_0 weights. Chosen by each caller; there is no
/// default and no global setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q8_0Activations {
    /// f32 activations against widened int8 weights, summed in f32 per block
    /// (the path Parakeet is validated on).
    F32,
    /// Activations quantized to Q8_0 and integer dot products, as llama.cpp's
    /// x86 CPU backend computes Q8_0 matrix products: ggml's
    /// `quantize_row_q8_0` and `ggml_vec_dot_q8_0_q8_0` (AVX2 order), pinned
    /// bit for bit to the b11606 release. The release's `ggml_mul_mat` runs
    /// llamafile's `tinyBLAS_Q0_AVX` for this product instead, with the same
    /// bits (`tools/ggml-pin`).
    QuantizedQ8_0,
}

/// One row of activations as ggml `block_q8_0` bytes: per 32 values, the f16
/// scale `d = amax / 127` then 32 int8 quants of `x * 127 / amax` rounded half
/// to even (x86 `_mm256_round_ps(_MM_ROUND_NEAREST)`), saturated to int8.
pub fn quantize_activations_q8_0(x: &[f32]) -> Vec<u8> {
    debug_assert_eq!(x.len() % QK8_0, 0);
    let mut out = Vec::with_capacity(x.len() / QK8_0 * Q8_0_BLOCK_BYTES);
    for block in x.chunks_exact(QK8_0) {
        let amax = block.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
        out.extend(
            block
                .iter()
                .map(|v| ((v * id).round_ties_even().clamp(-128.0, 127.0) as i8) as u8),
        );
    }
    out
}

/// ggml `ggml_vec_dot_q8_0_q8_0` in its x86 AVX2 order: per block, eight
/// lanes each sum four int8 products exactly; each lane accumulates
/// `fma(d_weight * d_activation, lane_sum, acc)` across blocks; the eight
/// lanes are then summed in `hsum_float_8` order.
fn vec_dot_q8_0_q8_0(weights: &[u8], activations: &[u8]) -> f32 {
    let mut acc = [0.0_f32; 8];
    for (w, a) in weights
        .chunks_exact(Q8_0_BLOCK_BYTES)
        .zip(activations.chunks_exact(Q8_0_BLOCK_BYTES))
    {
        let d = block_scale(w) * block_scale(a);
        for (lane, acc) in acc.iter_mut().enumerate() {
            let isum: i32 = (0..4)
                .map(|j| {
                    let k = 2 + lane * 4 + j;
                    i32::from(w[k] as i8) * i32::from(a[k] as i8)
                })
                .sum();
            *acc = d.mul_add(isum as f32, *acc);
        }
    }
    crate::k_quant::hsum_float_8_avx(acc)
}

/// [`Q8_0Activations::QuantizedQ8_0`] compute body, no validation.
pub(crate) fn linear_q8_0_quantized_compute(
    x: &[f32],
    rows: usize,
    matrix: Q8_0MatrixRef<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let (inp, outp, rb) = (
        matrix.input_features,
        matrix.output_features,
        matrix.row_bytes(),
    );
    for r in 0..rows {
        let activations = quantize_activations_q8_0(&x[r * inp..(r + 1) * inp]);
        for o in 0..outp {
            let dot = vec_dot_q8_0_q8_0(&matrix.data[o * rb..(o + 1) * rb], &activations);
            out[r * outp + o] = dot + bias.map_or(0.0, |b| b[o]);
        }
    }
}

/// The matrix as f32 `[output_features][input_features]`: every weight is `d * q`.
pub fn dequantize(matrix: Q8_0MatrixRef<'_>) -> Vec<f32> {
    let mut w = vec![0.0_f32; matrix.output_features * matrix.input_features];
    dequantize_into(matrix, &mut w);
    w
}

/// [`dequantize`] into a caller-owned buffer of `output_features * input_features`.
pub fn dequantize_into(matrix: Q8_0MatrixRef<'_>, out: &mut [f32]) {
    for (block, dst) in matrix
        .data
        .chunks_exact(Q8_0_BLOCK_BYTES)
        .zip(out.chunks_exact_mut(QK8_0))
    {
        let d = block_scale(block);
        for (o, &q) in dst.iter_mut().zip(&block[2..]) {
            *o = d * f32::from(q as i8);
        }
    }
}

/// Single-threaded scalar `linear_q8_0`: the reference every faster path is
/// checked against.
pub fn linear_q8_0(
    x: &[f32],
    rows: usize,
    matrix: Q8_0MatrixRef<'_>,
    activations: Q8_0Activations,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> Result<()> {
    validate_linear_q8_0(x, rows, matrix, bias, out)?;
    match activations {
        Q8_0Activations::F32 => linear_q8_0_compute(x, rows, matrix, bias, out),
        Q8_0Activations::QuantizedQ8_0 => linear_q8_0_quantized_compute(x, rows, matrix, bias, out),
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{CpuKernelBackend, CpuKernelMode, KernelBackend, LinearSplit, linear_split};

    fn values(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    /// Pinned to the official llama.cpp b11606 CPU release: its own
    /// quantize_row_q8_0 and ggml_vec_dot_q8_0_q8_0, run from the release DLL
    /// (`fixtures/kernels/q8_0_x_q8_0_ggml_b11606.json`). Bit for bit, with
    /// an all-zero block and exact rounding ties in the inputs.
    #[test]
    fn quantized_q8_0_activations_match_ggml_bit_for_bit() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/kernels/q8_0_x_q8_0_ggml_b11606.json");
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json");
        let n_in = fixture["input_features"].as_u64().unwrap() as usize;
        let n_out = fixture["output_features"].as_u64().unwrap() as usize;
        let rows = fixture["activation_rows"].as_u64().unwrap() as usize;
        let hex = |s: &str| -> Vec<u8> {
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
                .collect()
        };
        let weights = hex(fixture["weights_hex"].as_str().unwrap());
        let x: Vec<f32> = fixture["activations_f32_bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| f32::from_bits(b.as_u64().unwrap() as u32))
            .collect();
        assert_eq!(x.len(), rows * n_in);

        for (row, want) in fixture["expected_quantized_activations_hex"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let got = quantize_activations_q8_0(&x[row * n_in..(row + 1) * n_in]);
            assert_eq!(
                got,
                hex(want.as_str().unwrap()),
                "row {row}: quantized activation blocks differ from ggml's"
            );
        }

        let matrix = Q8_0MatrixRef {
            input_features: n_in,
            output_features: n_out,
            data: &weights,
        };
        let mut out = vec![f32::NAN; rows * n_out];
        linear_q8_0(
            &x,
            rows,
            matrix,
            Q8_0Activations::QuantizedQ8_0,
            None,
            &mut out,
        )
        .expect("quantized Q8_0 linear");
        let want: Vec<u32> = fixture["expected_outputs_f32_bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b.as_u64().unwrap() as u32)
            .collect();
        let got: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, want, "Q8_0 x Q8_0 outputs differ from ggml's bits");
    }

    /// A random Q8_0 matrix and its exact f32 dequantization (`d * q`).
    pub(crate) fn random_q8_0(out_f: usize, in_f: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
        let mut data = Vec::with_capacity(out_f * in_f / QK8_0 * Q8_0_BLOCK_BYTES);
        let mut deq = Vec::with_capacity(out_f * in_f);
        let scales = values(out_f * in_f / QK8_0, seed);
        let qs = values(out_f * in_f, seed + 1);
        for (b, s) in scales.iter().enumerate() {
            let d = half::f16::from_f32(0.01 + s.abs() * 0.05);
            data.extend(d.to_le_bytes());
            for j in 0..QK8_0 {
                let q = (qs[b * QK8_0 + j] * 254.0).round().clamp(-127.0, 127.0) as i8;
                data.push(q as u8);
                deq.push(d.to_f32() * f32::from(q));
            }
        }
        (data, deq)
    }

    fn max_rel(want: &[f32], got: &[f32]) -> f32 {
        let scale = want.iter().fold(0.0_f32, |m, v| m.max(v.abs())).max(1e-6);
        want.iter()
            .zip(got)
            .map(|(a, b)| (a - b).abs() / scale)
            .fold(0.0, f32::max)
    }

    #[test]
    fn scalar_q8_0_matches_the_dequantized_f32_linear() {
        let (rows, inp, outp) = (5, 256, 37);
        let x = values(rows * inp, 9);
        let bias = values(outp, 10);
        let (data, deq) = random_q8_0(outp, inp, 11);
        let m = Q8_0MatrixRef {
            input_features: inp,
            output_features: outp,
            data: &data,
        };
        let mut got = vec![0.0; rows * outp];
        linear_q8_0(&x, rows, m, Q8_0Activations::F32, Some(&bias), &mut got).expect("q8_0");
        let mut want = vec![0.0; rows * outp];
        CpuKernelBackend::scalar()
            .linear_out_by_in(&x, rows, inp, &deq, outp, Some(&bias), &mut want)
            .expect("f32");
        let rel = max_rel(&want, &got);
        assert!(
            rel <= 1e-5,
            "scalar Q8_0 deviates {rel:.3e} from dequantized f32"
        );
        assert!(want.iter().any(|v| v.abs() > 0.1), "degenerate fixture");
    }

    #[test]
    fn linear_q8_0_rejects_bad_shapes() {
        let (data, _) = random_q8_0(2, 64, 1);
        let m = Q8_0MatrixRef {
            input_features: 64,
            output_features: 2,
            data: &data,
        };
        let mut out = vec![0.0; 2];
        assert!(linear_q8_0(&[0.0; 64], 1, m, Q8_0Activations::F32, None, &mut out).is_ok());
        let bad_in = Q8_0MatrixRef {
            input_features: 48,
            output_features: 2,
            data: &data,
        };
        assert!(linear_q8_0(&[0.0; 48], 1, bad_in, Q8_0Activations::F32, None, &mut out).is_err());
        let short = Q8_0MatrixRef {
            input_features: 64,
            output_features: 2,
            data: &data[..60],
        };
        assert!(linear_q8_0(&[0.0; 64], 1, short, Q8_0Activations::F32, None, &mut out).is_err());
        assert!(
            linear_q8_0(
                &[0.0; 64],
                1,
                m,
                Q8_0Activations::F32,
                Some(&[0.0; 3]),
                &mut out
            )
            .is_err()
        );
    }

    fn run(mode: CpuKernelMode, threads: usize, rows: usize, inp: usize, outp: usize) -> Vec<f32> {
        run_with(mode, threads, rows, inp, outp, Q8_0Activations::F32)
    }

    fn run_with(
        mode: CpuKernelMode,
        threads: usize,
        rows: usize,
        inp: usize,
        outp: usize,
        activations: Q8_0Activations,
    ) -> Vec<f32> {
        let x = values(rows * inp, 21);
        let bias = values(outp, 22);
        let (data, _) = random_q8_0(outp, inp, 23);
        let m = Q8_0MatrixRef {
            input_features: inp,
            output_features: outp,
            data: &data,
        };
        let backend = if threads > 1 {
            CpuKernelBackend::with_mode_and_threads(mode, threads).expect("threaded")
        } else {
            CpuKernelBackend::with_mode_checked(mode).expect("serial")
        };
        let mut out = vec![0.0; rows * outp];
        backend
            .linear_q8_0(&x, rows, m, activations, Some(&bias), &mut out)
            .expect("q8_0");
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_q8_0_matches_scalar_within_contract() {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
            return;
        }
        for (rows, inp, outp) in [(1, 640, 8198), (7, 1024, 1031), (188, 1024, 64)] {
            let want = run(CpuKernelMode::Scalar, 1, rows, inp, outp);
            let got = run(CpuKernelMode::Avx2, 1, rows, inp, outp);
            let rel = max_rel(&want, &got);
            assert!(
                rel <= 1e-5,
                "AVX2 Q8_0 {rows}x{inp}->{outp} deviates {rel:.3e} from scalar"
            );
        }
    }

    #[test]
    fn many_row_q8_0_is_exactly_dequantize_then_the_f32_linear() {
        // From Q8_0_DEQUANTIZE_MIN_ROWS rows the backend dequantizes each block
        // and runs its own f32 kernel, so the result must equal that pipeline bit
        // for bit, not merely within the contract.
        let mut modes = vec![CpuKernelMode::Scalar];
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            modes.push(CpuKernelMode::Avx2);
        }
        let (rows, inp, outp) = (16, 1024, 260);
        let x = values(rows * inp, 31);
        let bias = values(outp, 32);
        let (data, _) = random_q8_0(outp, inp, 33);
        let m = Q8_0MatrixRef {
            input_features: inp,
            output_features: outp,
            data: &data,
        };
        let deq = dequantize(m);
        for mode in modes {
            let k = CpuKernelBackend::with_mode_checked(mode).expect("backend");
            let mut got = vec![0.0; rows * outp];
            k.linear_q8_0(&x, rows, m, Q8_0Activations::F32, Some(&bias), &mut got)
                .expect("q8_0");
            let mut want = vec![0.0; rows * outp];
            k.linear_out_by_in(&x, rows, inp, &deq, outp, Some(&bias), &mut want)
                .expect("f32");
            assert_eq!(
                got, want,
                "{mode:?}: dequantize path is not the f32 linear on dequantized weights"
            );
        }
    }
    #[test]
    fn threaded_q8_0_is_bit_identical_to_serial() {
        let mut modes = vec![CpuKernelMode::Scalar];
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            modes.push(CpuKernelMode::Avx2);
        }
        for mode in modes {
            for (rows, inp, outp, split) in [
                (1, 640, 8198, LinearSplit::Columns),
                (8, 1024, 1031, LinearSplit::Columns),
                (600, 1024, 64, LinearSplit::Rows),
            ] {
                assert_eq!(linear_split(rows, inp, outp), split, "{rows}x{inp}->{outp}");
                assert_eq!(
                    run(mode, 1, rows, inp, outp),
                    run(mode, 4, rows, inp, outp),
                    "{mode:?} {rows}x{inp}->{outp} via {split:?} drifted from serial"
                );
            }
        }
    }

    #[test]
    fn threaded_quantized_q8_0_is_bit_identical_to_the_scalar_reference() {
        for (rows, inp, outp, split) in [
            (1, 640, 8198, LinearSplit::Columns),
            (8, 1024, 1031, LinearSplit::Columns),
            (600, 1024, 64, LinearSplit::Rows),
        ] {
            assert_eq!(linear_split(rows, inp, outp), split, "{rows}x{inp}->{outp}");
            let x = values(rows * inp, 21);
            let bias = values(outp, 22);
            let (data, _) = random_q8_0(outp, inp, 23);
            let m = Q8_0MatrixRef {
                input_features: inp,
                output_features: outp,
                data: &data,
            };
            let mut reference = vec![0.0; rows * outp];
            linear_q8_0(
                &x,
                rows,
                m,
                Q8_0Activations::QuantizedQ8_0,
                Some(&bias),
                &mut reference,
            )
            .expect("reference");
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            for threads in [1, 4] {
                let got = run_with(
                    CpuKernelMode::Scalar,
                    threads,
                    rows,
                    inp,
                    outp,
                    Q8_0Activations::QuantizedQ8_0,
                );
                assert_eq!(
                    bits(&got),
                    bits(&reference),
                    "{threads} threads, {rows}x{inp}->{outp} via {split:?}: quantized Q8_0 drifted"
                );
            }
        }
    }
}
