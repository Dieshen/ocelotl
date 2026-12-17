//! `linear_out_by_in` with BF16 weights, as ggml's x86 CPU backend computes it.
//!
//! The weights are raw BF16 bits in output-row order (the GGUF layout). With
//! [`Bf16Activations::RoundedBf16`] the activations are first rounded to BF16
//! (ggml's `GGML_FP32_TO_BF16`: round to nearest even, NaN forced quiet), and
//! each output is reduced in the order the llama.cpp b11606 CPU release uses
//! on an AVX2 machine without AVX-512, which depends on the product's shape:
//!
//! | ggml path | when | per-output reduction |
//! |---|---|---|
//! | llamafile `tinyBLAS<8>` | `rows >= 2` and `output_features % 4 == 0` | 8 f32 lanes, lane `k % 8` (a last partial vector zero-filled), then `hsum_float_8` |
//! | `ggml_vec_dot_bf16` | otherwise | 4 x 8 lanes over 32-wide steps, `(c1+c3)+(c2+c4)`, `hsum_float_8`, then a double-precision tail |
//!
//! A BF16 x BF16 product is exact in f32 (8-bit significands), so ggml's fused
//! multiply-adds equal a multiply then an add. The path is chosen from the
//! whole product's shape before any threading split, as ggml does.
//! `fixtures/kernels/bf16_x_bf16_ggml_b11606.json` pins both paths bit for bit
//! to the release (`tools/ggml-pin`).
//!
//! [`Bf16Activations::F32`] keeps the activations f32 and accumulates in f64:
//! the exact product rounded once, the reference the rounded mode is bounded
//! against.

use ocelotl_core::Result;

use crate::{checked_len_product, kernel_err};

/// A `[output_features][input_features]` weight matrix of raw BF16 bits.
#[derive(Debug, Clone, Copy)]
pub struct Bf16MatrixRef<'a> {
    pub input_features: usize,
    pub output_features: usize,
    pub data: &'a [u16],
}

impl Bf16MatrixRef<'_> {
    /// The same matrix restricted to output rows `start..start + count`.
    pub(crate) fn rows(&self, start: usize, count: usize) -> Bf16MatrixRef<'_> {
        let inp = self.input_features;
        Bf16MatrixRef {
            input_features: inp,
            output_features: count,
            data: &self.data[start * inp..(start + count) * inp],
        }
    }
}

/// How activations meet BF16 weights. Chosen by each caller; there is no
/// default and no global setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bf16Activations {
    /// f32 activations, f64 accumulation: the exact product rounded once.
    F32,
    /// Activations rounded to BF16 and reduced as llama.cpp's x86 CPU backend
    /// does (see the module docs).
    RoundedBf16,
}

/// ggml's per-output reduction order for a whole product (module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bf16GgmlPath {
    TinyBlas,
    VecDot,
}

impl Bf16GgmlPath {
    pub(crate) fn for_shape(rows: usize, output_features: usize) -> Self {
        if rows >= 2 && output_features % 4 == 0 {
            Self::TinyBlas
        } else {
            Self::VecDot
        }
    }
}

/// ggml `GGML_FP32_TO_BF16`.
pub fn round_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if u & 0x7fff_ffff > 0x7f80_0000 {
        return ((u >> 16) | 64) as u16;
    }
    ((u + (0x7fff + ((u >> 16) & 1))) >> 16) as u16
}

fn widen(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

pub(crate) fn validate_linear_bf16(
    x: &[f32],
    rows: usize,
    matrix: Bf16MatrixRef<'_>,
    activations: Bf16Activations,
    out: &[f32],
) -> Result<()> {
    let (inp, outp) = (matrix.input_features, matrix.output_features);
    if inp == 0 || outp == 0 {
        return Err(kernel_err("linear_bf16 dimensions must be non-zero"));
    }
    let x_expected = checked_len_product("linear_bf16", "x", &[rows, inp])?;
    let out_expected = checked_len_product("linear_bf16", "out", &[rows, outp])?;
    let data_expected = checked_len_product("linear_bf16", "data", &[outp, inp])?;
    if x.len() != x_expected {
        return Err(kernel_err(format!(
            "linear_bf16 x.len()={} does not match rows*input_features={x_expected}",
            x.len()
        )));
    }
    if out.len() != out_expected {
        return Err(kernel_err(format!(
            "linear_bf16 out.len()={} does not match rows*output_features={out_expected}",
            out.len()
        )));
    }
    if matrix.data.len() != data_expected {
        return Err(kernel_err(format!(
            "linear_bf16 weights {} do not match output_features*input_features={data_expected}",
            matrix.data.len()
        )));
    }
    Ok(())
}

/// ggml's llamafile `tinyBLAS<8>` reduction of one output. A last partial
/// vector is loaded zero-filled, so its unused lanes still add `0 * 0`.
fn dot_tinyblas(w: &[u16], x: &[u16]) -> f32 {
    let mut acc = [0.0_f32; 8];
    let full = w.len() - w.len() % 8;
    for (wv, xv) in w[..full].chunks_exact(8).zip(x[..full].chunks_exact(8)) {
        for ((a, w8), x8) in acc.iter_mut().zip(wv).zip(xv) {
            *a += widen(*w8) * widen(*x8);
        }
    }
    if full < w.len() {
        for (lane, a) in acc.iter_mut().enumerate() {
            let k = full + lane;
            *a += if k < w.len() {
                widen(w[k]) * widen(x[k])
            } else {
                0.0
            };
        }
    }
    crate::k_quant::hsum_float_8_avx(acc)
}

/// `ggml_vec_dot_bf16`'s AVX2 reduction of one output.
fn dot_vec_dot(w: &[u16], x: &[u16]) -> f32 {
    let n = w.len();
    let main = n - n % 32;
    let mut c = [[0.0_f32; 8]; 4];
    for (wv, xv) in w[..main].chunks_exact(32).zip(x[..main].chunks_exact(32)) {
        for ((acc, wp), xp) in c.iter_mut().zip(wv.chunks_exact(8)).zip(xv.chunks_exact(8)) {
            for ((a, w8), x8) in acc.iter_mut().zip(wp).zip(xp) {
                *a += widen(*w8) * widen(*x8);
            }
        }
    }
    let mut c1 = [0.0_f32; 8];
    for lane in 0..8 {
        c1[lane] = (c[0][lane] + c[2][lane]) + (c[1][lane] + c[3][lane]);
    }
    let mut sum = f64::from(crate::k_quant::hsum_float_8_avx(c1));
    for k in main..n {
        sum += f64::from(widen(w[k]) * widen(x[k]));
    }
    sum as f32
}

/// The compute body, no validation. `path` is chosen from the whole product
/// (`Bf16GgmlPath::for_shape`), never from a threading slice of it.
pub(crate) fn linear_bf16_compute(
    x: &[f32],
    rows: usize,
    matrix: Bf16MatrixRef<'_>,
    activations: Bf16Activations,
    path: Bf16GgmlPath,
    out: &mut [f32],
) {
    let (inp, outp) = (matrix.input_features, matrix.output_features);
    match activations {
        Bf16Activations::F32 => {
            for r in 0..rows {
                let xr = &x[r * inp..(r + 1) * inp];
                for o in 0..outp {
                    let wr = &matrix.data[o * inp..(o + 1) * inp];
                    let sum: f64 = xr
                        .iter()
                        .zip(wr)
                        .map(|(a, b)| f64::from(*a) * f64::from(widen(*b)))
                        .sum();
                    out[r * outp + o] = sum as f32;
                }
            }
        }
        Bf16Activations::RoundedBf16 => {
            let dot = match path {
                Bf16GgmlPath::TinyBlas => dot_tinyblas,
                Bf16GgmlPath::VecDot => dot_vec_dot,
            };
            let mut xb = vec![0_u16; inp];
            for r in 0..rows {
                for (dst, src) in xb.iter_mut().zip(&x[r * inp..(r + 1) * inp]) {
                    *dst = round_to_bf16(*src);
                }
                for o in 0..outp {
                    out[r * outp + o] = dot(&matrix.data[o * inp..(o + 1) * inp], &xb);
                }
            }
        }
    }
}

/// `out[r][o] = sum_k x[r][k] * W[o][k]` with BF16 weights, single-threaded.
pub fn linear_bf16(
    x: &[f32],
    rows: usize,
    matrix: Bf16MatrixRef<'_>,
    activations: Bf16Activations,
    out: &mut [f32],
) -> Result<()> {
    validate_linear_bf16(x, rows, matrix, activations, out)?;
    let path = Bf16GgmlPath::for_shape(rows, matrix.output_features);
    linear_bf16_compute(x, rows, matrix, activations, path, out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Case {
        inp: usize,
        outp: usize,
        rows: usize,
        path: String,
        w: Vec<u16>,
        x: Vec<f32>,
        xb: Vec<u16>,
        want: Vec<u32>,
    }

    fn cases() -> Vec<Case> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/kernels/bf16_x_bf16_ggml_b11606.json");
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json");
        let nums = |v: &serde_json::Value| -> Vec<u64> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_u64().unwrap())
                .collect()
        };
        fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| Case {
                inp: c["input_features"].as_u64().unwrap() as usize,
                outp: c["output_features"].as_u64().unwrap() as usize,
                rows: c["rows"].as_u64().unwrap() as usize,
                path: c["ggml_path"].as_str().unwrap().to_string(),
                w: nums(&c["weights_bf16"])
                    .into_iter()
                    .map(|v| v as u16)
                    .collect(),
                x: nums(&c["activations_f32_bits"])
                    .into_iter()
                    .map(|v| f32::from_bits(v as u32))
                    .collect(),
                xb: nums(&c["expected_activations_bf16"])
                    .into_iter()
                    .map(|v| v as u16)
                    .collect(),
                want: nums(&c["expected_outputs_f32_bits"])
                    .into_iter()
                    .map(|v| v as u32)
                    .collect(),
            })
            .collect()
    }

    #[test]
    fn rounded_bf16_activations_match_ggml_bit_for_bit() {
        let cases = cases();
        assert!(
            cases.iter().any(|c| c.path == "tinyblas") && cases.iter().any(|c| c.path == "vec_dot"),
            "fixture covers both ggml paths"
        );
        for c in &cases {
            let expected_path = match c.path.as_str() {
                "tinyblas" => Bf16GgmlPath::TinyBlas,
                _ => Bf16GgmlPath::VecDot,
            };
            assert_eq!(
                Bf16GgmlPath::for_shape(c.rows, c.outp),
                expected_path,
                "{}x{}x{}",
                c.rows,
                c.outp,
                c.inp
            );
            let rounded: Vec<u16> = c.x.iter().map(|v| round_to_bf16(*v)).collect();
            assert_eq!(
                rounded, c.xb,
                "{}x{}x{}: bf16 activations differ from ggml's",
                c.rows, c.outp, c.inp
            );
            let matrix = Bf16MatrixRef {
                input_features: c.inp,
                output_features: c.outp,
                data: &c.w,
            };
            let mut out = vec![f32::NAN; c.rows * c.outp];
            linear_bf16(&c.x, c.rows, matrix, Bf16Activations::RoundedBf16, &mut out)
                .expect("linear_bf16");
            let got: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got, c.want,
                "{}x{}x{} ({}): outputs differ from ggml's bits",
                c.rows, c.outp, c.inp, c.path
            );
        }
    }

    #[test]
    fn rounding_matches_ggml_on_ties_and_nan() {
        // Ties go to the even upper half; NaN keeps its payload's top bits and turns quiet.
        assert_eq!(round_to_bf16(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(round_to_bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
        assert_eq!(round_to_bf16(f32::from_bits(0x3F80_8001)), 0x3F81);
        assert_eq!(round_to_bf16(f32::from_bits(0x7F80_0001)), 0x7FC0);
    }

    #[test]
    fn linear_bf16_rejects_bad_shapes() {
        let w = vec![0_u16; 12 * 4];
        let m = Bf16MatrixRef {
            input_features: 12,
            output_features: 4,
            data: &w,
        };
        let mut out = vec![0.0; 8];
        assert!(linear_bf16(&[0.0; 24], 3, m, Bf16Activations::RoundedBf16, &mut out).is_err());
        assert!(linear_bf16(&[0.0; 23], 2, m, Bf16Activations::F32, &mut out).is_err());
    }

    #[test]
    fn threaded_rounded_bf16_is_bit_identical_to_the_reference() {
        use crate::{CpuKernelBackend, CpuKernelMode, KernelBackend, LinearSplit, linear_split};
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for (rows, inp, outp, split) in [
            (1, 640, 8196, LinearSplit::Columns),
            (8, 1024, 1032, LinearSplit::Columns),
            // Whole product takes vec_dot (1030 % 4 != 0) while its tile-aligned
            // column slices are multiples of 4: the path must not be re-chosen per slice.
            (8, 1024, 1030, LinearSplit::Columns),
            (600, 1024, 64, LinearSplit::Rows),
        ] {
            assert_eq!(linear_split(rows, inp, outp), split, "{rows}x{inp}->{outp}");
            let w: Vec<u16> = (0..inp * outp)
                .map(|_| 0x3c00 | (next() as u16 & 0x83ff))
                .collect();
            let x: Vec<f32> = (0..rows * inp)
                .map(|_| ((next() % 20001) as f32 - 10000.0) * 1.0e-3)
                .collect();
            let m = Bf16MatrixRef {
                input_features: inp,
                output_features: outp,
                data: &w,
            };
            let mut reference = vec![0.0; rows * outp];
            linear_bf16(&x, rows, m, Bf16Activations::RoundedBf16, &mut reference)
                .expect("reference");
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            for threads in [1, 4] {
                let backend =
                    CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Scalar, threads)
                        .expect("backend");
                let mut got = vec![f32::NAN; rows * outp];
                backend
                    .linear_bf16(&x, rows, m, Bf16Activations::RoundedBf16, &mut got)
                    .expect("backend linear_bf16");
                assert_eq!(
                    bits(&got),
                    bits(&reference),
                    "{threads} threads, {rows}x{inp}->{outp} via {split:?}: rounded BF16 drifted"
                );
            }
        }
    }
}
