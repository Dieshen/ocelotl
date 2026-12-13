//! A linear layer's weight in whichever storage it was loaded in.
//!
//! Models hold `LinearWeight` instead of a bare `Vec<f32>` so the same forward
//! code runs on f32 safetensors and on quantized GGUF without a second copy of
//! every call site. Each variant dispatches to its own backend kernel.

use ocelotl_core::Result;

use crate::{KernelBackend, Q8_0MatrixRef, kernel_err};

/// An `[out_features][in_features]` weight matrix, `linear_out_by_in` layout.
#[derive(Debug, Clone, PartialEq)]
pub enum LinearWeight {
    /// Dense f32, row-major.
    F32(Vec<f32>),
    /// Raw ggml `block_q8_0` bytes, output-row order.
    Q8_0(Vec<u8>),
}

/// An empty f32 matrix, so structs holding weights can derive `Default`.
impl Default for LinearWeight {
    fn default() -> Self {
        Self::F32(Vec::new())
    }
}

impl From<Vec<f32>> for LinearWeight {
    fn from(values: Vec<f32>) -> Self {
        Self::F32(values)
    }
}

impl LinearWeight {
    /// `out[rows][out_features] = x[rows][in_features] · Wᵀ (+ bias)` on `kernels`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear(
        &self,
        kernels: &dyn KernelBackend,
        x: &[f32],
        rows: usize,
        in_features: usize,
        out_features: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::F32(w) => {
                kernels.linear_out_by_in(x, rows, in_features, w, out_features, bias, out)
            }
            Self::Q8_0(data) => kernels.linear_q8_0(
                x,
                rows,
                Q8_0MatrixRef {
                    input_features: in_features,
                    output_features: out_features,
                    data,
                },
                bias,
                out,
            ),
        }
    }

    /// Fail unless this holds exactly an `[out_features][in_features]` matrix.
    pub fn check_shape(&self, name: &str, out_features: usize, in_features: usize) -> Result<()> {
        let ok = match self {
            Self::F32(w) => w.len() == out_features * in_features,
            Self::Q8_0(d) => {
                in_features % crate::QK8_0 == 0
                    && d.len()
                        == out_features * in_features / crate::QK8_0 * crate::Q8_0_BLOCK_BYTES
            }
        };
        if ok {
            Ok(())
        } else {
            Err(kernel_err(format!(
                "{name} does not hold a [{out_features}][{in_features}] matrix ({})",
                self.describe()
            )))
        }
    }

    /// Every value as f32, in storage order. Shape-agnostic: Q8_0 blocks are
    /// row-contiguous, so dequantizing them as one long row is the same data.
    pub fn to_f32(&self) -> Vec<f32> {
        match self {
            Self::F32(w) => w.clone(),
            Self::Q8_0(d) => crate::q8_0::dequantize(Q8_0MatrixRef {
                input_features: d.len() / crate::Q8_0_BLOCK_BYTES * crate::QK8_0,
                output_features: 1,
                data: d,
            }),
        }
    }

    /// True when the weight is held quantized.
    pub fn is_quantized(&self) -> bool {
        !matches!(self, Self::F32(_))
    }
    fn describe(&self) -> String {
        match self {
            Self::F32(w) => format!("f32 with {} values", w.len()),
            Self::Q8_0(d) => format!("Q8_0 with {} bytes", d.len()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuKernelBackend;

    /// One `block_q8_0` with scale `d` and the given int8 values.
    fn block(d: f32, q: [i8; 32]) -> Vec<u8> {
        let mut b = half::f16::from_f32(d).to_le_bytes().to_vec();
        b.extend(q.iter().map(|v| *v as u8));
        b
    }

    fn q8_matrix() -> LinearWeight {
        // 2 outputs x 64 inputs = 4 blocks, distinct scales and values.
        let mut data = Vec::new();
        for (i, d) in [0.5_f32, 0.25, 2.0, 0.125].into_iter().enumerate() {
            let mut q = [0_i8; 32];
            for (j, v) in q.iter_mut().enumerate() {
                *v = ((j as i32 * 7 + i as i32 * 13) % 255 - 127) as i8;
            }
            data.extend(block(d, q));
        }
        LinearWeight::Q8_0(data)
    }

    #[test]
    fn q8_0_linear_matches_f32_linear_on_the_dequantized_weights() {
        let kernels = CpuKernelBackend::scalar();
        let q8 = q8_matrix();
        let dense = LinearWeight::F32(q8.to_f32());
        let x: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin()).collect();
        let bias = [0.5, -1.0];
        let (mut a, mut b) = ([0.0_f32; 2], [0.0_f32; 2]);
        q8.linear(&kernels, &x, 1, 64, 2, Some(&bias), &mut a)
            .unwrap();
        dense
            .linear(&kernels, &x, 1, 64, 2, Some(&bias), &mut b)
            .unwrap();
        for (p, r) in a.iter().zip(&b) {
            assert!((p - r).abs() <= 1e-4 * r.abs().max(1.0), "{a:?} vs {b:?}");
        }
        assert!(
            a.iter().any(|v| v.abs() > 1.0),
            "trivial output proves nothing: {a:?}"
        );
    }

    #[test]
    fn to_f32_applies_each_block_scale() {
        let mut q = [0_i8; 32];
        q[0] = 4;
        q[31] = -2;
        let w = LinearWeight::Q8_0([block(0.5, q), block(2.0, q)].concat());
        let v = w.to_f32();
        assert_eq!(v.len(), 64);
        assert_eq!((v[0], v[31], v[32], v[63]), (2.0, -1.0, 8.0, -4.0));
    }

    #[test]
    fn check_shape_rejects_a_wrong_size_in_either_storage() {
        let f = LinearWeight::F32(vec![0.0; 6]);
        assert!(f.check_shape("f", 2, 3).is_ok());
        assert!(f.check_shape("f", 3, 3).is_err());
        let q = q8_matrix();
        assert!(q.check_shape("q", 2, 64).is_ok());
        assert!(
            q.check_shape("q", 4, 32).is_ok(),
            "same bytes, rows of one block"
        );
        assert!(q.check_shape("q", 1, 64).is_err());
        assert!(
            q.check_shape("q", 2, 48).is_err(),
            "not a whole number of blocks"
        );
    }
}
