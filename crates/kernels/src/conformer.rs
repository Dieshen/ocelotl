//! Scalar references for the Conformer operations that GPU backends run
//! device-resident: relative-position attention and the convolution module's
//! depthwise stage. They are the trait defaults' arithmetic and the oracle the
//! GPU kernels are tested against; the CPU encoder in `ocelotl-models` keeps
//! its own GEMM-based path, and the model-level parity test compares the two.

use crate::{Result, activation::sigmoid, kernel_err};

/// Shapes for one relative-position attention call over `[rows][heads*head_dim]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelPosAttentionShape {
    pub rows: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// Applied to `AC + BD` before the softmax, normally `1/sqrt(head_dim)`.
    pub scale: f32,
}

impl RelPosAttentionShape {
    pub fn d_model(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Rows of the relative-position table: `2*rows - 1`.
    pub fn pos_rows(&self) -> usize {
        2 * self.rows - 1
    }

    /// Check every operand length, given as `(name, len)` in the order
    /// q, k, v, p, bias_u, bias_v, out.
    pub fn validate(&self, lens: [(&str, usize); 7]) -> Result<()> {
        if self.rows == 0 || self.heads == 0 || self.head_dim == 0 {
            return Err(kernel_err(format!(
                "relpos_attention needs non-zero rows, heads and head_dim: {self:?}"
            )));
        }
        let d = self.d_model();
        let want = [
            self.rows * d,
            self.rows * d,
            self.rows * d,
            self.pos_rows() * d,
            d,
            d,
            self.rows * d,
        ];
        for ((name, len), want) in lens.iter().zip(want) {
            if *len != want {
                return Err(kernel_err(format!(
                    "relpos_attention {name} len {len} != {want}"
                )));
            }
        }
        Ok(())
    }
}

/// Transformer-XL relative-position self-attention, per head `h`:
///
/// `score[i][j] = ((q_i + u)·k_j + (q_i + v)·p[rows-1-i+j]) * scale`,
/// `out_i = softmax_j(score[i]) · V`.
///
/// `p` is the projected `[2*rows-1][d_model]` position table; the
/// `rows-1-i+j` index is the rel-shift.
#[allow(clippy::too_many_arguments)]
pub fn relpos_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    p: &[f32],
    bias_u: &[f32],
    bias_v: &[f32],
    shape: RelPosAttentionShape,
    out: &mut [f32],
) -> Result<()> {
    shape.validate([
        ("q", q.len()),
        ("k", k.len()),
        ("v", v.len()),
        ("p", p.len()),
        ("bias_u", bias_u.len()),
        ("bias_v", bias_v.len()),
        ("out", out.len()),
    ])?;
    let (rows, hd, d) = (shape.rows, shape.head_dim, shape.d_model());
    let mut scores = vec![0.0_f32; rows];
    for h in 0..shape.heads {
        let off = h * hd;
        for i in 0..rows {
            let qi = &q[i * d + off..i * d + off + hd];
            for (j, s) in scores.iter_mut().enumerate() {
                let kj = &k[j * d + off..j * d + off + hd];
                let pj = &p[(rows - 1 - i + j) * d + off..(rows - 1 - i + j) * d + off + hd];
                let (mut ac, mut bd) = (0.0_f32, 0.0_f32);
                for t in 0..hd {
                    ac += (qi[t] + bias_u[off + t]) * kj[t];
                    bd += (qi[t] + bias_v[off + t]) * pj[t];
                }
                *s = (ac + bd) * shape.scale;
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0_f32;
            for s in scores.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            let oi = &mut out[i * d + off..i * d + off + hd];
            for (t, o) in oi.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                for (j, s) in scores.iter().enumerate() {
                    acc += s * v[j * d + off + t];
                }
                *o = acc * inv;
            }
        }
    }
    Ok(())
}

/// Depthwise conv1d over **time-major** `x[time][channels]` (kernel `kernel`,
/// stride 1, same padding `kernel/2`, cross-correlation, no bias), then the
/// per-channel affine `y*scale + shift` (an inference BatchNorm folded to
/// scale/shift), then SiLU. `weight` is `[channels][kernel]`.
#[allow(clippy::too_many_arguments)]
pub fn depthwise_affine_silu(
    x: &[f32],
    time: usize,
    channels: usize,
    weight: &[f32],
    kernel: usize,
    scale: &[f32],
    shift: &[f32],
    out: &mut [f32],
) -> Result<()> {
    validate_depthwise(
        x.len(),
        time,
        channels,
        weight.len(),
        kernel,
        scale.len(),
        shift.len(),
        out.len(),
    )?;
    let pad = kernel / 2;
    for t in 0..time {
        for c in 0..channels {
            let mut acc = 0.0_f32;
            for m in 0..kernel {
                let i = (t + m) as isize - pad as isize;
                if i < 0 || i >= time as isize {
                    continue;
                }
                acc += x[i as usize * channels + c] * weight[c * kernel + m];
            }
            let y = acc * scale[c] + shift[c];
            out[t * channels + c] = y * sigmoid(y);
        }
    }
    Ok(())
}

/// Lengths for [`depthwise_affine_silu`].
#[allow(clippy::too_many_arguments)]
pub fn validate_depthwise(
    x: usize,
    time: usize,
    channels: usize,
    weight: usize,
    kernel: usize,
    scale: usize,
    shift: usize,
    out: usize,
) -> Result<()> {
    if kernel == 0 || kernel % 2 == 0 {
        return Err(kernel_err(format!(
            "depthwise_affine_silu kernel must be odd for same padding, got {kernel}"
        )));
    }
    for (name, len, want) in [
        ("x", x, time * channels),
        ("weight", weight, channels * kernel),
        ("scale", scale, channels),
        ("shift", shift, channels),
        ("out", out, time * channels),
    ] {
        if len != want {
            return Err(kernel_err(format!(
                "depthwise_affine_silu {name} len {len} != {want}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conv::{batch_norm_inference, depthwise_conv1d};
    use crate::mlp::silu_inplace;
    use crate::relpos::rel_shift;

    fn data(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut out = vec![0.0; x.len()];
        for r in 0..rows {
            for c in 0..cols {
                out[c * rows + r] = x[r * cols + c];
            }
        }
        out
    }

    /// The depthwise reference must equal the existing channel-major pipeline
    /// (`depthwise_conv1d` -> `batch_norm_inference` -> SiLU) on transposed data.
    #[test]
    fn depthwise_matches_the_channel_major_conv_bn_silu_pipeline() {
        let (time, channels, kernel) = (13, 6, 9);
        let x = data(time * channels, 1);
        let w = data(channels * kernel, 2);
        let (mean, beta) = (data(channels, 3), data(channels, 4));
        let var: Vec<f32> = data(channels, 5).iter().map(|v| v.abs() + 0.1).collect();
        let gamma = data(channels, 6);
        let eps = 1e-5;

        let mut want = vec![0.0; time * channels];
        depthwise_conv1d(
            &transpose(&x, time, channels),
            channels,
            time,
            &w,
            None,
            kernel,
            1,
            kernel / 2,
            &mut want,
        )
        .unwrap();
        batch_norm_inference(&mut want, channels, time, &mean, &var, &gamma, &beta, eps).unwrap();
        silu_inplace(&mut want);
        let want = transpose(&want, channels, time);

        let scale: Vec<f32> = (0..channels)
            .map(|c| gamma[c] / (var[c] + eps).sqrt())
            .collect();
        let shift: Vec<f32> = (0..channels)
            .map(|c| beta[c] - mean[c] * scale[c])
            .collect();
        let mut got = vec![0.0; time * channels];
        depthwise_affine_silu(&x, time, channels, &w, kernel, &scale, &shift, &mut got).unwrap();
        for (g, r) in got.iter().zip(&want) {
            assert!((g - r).abs() <= 1e-6, "{g} vs {r}");
        }
    }

    /// The attention reference must equal the textbook per-head form built
    /// from the existing `rel_shift`, which the CPU encoder uses.
    #[test]
    fn relpos_attention_matches_explicit_rel_shift_and_softmax() {
        let shape = RelPosAttentionShape {
            rows: 7,
            heads: 3,
            head_dim: 4,
            scale: 0.5,
        };
        let (rows, hd, d, pr) = (
            shape.rows,
            shape.head_dim,
            shape.d_model(),
            shape.pos_rows(),
        );
        let (q, k, v) = (data(rows * d, 7), data(rows * d, 8), data(rows * d, 9));
        let p = data(pr * d, 10);
        let (bu, bv) = (data(d, 11), data(d, 12));
        let mut got = vec![0.0; rows * d];
        relpos_attention(&q, &k, &v, &p, &bu, &bv, shape, &mut got).unwrap();

        for h in 0..shape.heads {
            let off = h * hd;
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
            let mut wide = vec![0.0; rows * pr];
            let mut ac = vec![0.0; rows * rows];
            for i in 0..rows {
                let qu: Vec<f32> = (0..hd).map(|t| q[i * d + off + t] + bu[off + t]).collect();
                let qv: Vec<f32> = (0..hd).map(|t| q[i * d + off + t] + bv[off + t]).collect();
                for j in 0..rows {
                    ac[i * rows + j] = dot(&qu, &k[j * d + off..j * d + off + hd]);
                }
                for j in 0..pr {
                    wide[i * pr + j] = dot(&qv, &p[j * d + off..j * d + off + hd]);
                }
            }
            let mut bd = vec![0.0; rows * rows];
            rel_shift(&wide, rows, &mut bd).unwrap();
            for i in 0..rows {
                let s: Vec<f32> = (0..rows)
                    .map(|j| (ac[i * rows + j] + bd[i * rows + j]) * shape.scale)
                    .collect();
                let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = s.iter().map(|x| (x - m).exp()).collect();
                let z: f32 = e.iter().sum();
                for t in 0..hd {
                    let want: f32 = (0..rows).map(|j| e[j] / z * v[j * d + off + t]).sum();
                    let g = got[i * d + off + t];
                    assert!((g - want).abs() <= 1e-5, "h{h} i{i} t{t}: {g} vs {want}");
                }
            }
        }
    }

    #[test]
    fn shape_checks_reject_wrong_lengths_and_even_kernels() {
        let shape = RelPosAttentionShape {
            rows: 2,
            heads: 1,
            head_dim: 2,
            scale: 1.0,
        };
        let ok = [4, 4, 4, 6, 2, 2, 4];
        let names = ["q", "k", "v", "p", "bias_u", "bias_v", "out"];
        let lens = |l: [usize; 7]| std::array::from_fn(|i| (names[i], l[i]));
        assert!(shape.validate(lens(ok)).is_ok());
        for i in 0..7 {
            let mut bad = ok;
            bad[i] += 1;
            assert!(shape.validate(lens(bad)).is_err(), "{} accepted", names[i]);
        }
        assert!(validate_depthwise(6, 3, 2, 18, 9, 2, 2, 6).is_ok());
        assert!(validate_depthwise(6, 3, 2, 16, 8, 2, 2, 6).is_err());
    }
}
