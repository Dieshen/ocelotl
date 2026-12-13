//! Strided 2-D convolutions over **channel-last** images, `x[row][col][channel]`.
//!
//! These are the scalar references for the device ops
//! [`crate::KernelBackend::conv2d_single_channel_cl_d`] and
//! [`crate::KernelBackend::depthwise_conv2d_cl_d`]. Channel-last is the layout a
//! GPU wants here: neighbouring threads take neighbouring channels of one pixel,
//! so every load is coalesced, and a `1x1` convolution over the result is a plain
//! `[pixels][channels] x [out][in]^T` linear with no transpose.
//!
//! [`crate::conv::conv2d`] and [`crate::conv::depthwise_conv2d`] are the
//! channel-first versions; the tests hold these to them.

use std::ops::Range;

use ocelotl_core::{KernelError, OcelotlError, Result};

use crate::conv::conv_out_len;

fn kernel_err<S: Into<String>>(m: S) -> OcelotlError {
    OcelotlError::Kernel(KernelError {
        backend: "cpu".to_string(),
        message: m.into(),
    })
}

/// A square `kernel x kernel` window moved by `stride` over an `in_h x in_w`
/// image zero-padded by `pad` on every side (cross-correlation, as PyTorch's
/// `Conv2d` computes it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv2dGeometry {
    pub in_h: usize,
    pub in_w: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad: usize,
}

impl Conv2dGeometry {
    pub fn out_h(&self) -> usize {
        conv_out_len(self.in_h, self.kernel, self.stride, self.pad)
    }

    pub fn out_w(&self) -> usize {
        conv_out_len(self.in_w, self.kernel, self.stride, self.pad)
    }

    fn check(&self, op: &str) -> Result<()> {
        if self.kernel == 0 || self.stride == 0 || self.in_h == 0 || self.in_w == 0 {
            return Err(kernel_err(format!(
                "{op}: kernel, stride and input size must be non-zero, got {self:?}"
            )));
        }
        if self.in_h + 2 * self.pad < self.kernel || self.in_w + 2 * self.pad < self.kernel {
            return Err(kernel_err(format!(
                "{op}: the padded input is smaller than the kernel, {self:?}"
            )));
        }
        Ok(())
    }
}

fn check_len(op: &str, name: &str, len: usize, want: usize) -> Result<()> {
    if len == want {
        Ok(())
    } else {
        Err(kernel_err(format!("{op}: {name} len {len} != {want}")))
    }
}

/// Lengths for [`conv2d_single_channel_cl`]. `x_len` is the length of the
/// source buffer, which must hold every `(row, col)` the strides address.
#[allow(clippy::too_many_arguments)]
pub fn validate_conv2d_single_channel_cl(
    x_len: usize,
    row_stride: usize,
    col_stride: usize,
    geom: Conv2dGeometry,
    channels: usize,
    weight: usize,
    bias: usize,
    out: usize,
) -> Result<()> {
    const OP: &str = "conv2d_single_channel_cl";
    geom.check(OP)?;
    if channels == 0 {
        return Err(kernel_err(format!("{OP}: channels must be non-zero")));
    }
    let last = (geom.in_h - 1)
        .checked_mul(row_stride)
        .zip((geom.in_w - 1).checked_mul(col_stride))
        .and_then(|(r, c)| r.checked_add(c))
        .ok_or_else(|| kernel_err(format!("{OP}: input strides overflow")))?;
    if last >= x_len {
        return Err(kernel_err(format!(
            "{OP}: strides ({row_stride}, {col_stride}) address element {last} of a {x_len}-value input"
        )));
    }
    let k2 = geom.kernel * geom.kernel;
    check_len(OP, "weight", weight, channels * k2)?;
    check_len(OP, "bias", bias, channels)?;
    check_len(OP, "out", out, geom.out_h() * geom.out_w() * channels)
}

/// Dense convolution from a **single input channel** to `channels` outputs,
/// written channel-last: `out[i][j][c] = bias[c] + sum_{a,b} w[c][a][b] *
/// x(i*stride + a - pad, j*stride + b - pad)`, then `max(0, .)` when `relu`.
///
/// The input is addressed through strides, `x(r, col) = x[r*row_stride +
/// col*col_stride]`, so a source stored transposed (Parakeet's mel features
/// are `[mel][frame]` while the convolution's rows are frames) needs no copy.
/// `weight` is `[channels][kernel][kernel]`, PyTorch's `[out][1][kh][kw]`.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_single_channel_cl(
    x: &[f32],
    row_stride: usize,
    col_stride: usize,
    geom: Conv2dGeometry,
    channels: usize,
    weight: &[f32],
    bias: &[f32],
    relu: bool,
    out: &mut [f32],
) -> Result<()> {
    validate_conv2d_single_channel_cl(
        x.len(),
        row_stride,
        col_stride,
        geom,
        channels,
        weight.len(),
        bias.len(),
        out.len(),
    )?;
    conv2d_single_channel_cl_rows_unchecked(
        x,
        row_stride,
        col_stride,
        geom,
        channels,
        weight,
        bias,
        relu,
        0..geom.out_h(),
        out,
    );
    Ok(())
}

/// [`conv2d_single_channel_cl`] for output rows `rows` only, written to `out`
/// (`rows.len() * out_w * channels` values). Every output depends only on its
/// own taps, so computing rows in chunks, in any order or in parallel, gives
/// the same values as one call.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_single_channel_cl_rows(
    x: &[f32],
    row_stride: usize,
    col_stride: usize,
    geom: Conv2dGeometry,
    channels: usize,
    weight: &[f32],
    bias: &[f32],
    relu: bool,
    rows: Range<usize>,
    out: &mut [f32],
) -> Result<()> {
    const OP: &str = "conv2d_single_channel_cl_rows";
    validate_conv2d_single_channel_cl(
        x.len(),
        row_stride,
        col_stride,
        geom,
        channels,
        weight.len(),
        bias.len(),
        geom.out_h() * geom.out_w() * channels,
    )?;
    check_rows(OP, &rows, geom, channels, out.len())?;
    conv2d_single_channel_cl_rows_unchecked(
        x, row_stride, col_stride, geom, channels, weight, bias, relu, rows, out,
    );
    Ok(())
}

fn check_rows(
    op: &str,
    rows: &Range<usize>,
    geom: Conv2dGeometry,
    channels: usize,
    out: usize,
) -> Result<()> {
    if rows.start > rows.end || rows.end > geom.out_h() {
        return Err(kernel_err(format!(
            "{op}: output rows {rows:?} outside 0..{}",
            geom.out_h()
        )));
    }
    check_len(op, "out", out, rows.len() * geom.out_w() * channels)
}

/// `weight[c][tap]` -> `[tap][c]`, so the inner loop over channels reads
/// weights contiguously.
fn taps_major(weight: &[f32], channels: usize, taps: usize) -> Vec<f32> {
    let mut t = vec![0.0_f32; weight.len()];
    for c in 0..channels {
        for tap in 0..taps {
            t[tap * channels + c] = weight[c * taps + tap];
        }
    }
    t
}

/// The compute body. Taps run outermost and channels innermost, so the inner
/// loop is contiguous in the output, the weights and (for depthwise) the
/// input, and vectorizes. Each output still sums its taps in row-major `(a, b)`
/// order from zero and adds the bias last, the same order as the GPU kernel.
#[allow(clippy::too_many_arguments)]
fn conv2d_single_channel_cl_rows_unchecked(
    x: &[f32],
    row_stride: usize,
    col_stride: usize,
    geom: Conv2dGeometry,
    channels: usize,
    weight: &[f32],
    bias: &[f32],
    relu: bool,
    rows: Range<usize>,
    out: &mut [f32],
) {
    let (k, s, p) = (geom.kernel, geom.stride, geom.pad);
    let ow = geom.out_w();
    let wt = taps_major(weight, channels, k * k);
    for (n, cell) in out.chunks_exact_mut(channels).enumerate() {
        let pixel = rows.start * ow + n;
        let (i, j) = (pixel / ow, pixel % ow);
        cell.fill(0.0);
        for a in 0..k {
            let r = i * s + a;
            if r < p || r - p >= geom.in_h {
                continue;
            }
            for b in 0..k {
                let col = j * s + b;
                if col < p || col - p >= geom.in_w {
                    continue;
                }
                let xv = x[(r - p) * row_stride + (col - p) * col_stride];
                let w = &wt[(a * k + b) * channels..][..channels];
                for (o, wv) in cell.iter_mut().zip(w) {
                    *o += xv * wv;
                }
            }
        }
        for (o, bv) in cell.iter_mut().zip(bias) {
            let y = *o + bv;
            *o = if relu { y.max(0.0) } else { y };
        }
    }
}

/// Lengths for [`depthwise_conv2d_cl`].
pub fn validate_depthwise_conv2d_cl(
    x: usize,
    geom: Conv2dGeometry,
    channels: usize,
    weight: usize,
    bias: usize,
    out: usize,
) -> Result<()> {
    const OP: &str = "depthwise_conv2d_cl";
    geom.check(OP)?;
    if channels == 0 {
        return Err(kernel_err(format!("{OP}: channels must be non-zero")));
    }
    check_len(OP, "x", x, geom.in_h * geom.in_w * channels)?;
    check_len(OP, "weight", weight, channels * geom.kernel * geom.kernel)?;
    check_len(OP, "bias", bias, channels)?;
    check_len(OP, "out", out, geom.out_h() * geom.out_w() * channels)
}

/// Depthwise convolution (`groups == channels`) over channel-last
/// `x[in_h][in_w][channels]`, plus a per-channel bias, written channel-last.
/// `weight` is `[channels][kernel][kernel]`, PyTorch's `[c][1][kh][kw]`.
pub fn depthwise_conv2d_cl(
    x: &[f32],
    geom: Conv2dGeometry,
    channels: usize,
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
) -> Result<()> {
    validate_depthwise_conv2d_cl(x.len(), geom, channels, weight.len(), bias.len(), out.len())?;
    depthwise_conv2d_cl_rows_unchecked(x, geom, channels, weight, bias, 0..geom.out_h(), out);
    Ok(())
}

/// [`depthwise_conv2d_cl`] for output rows `rows` only; see
/// [`conv2d_single_channel_cl_rows`].
pub fn depthwise_conv2d_cl_rows(
    x: &[f32],
    geom: Conv2dGeometry,
    channels: usize,
    weight: &[f32],
    bias: &[f32],
    rows: Range<usize>,
    out: &mut [f32],
) -> Result<()> {
    validate_depthwise_conv2d_cl(
        x.len(),
        geom,
        channels,
        weight.len(),
        bias.len(),
        geom.out_h() * geom.out_w() * channels,
    )?;
    check_rows("depthwise_conv2d_cl_rows", &rows, geom, channels, out.len())?;
    depthwise_conv2d_cl_rows_unchecked(x, geom, channels, weight, bias, rows, out);
    Ok(())
}

/// The compute body; same loop order as
/// [`conv2d_single_channel_cl_rows_unchecked`].
fn depthwise_conv2d_cl_rows_unchecked(
    x: &[f32],
    geom: Conv2dGeometry,
    channels: usize,
    weight: &[f32],
    bias: &[f32],
    rows: Range<usize>,
    out: &mut [f32],
) {
    let (k, s, p) = (geom.kernel, geom.stride, geom.pad);
    let ow = geom.out_w();
    let wt = taps_major(weight, channels, k * k);
    for (n, cell) in out.chunks_exact_mut(channels).enumerate() {
        let pixel = rows.start * ow + n;
        let (i, j) = (pixel / ow, pixel % ow);
        cell.fill(0.0);
        for a in 0..k {
            let r = i * s + a;
            if r < p || r - p >= geom.in_h {
                continue;
            }
            for b in 0..k {
                let col = j * s + b;
                if col < p || col - p >= geom.in_w {
                    continue;
                }
                let xs = &x[((r - p) * geom.in_w + (col - p)) * channels..][..channels];
                let w = &wt[(a * k + b) * channels..][..channels];
                for ((o, xv), wv) in cell.iter_mut().zip(xs).zip(w) {
                    *o += xv * wv;
                }
            }
        }
        for (o, bv) in cell.iter_mut().zip(bias) {
            *o += bv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conv::{conv2d, depthwise_conv2d};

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

    /// `[c][h][w]` -> `[h][w][c]`.
    fn channels_last(x: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
        let mut out = vec![0.0; x.len()];
        for ch in 0..c {
            for i in 0..h {
                for j in 0..w {
                    out[(i * w + j) * c + ch] = x[(ch * h + i) * w + j];
                }
            }
        }
        out
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
    }

    #[test]
    fn single_channel_conv_by_hand() {
        // 3x3 image 1..9, one 3x3 all-ones kernel, stride 2, pad 1: the four
        // outputs sum the 2x2 corner neighbourhoods.
        let x: Vec<f32> = (1..=9).map(|v| v as f32).collect();
        let geom = Conv2dGeometry {
            in_h: 3,
            in_w: 3,
            kernel: 3,
            stride: 2,
            pad: 1,
        };
        let mut out = vec![0.0; 4];
        conv2d_single_channel_cl(&x, 3, 1, geom, 1, &[1.0; 9], &[0.5], false, &mut out).unwrap();
        assert_eq!(out, [12.5, 16.5, 24.5, 28.5]);
        // The same image stored transposed, read through swapped strides.
        let xt = channels_last(&x, 3, 3, 1); // [w][h] view of a 3x3 is its transpose
        let mut outt = vec![0.0; 4];
        conv2d_single_channel_cl(&xt, 1, 3, geom, 1, &[1.0; 9], &[0.5], false, &mut outt).unwrap();
        assert_eq!(outt, out);
        // ReLU clamps only the negative outputs.
        let mut neg = vec![0.0; 4];
        conv2d_single_channel_cl(&x, 3, 1, geom, 1, &[-1.0; 9], &[20.0], true, &mut neg).unwrap();
        assert_eq!(neg, [8.0, 4.0, 0.0, 0.0]);
    }

    #[test]
    fn single_channel_conv_matches_the_channel_first_conv2d() {
        // Odd sizes so the last window hangs over the padding on both axes.
        let (h, w, c) = (11, 9, 6);
        let geom = Conv2dGeometry {
            in_h: h,
            in_w: w,
            kernel: 3,
            stride: 2,
            pad: 1,
        };
        let (x, wt, b) = (data(h * w, 1), data(c * 9, 2), data(c, 3));
        let (oh, ow) = (geom.out_h(), geom.out_w());
        let mut want = vec![0.0; c * oh * ow];
        conv2d(
            &x,
            1,
            h,
            w,
            &wt,
            Some(&b),
            c,
            (3, 3),
            (2, 2),
            (1, 1),
            &mut want,
        )
        .unwrap();
        let want = channels_last(&want, c, oh, ow);
        let mut got = vec![0.0; oh * ow * c];
        conv2d_single_channel_cl(&x, w, 1, geom, c, &wt, &b, false, &mut got).unwrap();
        assert!(max_diff(&got, &want) <= 1e-6, "{}", max_diff(&got, &want));
    }

    #[test]
    fn depthwise_conv_matches_the_channel_first_depthwise_conv2d() {
        let (h, w, c) = (10, 7, 5);
        let geom = Conv2dGeometry {
            in_h: h,
            in_w: w,
            kernel: 3,
            stride: 2,
            pad: 1,
        };
        let (x, wt, b) = (data(c * h * w, 4), data(c * 9, 5), data(c, 6));
        let (oh, ow) = (geom.out_h(), geom.out_w());
        let mut want = vec![0.0; c * oh * ow];
        depthwise_conv2d(
            &x,
            c,
            h,
            w,
            &wt,
            Some(&b),
            (3, 3),
            (2, 2),
            (1, 1),
            &mut want,
        )
        .unwrap();
        let want = channels_last(&want, c, oh, ow);
        let mut got = vec![0.0; oh * ow * c];
        depthwise_conv2d_cl(&channels_last(&x, c, h, w), geom, c, &wt, &b, &mut got).unwrap();
        assert!(max_diff(&got, &want) <= 1e-6, "{}", max_diff(&got, &want));
    }

    #[test]
    fn row_chunks_are_bit_identical_to_one_call() {
        let (h, w, c) = (13, 9, 8);
        let geom = Conv2dGeometry {
            in_h: h,
            in_w: w,
            kernel: 3,
            stride: 2,
            pad: 1,
        };
        let (oh, ow) = (geom.out_h(), geom.out_w());
        let (x1, x3) = (data(h * w, 7), data(h * w * c, 8));
        let (wt, b) = (data(c * 9, 9), data(c, 10));
        let mut full1 = vec![0.0; oh * ow * c];
        conv2d_single_channel_cl(&x1, w, 1, geom, c, &wt, &b, true, &mut full1).unwrap();
        let mut full3 = vec![0.0; oh * ow * c];
        depthwise_conv2d_cl(&x3, geom, c, &wt, &b, &mut full3).unwrap();
        // Uneven chunks, including an empty one.
        for cuts in [vec![0, 3, 3, oh], vec![0, 1, 5, oh], vec![0, oh]] {
            let (mut got1, mut got3) = (Vec::new(), Vec::new());
            for pair in cuts.windows(2) {
                let rows = pair[0]..pair[1];
                let mut o = vec![0.0; rows.len() * ow * c];
                conv2d_single_channel_cl_rows(
                    &x1,
                    w,
                    1,
                    geom,
                    c,
                    &wt,
                    &b,
                    true,
                    rows.clone(),
                    &mut o,
                )
                .unwrap();
                got1.extend(o);
                let mut o = vec![0.0; rows.len() * ow * c];
                depthwise_conv2d_cl_rows(&x3, geom, c, &wt, &b, rows, &mut o).unwrap();
                got3.extend(o);
            }
            assert_eq!(got1, full1, "single-channel cuts {cuts:?}");
            assert_eq!(got3, full3, "depthwise cuts {cuts:?}");
        }
        let mut o = vec![0.0; ow * c];
        assert!(depthwise_conv2d_cl_rows(&x3, geom, c, &wt, &b, oh..oh + 1, &mut o).is_err());
    }

    #[test]
    fn shapes_are_checked_before_compute() {
        let geom = Conv2dGeometry {
            in_h: 4,
            in_w: 4,
            kernel: 3,
            stride: 2,
            pad: 1,
        };
        let mut out = vec![0.0; 2 * 2 * 3];
        // Strides that reach past the input.
        assert!(
            conv2d_single_channel_cl(
                &[0.0; 15], 4, 1, geom, 3, &[0.0; 27], &[0.0; 3], false, &mut out
            )
            .is_err()
        );
        assert!(depthwise_conv2d_cl(&[0.0; 47], geom, 3, &[0.0; 27], &[0.0; 3], &mut out).is_err());
        assert!(depthwise_conv2d_cl(&[0.0; 48], geom, 3, &[0.0; 27], &[0.0; 2], &mut out).is_err());
        assert!(depthwise_conv2d_cl(&[0.0; 48], geom, 3, &[0.0; 27], &[0.0; 3], &mut out).is_ok());
    }
}
