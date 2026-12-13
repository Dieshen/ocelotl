//! Parakeet `dw_striding` convolutional subsampler (8x on both axes).
//!
//! Structure, read off the checkpoint's tensor names
//! (`encoder.subsampling.layers.{0,2,3,5,6}` + `encoder.subsampling.linear`):
//!
//! ```text
//! [1, T, F=128]
//!   layers.0  Conv2d(1 -> 256, k3, s2, p1)  dense      + ReLU
//!   layers.2  Conv2d(256, groups=256, k3, s2, p1)      depthwise
//!   layers.3  Conv2d(256 -> 256, k1)                   pointwise + ReLU
//!   layers.5  Conv2d(256, groups=256, k3, s2, p1)      depthwise
//!   layers.6  Conv2d(256 -> 256, k1)                   pointwise + ReLU
//! [256, T/8, F/8=16]
//!   flatten per timestep, channel-major -> [T/8, 4096]
//!   linear    4096 -> 1024                             + bias
//! ```
//!
//! **Axis order is load-bearing.** NeMo's `ConvSubsampling` does
//! `x.unsqueeze(1)` on `[B, T, F]`, giving `[B, 1, T, F]` — so the convolution's
//! *height* is TIME and its *width* is FREQUENCY, not the other way round. Both
//! are subsampled by 8, which makes the mistake invisible in the output shape
//! when `T` happens to relate to `F`; it is only visible in the values. The
//! flatten that follows is `transpose(1,2).reshape(b, t, -1)`, i.e. **channel-
//! major within each timestep** (`c0f0..c0f15, c1f0..`), which is the other half
//! of the same trap.

use std::ops::Range;

use ocelotl_core::Result;
use ocelotl_kernels::activation::relu_inplace;
use ocelotl_kernels::conv::conv_out_len;
use ocelotl_kernels::conv_cl::{
    Conv2dGeometry, conv2d_single_channel_cl_rows, depthwise_conv2d_cl_rows,
};
use ocelotl_kernels::{KernelBackend, LinearWeight};
use rayon::prelude::*;

use super::audio::ParakeetFeatures;

/// Channels the subsampler works in.
pub const SUBSAMPLE_CHANNELS: usize = 256;
/// Per-axis stride of each of the three convolution stages.
pub const SUBSAMPLE_STRIDE: usize = 2;
pub const SUBSAMPLE_KERNEL: usize = 3;
pub const SUBSAMPLE_PADDING: usize = 1;

/// Subsampler weights, in the checkpoint's native `[out][in][kh][kw]` order.
#[derive(Debug, Clone)]
pub struct SubsampleWeights {
    /// `layers.0`: dense `[256, 1, 3, 3]` + `[256]`.
    pub conv0_w: Vec<f32>,
    pub conv0_b: Vec<f32>,
    /// `layers.2`: depthwise `[256, 1, 3, 3]` + `[256]`.
    pub dw1_w: Vec<f32>,
    pub dw1_b: Vec<f32>,
    /// `layers.3`: pointwise `[256, 256, 1, 1]` + `[256]`.
    pub pw1_w: Vec<f32>,
    pub pw1_b: Vec<f32>,
    /// `layers.5`: depthwise `[256, 1, 3, 3]` + `[256]`.
    pub dw2_w: Vec<f32>,
    pub dw2_b: Vec<f32>,
    /// `layers.6`: pointwise `[256, 256, 1, 1]` + `[256]`.
    pub pw2_w: Vec<f32>,
    pub pw2_b: Vec<f32>,
    /// `linear`: `[1024, 4096]` + `[1024]`.
    pub linear_w: LinearWeight,
    pub linear_b: Vec<f32>,
}

/// Subsampled encoder input, row-major `[frames][d_model]`.
#[derive(Debug, Clone)]
pub struct Subsampled {
    pub frames: usize,
    pub d_model: usize,
    pub values: Vec<f32>,
}

/// Time frames surviving the three stride-2 stages.
pub fn subsampled_frames(frames: usize) -> usize {
    let mut t = frames;
    for _ in 0..3 {
        t = conv_out_len(t, SUBSAMPLE_KERNEL, SUBSAMPLE_STRIDE, SUBSAMPLE_PADDING);
    }
    t
}

/// Run the subsampler over mel features, producing `[frames/8, d_model]`.
///
/// Computed channel-last, `[time][freq][channel]`, like
/// [`super::device_subsample::DeviceSubsampler`]: each `1x1` convolution is
/// then a plain linear over `[pixels][256]` with no transposes, and the strided
/// convolutions' inner loops run over contiguous channels. The one layout
/// change left is the flatten before the final linear.
pub fn subsample(
    features: &ParakeetFeatures,
    weights: &SubsampleWeights,
    d_model: usize,
    kernels: &dyn KernelBackend,
) -> Result<Subsampled> {
    let time = features.frames;
    let c = SUBSAMPLE_CHANNELS;

    // Stage 1 reads the mel-major features `[mel][frame]` through swapped
    // strides, so the convolution's rows are frames (TIME) and its columns mel
    // bins (FREQUENCY): the axis-order decision, made in the strides.
    let g1 = geometry(time, features.mel_bins);
    let mut s1 = vec![0.0_f32; g1.out_h() * g1.out_w() * c];
    by_rows(kernels, g1, &mut s1, |rows, out| {
        conv2d_single_channel_cl_rows(
            &features.values,
            1,
            time,
            g1,
            c,
            &weights.conv0_w,
            &weights.conv0_b,
            true,
            rows,
            out,
        )
    })?;

    let g2 = geometry(g1.out_h(), g1.out_w());
    let s2 = depthwise_pointwise(
        &s1,
        g2,
        (&weights.dw1_w, &weights.dw1_b),
        (&weights.pw1_w, &weights.pw1_b),
        kernels,
    )?;
    let g3 = geometry(g2.out_h(), g2.out_w());
    let s3 = depthwise_pointwise(
        &s2,
        g3,
        (&weights.dw2_w, &weights.dw2_b),
        (&weights.pw2_w, &weights.pw2_b),
        kernels,
    )?;

    // Flatten per timestep, CHANNEL-MAJOR: row t is
    // [c0f0..c0f_{F-1}, c1f0..], matching transpose(1,2).reshape(b, t, -1).
    let (t3, f3) = (g3.out_h(), g3.out_w());
    let flat = c * f3;
    weights
        .linear_w
        .check_shape("subsample linear weight", d_model, flat)?;
    let mut rows = vec![0.0_f32; t3 * flat];
    for (t, row) in rows.chunks_exact_mut(flat).enumerate() {
        for f in 0..f3 {
            let pixel = &s3[(t * f3 + f) * c..][..c];
            for (ch, v) in pixel.iter().enumerate() {
                row[ch * f3 + f] = *v;
            }
        }
    }

    let mut values = vec![0.0_f32; t3 * d_model];
    weights.linear_w.linear(
        kernels,
        &rows,
        t3,
        flat,
        d_model,
        Some(&weights.linear_b),
        &mut values,
    )?;

    Ok(Subsampled {
        frames: t3,
        d_model,
        values,
    })
}

fn geometry(in_h: usize, in_w: usize) -> Conv2dGeometry {
    Conv2dGeometry {
        in_h,
        in_w,
        kernel: SUBSAMPLE_KERNEL,
        stride: SUBSAMPLE_STRIDE,
        pad: SUBSAMPLE_PADDING,
    }
}

/// Depthwise stride-2 conv with bias, then a `1x1` conv with bias and ReLU,
/// over channel-last `x`.
fn depthwise_pointwise(
    x: &[f32],
    g: Conv2dGeometry,
    (dw_w, dw_b): (&[f32], &[f32]),
    (pw_w, pw_b): (&[f32], &[f32]),
    kernels: &dyn KernelBackend,
) -> Result<Vec<f32>> {
    let c = SUBSAMPLE_CHANNELS;
    let pixels = g.out_h() * g.out_w();
    let mut d = vec![0.0_f32; pixels * c];
    by_rows(kernels, g, &mut d, |rows, out| {
        depthwise_conv2d_cl_rows(x, g, c, dw_w, dw_b, rows, out)
    })?;
    let mut out = vec![0.0_f32; pixels * c];
    kernels.linear_out_by_in(&d, pixels, c, pw_w, c, Some(pw_b), &mut out)?;
    relu_inplace(&mut out);
    Ok(out)
}

/// Values below which a convolution stage stays serial. Source: chosen, not
/// measured as a crossover: 2^16 values of convolution output is tens of
/// microseconds of scalar work, the same order as one rayon dispatch.
const PARALLEL_MIN_VALUES: usize = 1 << 16;

/// Run a convolution stage over its output rows, in row chunks on the
/// backend's pool when it has one. `f(rows, out)` fills `out` for output rows
/// `rows`. Every output depends only on its own taps, so chunking is
/// bit-identical to one serial call. About four chunks per thread, so faster
/// cores pick up the slack of slower ones.
fn by_rows<F>(
    kernels: &dyn KernelBackend,
    geom: Conv2dGeometry,
    out: &mut [f32],
    f: F,
) -> Result<()>
where
    F: Fn(Range<usize>, &mut [f32]) -> Result<()> + Sync,
{
    let out_h = geom.out_h();
    let row_len = out.len() / out_h.max(1);
    match kernels.cpu_thread_pool() {
        Some(pool) if out.len() >= PARALLEL_MIN_VALUES && out_h > 1 && row_len > 0 => {
            let chunk = out_h.div_ceil(pool.current_num_threads().max(1) * 4).max(1);
            pool.install(|| {
                out.par_chunks_mut(chunk * row_len)
                    .enumerate()
                    .try_for_each(|(i, o)| {
                        let r0 = i * chunk;
                        f(r0..r0 + o.len() / row_len, o)
                    })
            })
        }
        _ => f(0..out_h, out),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn pooled_subsample_is_bit_identical_to_serial() {
        // Real channel and frequency shapes, synthetic values; 200 mel frames is
        // enough for every channel chunk to be non-trivial.
        let c = SUBSAMPLE_CHANNELS;
        let k = SUBSAMPLE_KERNEL * SUBSAMPLE_KERNEL;
        let (frames, mel) = (200, 128);
        let d_model = 64;
        let flat = c * subsampled_frames(mel);
        let weights = SubsampleWeights {
            conv0_w: values(c * k, 1),
            conv0_b: values(c, 2),
            dw1_w: values(c * k, 3),
            dw1_b: values(c, 4),
            pw1_w: values(c * c, 5),
            pw1_b: values(c, 6),
            dw2_w: values(c * k, 7),
            dw2_b: values(c, 8),
            pw2_w: values(c * c, 9),
            pw2_b: values(c, 10),
            linear_w: LinearWeight::from(values(d_model * flat, 11)),
            linear_b: values(d_model, 12),
        };
        let features = ParakeetFeatures {
            frames,
            mel_bins: mel,
            values: values(frames * mel, 13),
        };
        let serial = ocelotl_kernels::CpuKernelBackend::scalar();
        let pooled = ocelotl_kernels::CpuKernelBackend::with_mode_and_threads(
            ocelotl_kernels::CpuKernelMode::Scalar,
            4,
        )
        .expect("4-thread backend");
        let a = subsample(&features, &weights, d_model, &serial).expect("serial");
        let b = subsample(&features, &weights, d_model, &pooled).expect("pooled");
        assert_eq!(a.frames, b.frames);
        assert_eq!(
            a.values, b.values,
            "channel-chunked subsample drifted from serial"
        );
    }
    #[test]
    fn subsampled_frames_matches_the_reference_encoder_length() {
        // The reference encoder reports T_enc = 138 for 1101 mel frames; the
        // chain is 1101 -> 551 -> 276 -> 138. Integer equality, never a
        // tolerance: a desynchronized time axis is exactly what this catches.
        assert_eq!(subsampled_frames(1101), 138);
        assert_eq!(subsampled_frames(76), 10);
        assert_eq!(subsampled_frames(12101), 1513);
        // Frequency takes the same path: 128 -> 64 -> 32 -> 16, and 256*16
        // = 4096 is the subsampler linear's input width.
        assert_eq!(subsampled_frames(128), 16);
        assert_eq!(SUBSAMPLE_CHANNELS * subsampled_frames(128), 4096);
    }
}
