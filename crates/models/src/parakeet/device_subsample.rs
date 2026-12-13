//! The Parakeet subsampler, device-resident.
//!
//! The same computation as [`super::subsample::subsample`], expressed in the
//! backend's device operations so a GPU backend takes the mel features in one
//! upload and hands the encoder its input without a readback.
//!
//! **Layout.** Everything stays channel-last, `[time][freq][channel]`, unlike
//! the channel-first CPU path. That makes each `1x1` convolution a plain
//! `[pixels][256] x [256][256]^T` linear, and it moves the one layout decision
//! the CPU path makes at the end (flatten per timestep, channel-major, see the
//! module docs of [`super::subsample`]) into the placed weight instead: the
//! final linear's input columns are permuted once, at placement, from
//! `c*F + f` to `f*256 + c`, so the device rows `[t][f][c]` feed it directly.
//!
//! This is a second implementation of the subsampler. It is held to the first
//! by `tests::device_subsampler_on_the_cpu_backend_matches_subsample`, and by
//! the GPU parity test on the real checkpoint.

use std::sync::Arc;

use ocelotl_core::{OcelotlError, Result, RuntimeError};
use ocelotl_kernels::conv_cl::Conv2dGeometry;
use ocelotl_kernels::{DeviceLinear, DeviceTensor, KernelBackend, LinearWeight};

use super::audio::ParakeetFeatures;
use super::subsample::{
    SUBSAMPLE_CHANNELS, SUBSAMPLE_KERNEL, SUBSAMPLE_PADDING, SUBSAMPLE_STRIDE, SubsampleWeights,
    subsampled_frames,
};

fn rt<S: Into<String>>(m: S) -> OcelotlError {
    OcelotlError::Runtime(RuntimeError { message: m.into() })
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

/// A per-channel convolution's weight and bias, placed.
struct Conv {
    weight: DeviceTensor,
    bias: DeviceTensor,
}

/// A placed linear and its bias.
struct Linear {
    weight: DeviceLinear,
    bias: DeviceTensor,
}

/// The subsampler with its weights placed on one backend.
pub struct DeviceSubsampler {
    backend: Arc<dyn KernelBackend>,
    mel_bins: usize,
    d_model: usize,
    conv0: Conv,
    dw1: Conv,
    pw1: Linear,
    dw2: Conv,
    pw2: Linear,
    out: Linear,
}

impl std::fmt::Debug for DeviceSubsampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSubsampler")
            .field("backend", &self.backend.name())
            .field("mel_bins", &self.mel_bins)
            .field("linear_kind", &self.out.weight.kind())
            .finish()
    }
}

/// Permute a `[out][c*freq + f]` linear's input columns to `[out][f*c_count + c]`.
fn columns_to_freq_major(
    weight: &LinearWeight,
    out_features: usize,
    channels: usize,
    freq: usize,
) -> LinearWeight {
    let src = weight.to_f32();
    let inp = channels * freq;
    let mut dst = vec![0.0_f32; out_features * inp];
    for (d, s) in dst.chunks_exact_mut(inp).zip(src.chunks_exact(inp)) {
        for c in 0..channels {
            for f in 0..freq {
                d[f * channels + c] = s[c * freq + f];
            }
        }
    }
    LinearWeight::F32(dst)
}

impl DeviceSubsampler {
    /// Place the subsampler's weights on `backend`, once, for `mel_bins`-wide
    /// features.
    pub fn place(
        weights: &SubsampleWeights,
        mel_bins: usize,
        d_model: usize,
        backend: Arc<dyn KernelBackend>,
    ) -> Result<Self> {
        let c = SUBSAMPLE_CHANNELS;
        let freq = subsampled_frames(mel_bins);
        weights
            .linear_w
            .check_shape("subsample linear weight", d_model, c * freq)?;
        let b = backend.as_ref();
        let conv = |w: &[f32], bias: &[f32]| -> Result<Conv> {
            Ok(Conv {
                weight: b.upload(w)?,
                bias: b.upload(bias)?,
            })
        };
        let pointwise = |w: &[f32], bias: &[f32]| -> Result<Linear> {
            Ok(Linear {
                weight: b.place_linear(&LinearWeight::F32(w.to_vec()), c, c)?,
                bias: b.upload(bias)?,
            })
        };
        let out = Linear {
            weight: b.place_linear(
                &columns_to_freq_major(&weights.linear_w, d_model, c, freq),
                d_model,
                c * freq,
            )?,
            bias: b.upload(&weights.linear_b)?,
        };
        Ok(Self {
            conv0: conv(&weights.conv0_w, &weights.conv0_b)?,
            dw1: conv(&weights.dw1_w, &weights.dw1_b)?,
            pw1: pointwise(&weights.pw1_w, &weights.pw1_b)?,
            dw2: conv(&weights.dw2_w, &weights.dw2_b)?,
            pw2: pointwise(&weights.pw2_w, &weights.pw2_b)?,
            out,
            backend,
            mel_bins,
            d_model,
        })
    }

    /// The backend the weights live on.
    pub fn backend(&self) -> &Arc<dyn KernelBackend> {
        &self.backend
    }

    /// Subsample `features` and return the encoder input `[frames][d_model]`,
    /// still on the device, with its frame count.
    pub fn run(&self, features: &ParakeetFeatures) -> Result<(DeviceTensor, usize)> {
        if features.mel_bins != self.mel_bins {
            return Err(rt(format!(
                "device subsampler was placed for {} mel bins, got {}",
                self.mel_bins, features.mel_bins
            )));
        }
        let k = self.backend.as_ref();
        let c = SUBSAMPLE_CHANNELS;
        let time = features.frames;

        // Stage 1 reads the mel-major features `[mel][frame]` through swapped
        // strides: the convolution's rows are frames (TIME), its columns mel
        // bins (FREQUENCY), the axis order the CPU path's transpose makes.
        let g1 = geometry(time, self.mel_bins);
        let x = k.upload(&features.values)?;
        let s1 = k.alloc(g1.out_h() * g1.out_w() * c)?;
        k.conv2d_single_channel_cl_d(
            &x,
            1,
            time,
            g1,
            c,
            &self.conv0.weight,
            &self.conv0.bias,
            true,
            &s1,
        )?;

        let g2 = geometry(g1.out_h(), g1.out_w());
        let s2 = self.depthwise_pointwise(&s1, g2, &self.dw1, &self.pw1)?;
        let g3 = geometry(g2.out_h(), g2.out_w());
        let s3 = self.depthwise_pointwise(&s2, g3, &self.dw2, &self.pw2)?;

        // `[t][f][c]` rows are already the permuted linear's input.
        let frames = g3.out_h();
        let out = k.alloc(frames * self.d_model)?;
        k.linear_placed_d(&s3, frames, &self.out.weight, Some(&self.out.bias), &out)?;
        Ok((out, frames))
    }

    /// Depthwise stride-2 conv, then a `1x1` conv with bias and ReLU.
    fn depthwise_pointwise(
        &self,
        x: &DeviceTensor,
        g: Conv2dGeometry,
        dw: &Conv,
        pw: &Linear,
    ) -> Result<DeviceTensor> {
        let k = self.backend.as_ref();
        let c = SUBSAMPLE_CHANNELS;
        let pixels = g.out_h() * g.out_w();
        let d = k.alloc(pixels * c)?;
        k.depthwise_conv2d_cl_d(x, g, c, &dw.weight, &dw.bias, &d)?;
        let p = k.alloc(pixels * c)?;
        k.linear_placed_d(&d, pixels, &pw.weight, Some(&pw.bias), &p)?;
        k.relu_inplace_d(&p)?;
        Ok(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parakeet::subsample::subsample;
    use ocelotl_kernels::CpuKernelBackend;

    fn values(len: usize, seed: u32, amp: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s as f32 / u32::MAX as f32) * 2.0 - 1.0) * amp
            })
            .collect()
    }

    fn weights(mel: usize, d_model: usize) -> SubsampleWeights {
        let c = SUBSAMPLE_CHANNELS;
        let k = SUBSAMPLE_KERNEL * SUBSAMPLE_KERNEL;
        let flat = c * subsampled_frames(mel);
        // Amplitudes keep every stage's output O(1), so a mistake anywhere
        // moves the output rather than vanishing under one large term.
        SubsampleWeights {
            conv0_w: values(c * k, 1, 0.5),
            conv0_b: values(c, 2, 0.2),
            dw1_w: values(c * k, 3, 0.5),
            dw1_b: values(c, 4, 0.2),
            pw1_w: values(c * c, 5, 1.0 / 16.0),
            pw1_b: values(c, 6, 0.2),
            dw2_w: values(c * k, 7, 0.5),
            dw2_b: values(c, 8, 0.2),
            pw2_w: values(c * c, 9, 1.0 / 16.0),
            pw2_b: values(c, 10, 0.2),
            linear_w: LinearWeight::F32(values(d_model * flat, 11, 1.0 / 16.0)),
            linear_b: values(d_model, 12, 0.2),
        }
    }

    #[test]
    fn device_subsampler_on_the_cpu_backend_matches_subsample() {
        let (mel, d_model) = (128, 48);
        let w = weights(mel, d_model);
        let cpu = CpuKernelBackend::scalar();
        let backend: Arc<dyn KernelBackend> = Arc::new(CpuKernelBackend::scalar());
        let dev = DeviceSubsampler::place(&w, mel, d_model, backend).unwrap();
        // 76 frames is the smallest real window shape in the fixtures (10
        // subsampled frames); 37 is odd at every stage.
        for frames in [76, 37] {
            let features = ParakeetFeatures {
                frames,
                mel_bins: mel,
                values: values(frames * mel, 13 + frames as u32, 2.0),
            };
            let want = subsample(&features, &w, d_model, &cpu).unwrap();
            let (got, got_frames) = dev.run(&features).unwrap();
            assert_eq!(got_frames, want.frames, "frames={frames}");
            let got = got.to_host_owned().unwrap();
            let scale = want.values.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            let worst = got
                .iter()
                .zip(&want.values)
                .fold(0.0_f32, |m, (g, r)| m.max((g - r).abs()));
            assert!(scale > 0.5, "frames={frames}: output too small ({scale})");
            // Same f32 math; only the summation order differs (im2col GEMM vs
            // direct taps, and the permuted final linear).
            assert!(
                worst <= 1e-5 * scale,
                "frames={frames}: device subsampler differs by {worst} (scale {scale})"
            );
        }
    }

    #[test]
    fn device_subsampler_rejects_other_mel_widths() {
        let w = weights(128, 16);
        let backend: Arc<dyn KernelBackend> = Arc::new(CpuKernelBackend::scalar());
        assert!(DeviceSubsampler::place(&w, 80, 16, backend.clone()).is_err());
        let dev = DeviceSubsampler::place(&w, 128, 16, backend).unwrap();
        let features = ParakeetFeatures {
            frames: 20,
            mel_bins: 64,
            values: vec![0.0; 20 * 64],
        };
        assert!(dev.run(&features).is_err());
    }
}
