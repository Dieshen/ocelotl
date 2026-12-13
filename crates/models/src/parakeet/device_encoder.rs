//! The Parakeet Conformer stack, device-resident.
//!
//! The same block as [`super::encoder::block_forward`], expressed in the
//! backend's device operations so a GPU backend keeps every intermediate on the
//! device: one upload of the subsampled frames and the position table, 24
//! blocks, one readback. Weights are placed once by [`DeviceEncoder::place`].
//!
//! This is a second implementation of the encoder. It is held to the first by
//! `tests::device_encoder_on_the_cpu_backend_matches_the_cpu_encoder`, which
//! runs it through the CPU backend's trait defaults on random weights, and by
//! the GPU parity test against the CPU encoder on the real checkpoint.

use std::sync::Arc;

use ocelotl_core::Result;
use ocelotl_kernels::conformer::RelPosAttentionShape;
use ocelotl_kernels::{DeviceLinear, DeviceTensor, KernelBackend};

use super::encoder::{BN_EPS, BlockWeights, CONV_KERNEL, EncoderShape, LN_EPS, rel_pos_table};

/// A LayerNorm's weight and bias, placed.
struct Norm {
    weight: DeviceTensor,
    bias: DeviceTensor,
}

/// One block's weights, placed on the encoder's backend.
struct DeviceBlock {
    norm_ff1: Norm,
    ff1_l1: DeviceLinear,
    ff1_l2: DeviceLinear,
    norm_attn: Norm,
    q_proj: DeviceLinear,
    k_proj: DeviceLinear,
    v_proj: DeviceLinear,
    o_proj: DeviceLinear,
    pos_proj: DeviceLinear,
    bias_u: DeviceTensor,
    bias_v: DeviceTensor,
    norm_conv: Norm,
    pw1: DeviceLinear,
    dw: DeviceTensor,
    /// Inference BatchNorm folded to `y*scale + shift`, exactly as
    /// `batch_norm_inference` computes it.
    bn_scale: DeviceTensor,
    bn_shift: DeviceTensor,
    pw2: DeviceLinear,
    norm_ff2: Norm,
    ff2_l1: DeviceLinear,
    ff2_l2: DeviceLinear,
    norm_out: Norm,
}

/// The Conformer stack with its weights placed on one backend.
pub struct DeviceEncoder {
    backend: Arc<dyn KernelBackend>,
    shape: EncoderShape,
    blocks: Vec<DeviceBlock>,
}

impl std::fmt::Debug for DeviceEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceEncoder")
            .field("backend", &self.backend.name())
            .field("blocks", &self.blocks.len())
            .field("linear_kind", &self.linear_kind())
            .finish()
    }
}

impl DeviceEncoder {
    /// Place every block's weights on `backend`, once.
    pub fn place(
        blocks: &[BlockWeights],
        shape: EncoderShape,
        backend: Arc<dyn KernelBackend>,
    ) -> Result<Self> {
        let (d, ffn) = (shape.d_model, shape.ffn);
        let b = backend.as_ref();
        let up = |v: &[f32]| b.upload(v);
        let norm = |w: &[f32], bias: &[f32]| -> Result<Norm> {
            Ok(Norm {
                weight: up(w)?,
                bias: up(bias)?,
            })
        };
        let placed = blocks
            .iter()
            .map(|w| {
                let bn_scale: Vec<f32> = (0..d)
                    .map(|c| w.bn_w[c] / (w.bn_var[c] + BN_EPS).sqrt())
                    .collect();
                let bn_shift: Vec<f32> = (0..d)
                    .map(|c| w.bn_b[c] - w.bn_mean[c] * bn_scale[c])
                    .collect();
                Ok(DeviceBlock {
                    norm_ff1: norm(&w.norm_ff1_w, &w.norm_ff1_b)?,
                    ff1_l1: b.place_linear(&w.ff1_l1, ffn, d)?,
                    ff1_l2: b.place_linear(&w.ff1_l2, d, ffn)?,
                    norm_attn: norm(&w.norm_attn_w, &w.norm_attn_b)?,
                    q_proj: b.place_linear(&w.q_proj, d, d)?,
                    k_proj: b.place_linear(&w.k_proj, d, d)?,
                    v_proj: b.place_linear(&w.v_proj, d, d)?,
                    o_proj: b.place_linear(&w.o_proj, d, d)?,
                    pos_proj: b.place_linear(&w.pos_proj, d, d)?,
                    bias_u: up(&w.bias_u)?,
                    bias_v: up(&w.bias_v)?,
                    norm_conv: norm(&w.norm_conv_w, &w.norm_conv_b)?,
                    pw1: b.place_linear(&w.pw1, 2 * d, d)?,
                    dw: up(&w.dw)?,
                    bn_scale: up(&bn_scale)?,
                    bn_shift: up(&bn_shift)?,
                    pw2: b.place_linear(&w.pw2, d, d)?,
                    norm_ff2: norm(&w.norm_ff2_w, &w.norm_ff2_b)?,
                    ff2_l1: b.place_linear(&w.ff2_l1, ffn, d)?,
                    ff2_l2: b.place_linear(&w.ff2_l2, d, ffn)?,
                    norm_out: norm(&w.norm_out_w, &w.norm_out_b)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            backend,
            shape,
            blocks: placed,
        })
    }

    /// How the linears were placed, for example `gpu-f16-cmma` or `host`.
    pub fn linear_kind(&self) -> &'static str {
        self.blocks
            .first()
            .map_or(DeviceLinear::HOST, |b| b.q_proj.kind())
    }

    /// Run the stack over `x = [rows][d_model]` and return the encoder output.
    pub fn encode(&self, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        self.encode_device(self.backend.upload(x)?, rows)
    }

    /// [`Self::encode`] for an input already on this encoder's backend, such
    /// as the device subsampler's output, so it is never read back in between.
    pub fn encode_device(&self, x: DeviceTensor, rows: usize) -> Result<Vec<f32>> {
        let out = self.encode_resident(x, rows)?.to_host_owned()?;
        debug_assert_eq!(out.len(), rows * self.shape.d_model);
        Ok(out)
    }

    /// [`Self::encode_device`] without the readback: the encoder output stays
    /// on the device for a device decoder.
    pub fn encode_resident(&self, mut x: DeviceTensor, rows: usize) -> Result<DeviceTensor> {
        let k = self.backend.as_ref();
        let d = self.shape.d_model;
        if x.len() != rows * d {
            return Err(ocelotl_core::OcelotlError::Runtime(
                ocelotl_core::RuntimeError {
                    message: format!(
                        "device encoder input has {} values, expected {rows}x{d}",
                        x.len()
                    ),
                },
            ));
        }
        let pos = k.upload(&rel_pos_table(rows, self.shape)?)?;
        for block in &self.blocks {
            x = self.block(block, x, rows, &pos)?;
        }
        Ok(x)
    }

    fn layer_norm(&self, x: &DeviceTensor, rows: usize, n: &Norm) -> Result<DeviceTensor> {
        let k = self.backend.as_ref();
        let out = k.alloc(rows * self.shape.d_model)?;
        k.layer_norm_d(
            x,
            rows,
            self.shape.d_model,
            &n.weight,
            &n.bias,
            LN_EPS,
            &out,
        )?;
        Ok(out)
    }

    fn linear(&self, x: &DeviceTensor, rows: usize, w: &DeviceLinear) -> Result<DeviceTensor> {
        let k = self.backend.as_ref();
        let out = k.alloc(rows * w.out_features())?;
        k.linear_placed_d(x, rows, w, None, &out)?;
        Ok(out)
    }

    fn feed_forward(
        &self,
        x: &DeviceTensor,
        rows: usize,
        l1: &DeviceLinear,
        l2: &DeviceLinear,
    ) -> Result<DeviceTensor> {
        let hidden = self.linear(x, rows, l1)?;
        self.backend.silu_inplace_d(&hidden)?;
        self.linear(&hidden, rows, l2)
    }

    /// One block, consuming `x` and returning the block output.
    fn block(
        &self,
        w: &DeviceBlock,
        x: DeviceTensor,
        rows: usize,
        pos: &DeviceTensor,
    ) -> Result<DeviceTensor> {
        let k = self.backend.as_ref();
        let (d, s) = (self.shape.d_model, self.shape);

        let norm = self.layer_norm(&x, rows, &w.norm_ff1)?;
        let ff1 = self.feed_forward(&norm, rows, &w.ff1_l1, &w.ff1_l2)?;
        k.add_scaled_inplace_d(&x, &ff1, 0.5)?;

        let norm = self.layer_norm(&x, rows, &w.norm_attn)?;
        let q = self.linear(&norm, rows, &w.q_proj)?;
        let kk = self.linear(&norm, rows, &w.k_proj)?;
        let v = self.linear(&norm, rows, &w.v_proj)?;
        let p = self.linear(pos, 2 * rows - 1, &w.pos_proj)?;
        let context = k.alloc(rows * d)?;
        k.relpos_attention_d(
            &q,
            &kk,
            &v,
            &p,
            &w.bias_u,
            &w.bias_v,
            RelPosAttentionShape {
                rows,
                heads: s.heads,
                head_dim: s.head_dim,
                scale: 1.0 / (s.head_dim as f32).sqrt(),
            },
            &context,
        )?;
        let attn = self.linear(&context, rows, &w.o_proj)?;
        k.add_scaled_inplace_d(&x, &attn, 1.0)?;

        let norm = self.layer_norm(&x, rows, &w.norm_conv)?;
        let wide = self.linear(&norm, rows, &w.pw1)?;
        let gated = k.alloc(rows * d)?;
        k.glu_d(&wide, rows, d, &gated)?;
        let conv = k.alloc(rows * d)?;
        k.depthwise_affine_silu_d(
            &gated,
            rows,
            d,
            &w.dw,
            CONV_KERNEL,
            &w.bn_scale,
            &w.bn_shift,
            &conv,
        )?;
        let cv = self.linear(&conv, rows, &w.pw2)?;
        k.add_scaled_inplace_d(&x, &cv, 1.0)?;

        let norm = self.layer_norm(&x, rows, &w.norm_ff2)?;
        let ff2 = self.feed_forward(&norm, rows, &w.ff2_l1, &w.ff2_l2)?;
        k.add_scaled_inplace_d(&x, &ff2, 0.5)?;

        self.layer_norm(&x, rows, &w.norm_out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parakeet::encoder::encode;
    use ocelotl_kernels::{CpuKernelBackend, LinearWeight};

    fn data(len: usize, seed: u32, amp: f32, offset: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s as f32 / u32::MAX as f32) * 2.0 - 1.0) * amp + offset
            })
            .collect()
    }

    /// Random weights with every tensor distinct, so a field wired to the
    /// wrong operation changes the output.
    fn block(shape: EncoderShape, seed: u32) -> BlockWeights {
        let (d, ffn) = (shape.d_model, shape.ffn);
        let mut n = seed * 100;
        let mut v = |len: usize, amp: f32, offset: f32| {
            n += 1;
            data(len, n, amp, offset)
        };
        let lin = |v: Vec<f32>| LinearWeight::F32(v);
        let sd = 1.0 / (d as f32).sqrt();
        let sf = 1.0 / (ffn as f32).sqrt();
        BlockWeights {
            norm_ff1_w: v(d, 0.2, 1.0),
            norm_ff1_b: v(d, 0.1, 0.0),
            ff1_l1: lin(v(ffn * d, sd, 0.0)),
            ff1_l2: lin(v(d * ffn, sf, 0.0)),
            norm_attn_w: v(d, 0.2, 1.0),
            norm_attn_b: v(d, 0.1, 0.0),
            q_proj: lin(v(d * d, sd, 0.0)),
            k_proj: lin(v(d * d, sd, 0.0)),
            v_proj: lin(v(d * d, sd, 0.0)),
            o_proj: lin(v(d * d, sd, 0.0)),
            pos_proj: lin(v(d * d, sd, 0.0)),
            bias_u: v(d, 0.3, 0.0),
            bias_v: v(d, 0.3, 0.0),
            norm_conv_w: v(d, 0.2, 1.0),
            norm_conv_b: v(d, 0.1, 0.0),
            pw1: lin(v(2 * d * d, sd, 0.0)),
            dw: v(d * CONV_KERNEL, 0.3, 0.0),
            bn_mean: v(d, 0.2, 0.0),
            // Small variances, so the BatchNorm epsilon (1e-5) moves the output:
            // a fold that drops it must fail this test.
            bn_var: v(d, 5e-5, 1e-4),
            bn_w: v(d, 0.2, 1.0),
            bn_b: v(d, 0.1, 0.0),
            pw2: lin(v(d * d, sd, 0.0)),
            norm_ff2_w: v(d, 0.2, 1.0),
            norm_ff2_b: v(d, 0.1, 0.0),
            ff2_l1: lin(v(ffn * d, sd, 0.0)),
            ff2_l2: lin(v(d * ffn, sf, 0.0)),
            norm_out_w: v(d, 0.2, 1.0),
            norm_out_b: v(d, 0.1, 0.0),
        }
    }

    #[test]
    fn device_encoder_on_the_cpu_backend_matches_the_cpu_encoder() {
        let shape = EncoderShape {
            d_model: 32,
            heads: 2,
            head_dim: 16,
            ffn: 64,
        };
        let blocks = vec![block(shape, 1), block(shape, 2), block(shape, 3)];
        for rows in [1, 7, 20] {
            let x = data(rows * shape.d_model, 99 + rows as u32, 1.0, 0.0);
            let mut want = x.clone();
            encode(&mut want, rows, shape, &blocks, &CpuKernelBackend::scalar()).unwrap();

            let backend: Arc<dyn KernelBackend> = Arc::new(CpuKernelBackend::scalar());
            let dev = DeviceEncoder::place(&blocks, shape, backend).unwrap();
            assert_eq!(dev.linear_kind(), DeviceLinear::HOST);
            let got = dev.encode(&x, rows).unwrap();

            let worst = got
                .iter()
                .zip(&want)
                .fold(0.0_f32, |m, (g, r)| m.max((g - r).abs()));
            let scale = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            assert!(
                scale > 0.5,
                "rows={rows}: output too small to test ({scale})"
            );
            // Same math in a different accumulation order (scalar attention
            // and folded BatchNorm vs GEMM attention and BN at inference).
            assert!(
                worst <= 1e-4 * scale,
                "rows={rows}: device encoder differs from the CPU encoder by {worst} (scale {scale})"
            );
        }
    }
}
