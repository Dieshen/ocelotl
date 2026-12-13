//! The Parakeet TDT decode, device-resident.
//!
//! [`DeviceDecoder::place`] asks the backend to place the prediction and joint
//! networks for a device greedy loop (`KernelBackend::place_transducer`). A
//! backend that cannot returns `None`, and the model keeps decoding on the host
//! with [`super::decoder::greedy_decode`].
//!
//! Everything is f32: the Q8_0 weights are dequantized once at placement, so
//! the device sees exactly the values the CPU kernels multiply by. The encoder
//! projection runs on the device too, in f32, so a window's encoder output is
//! never read back before decode.
//!
//! This is a second implementation of the greedy loop. It is held to
//! `greedy_decode` step for step (every `TdtStep`, not just the tokens) by the
//! GPU tests in `tests/parakeet_device_decoder_gpu.rs`.

use std::sync::Arc;

use ocelotl_core::Result;
use ocelotl_kernels::transducer::{
    DeviceTransducer, LstmLayerRef, TransducerShape, TransducerWeights,
};
use ocelotl_kernels::{DeviceTensor, KernelBackend};

use super::decoder::{
    ENC_HIDDEN, JOINT_HIDDEN, JointWeights, PRED_HIDDEN, PredNetWeights, TdtConfig, TdtDecode,
    TdtStep, VOCAB_SIZE,
};

/// A placed TDT decoder and the joint's encoder projection, on one backend.
pub struct DeviceDecoder {
    backend: Arc<dyn KernelBackend>,
    transducer: Box<dyn DeviceTransducer>,
    enc_proj_w: DeviceTensor,
    enc_proj_b: DeviceTensor,
}

impl std::fmt::Debug for DeviceDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceDecoder")
            .field("backend", &self.backend.name())
            .finish()
    }
}

impl DeviceDecoder {
    /// Place the decoder on `backend`, or `None` if it has no device loop.
    pub fn place(
        prednet: &PredNetWeights,
        joint: &JointWeights,
        config: TdtConfig,
        backend: Arc<dyn KernelBackend>,
    ) -> Result<Option<Self>> {
        let shape = TransducerShape {
            pred_hidden: PRED_HIDDEN,
            joint_hidden: JOINT_HIDDEN,
            vocab: VOCAB_SIZE,
            durations: config.durations.to_vec(),
            blank: config.blank,
            max_tokens_per_step: config.max_tokens_per_step,
            max_steps: config.max_steps,
        };
        let layers: Vec<[Vec<f32>; 2]> = prednet
            .layers
            .iter()
            .map(|l| [l.weight_ih.to_f32(), l.weight_hh.to_f32()])
            .collect();
        let (pred_w, head_w) = (joint.pred_proj_w.to_f32(), joint.head_w.to_f32());
        let weights = TransducerWeights {
            embedding: &prednet.embedding,
            layers: layers
                .iter()
                .zip(&prednet.layers)
                .map(|([ih, hh], l)| LstmLayerRef {
                    weight_ih: ih,
                    weight_hh: hh,
                    bias_ih: &l.bias_ih,
                    bias_hh: &l.bias_hh,
                })
                .collect(),
            pred_proj_w: &pred_w,
            pred_proj_b: &joint.pred_proj_b,
            head_w: &head_w,
            head_b: &joint.head_b,
        };
        let Some(transducer) = backend.place_transducer(&shape, &weights)? else {
            return Ok(None);
        };
        let enc_proj_w = backend.upload(&joint.enc_proj_w.to_f32())?;
        let enc_proj_b = backend.upload(&joint.enc_proj_b)?;
        Ok(Some(Self {
            backend,
            transducer,
            enc_proj_w,
            enc_proj_b,
        }))
    }

    /// Decode an encoder output `[frames][ENC_HIDDEN]` resident on this
    /// decoder's backend.
    pub fn decode(&self, hidden: &DeviceTensor, frames: usize) -> Result<TdtDecode> {
        let k = self.backend.as_ref();
        let projected = k.alloc(frames * JOINT_HIDDEN)?;
        k.linear_d(
            hidden,
            frames,
            ENC_HIDDEN,
            &self.enc_proj_w,
            JOINT_HIDDEN,
            Some(&self.enc_proj_b),
            &projected,
        )?;
        let out = self.transducer.greedy(&projected, frames)?;
        Ok(TdtDecode {
            tokens: out.tokens,
            frames: out.frames,
            steps: out
                .steps
                .into_iter()
                .map(|s| TdtStep {
                    frame: s.frame,
                    prev_token: s.prev_token,
                    token: s.token,
                    duration_index: s.duration_index,
                    duration: s.duration,
                })
                .collect(),
            prednet_evals: out.prednet_evals,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parakeet::decoder::LstmLayerWeights;
    use ocelotl_kernels::{CpuKernelBackend, LinearWeight};

    #[test]
    fn a_backend_without_a_device_loop_places_nothing() {
        let h = PRED_HIDDEN;
        let prednet = PredNetWeights {
            embedding: vec![0.0; VOCAB_SIZE * h],
            layers: (0..2)
                .map(|_| LstmLayerWeights {
                    weight_ih: LinearWeight::from(vec![0.0; 4 * h * h]),
                    weight_hh: LinearWeight::from(vec![0.0; 4 * h * h]),
                    bias_ih: vec![0.0; 4 * h],
                    bias_hh: vec![0.0; 4 * h],
                })
                .collect(),
        };
        let w = super::super::decoder::JOINT_WIDTH;
        let joint = JointWeights {
            enc_proj_w: LinearWeight::from(vec![0.0; JOINT_HIDDEN * ENC_HIDDEN]),
            enc_proj_b: vec![0.0; JOINT_HIDDEN],
            pred_proj_w: LinearWeight::from(vec![0.0; JOINT_HIDDEN * h]),
            pred_proj_b: vec![0.0; JOINT_HIDDEN],
            head_w: LinearWeight::from(vec![0.0; w * JOINT_HIDDEN]),
            head_b: vec![0.0; w],
        };
        let backend: Arc<dyn KernelBackend> = Arc::new(CpuKernelBackend::scalar());
        let placed = DeviceDecoder::place(&prednet, &joint, TdtConfig::default(), backend).unwrap();
        assert!(placed.is_none());
    }
}
