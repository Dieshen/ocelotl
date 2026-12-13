//! Greedy token-and-duration transducer (TDT) decoding as one device operation.
//!
//! A TDT decoder is a stacked-LSTM prediction network and a joint network,
//! driven by a greedy loop whose next step depends on the last step's argmax.
//! Run from the host, every step is a round trip; on a GPU that is a sync per
//! step. [`crate::KernelBackend::place_transducer`] lets a backend keep the whole
//! loop on the device instead: the weights are placed once, and
//! [`DeviceTransducer::greedy`] runs the loop over a projected encoder output
//! and returns the steps.
//!
//! The loop semantics are the model's, not this module's: the reference is
//! `ocelotl_models::parakeet::decoder::greedy_decode`, and the device loop is
//! held to it step for step by the models crate's tests. This module only
//! fixes the shapes and the contract.

use ocelotl_core::{KernelError, OcelotlError, Result};

use crate::DeviceTensor;

fn kernel_err<S: Into<String>>(m: S) -> OcelotlError {
    OcelotlError::Kernel(KernelError {
        backend: "transducer".to_string(),
        message: m.into(),
    })
}

/// Sizes and loop rules of a TDT decoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransducerShape {
    /// Prediction-network width (LSTM hidden size and embedding width).
    pub pred_hidden: usize,
    /// Joint hidden width: the encoder projection and prediction projection.
    pub joint_hidden: usize,
    /// Token classes including blank; the joint head is `vocab + durations` wide.
    pub vocab: usize,
    /// Frames advanced per duration class.
    pub durations: Vec<usize>,
    pub blank: u32,
    /// Emissions at one time index before time is forced forward.
    pub max_tokens_per_step: usize,
    /// Hard stop on loop iterations.
    pub max_steps: usize,
}

impl TransducerShape {
    pub fn joint_width(&self) -> usize {
        self.vocab + self.durations.len()
    }
}

/// One LSTM layer, PyTorch layout: `[4*hidden][in]` weights, gates i, f, g, o.
#[derive(Debug, Clone, Copy)]
pub struct LstmLayerRef<'a> {
    pub weight_ih: &'a [f32],
    pub weight_hh: &'a [f32],
    pub bias_ih: &'a [f32],
    pub bias_hh: &'a [f32],
}

/// The decoder's weights in f32, borrowed for placement.
#[derive(Debug, Clone)]
pub struct TransducerWeights<'a> {
    /// `[vocab][pred_hidden]`; the blank row is the start-of-sequence input.
    pub embedding: &'a [f32],
    pub layers: Vec<LstmLayerRef<'a>>,
    /// `[joint_hidden][pred_hidden]` + bias.
    pub pred_proj_w: &'a [f32],
    pub pred_proj_b: &'a [f32],
    /// `[joint_width][joint_hidden]` + bias.
    pub head_w: &'a [f32],
    pub head_b: &'a [f32],
}

impl TransducerWeights<'_> {
    /// Fail unless every tensor has the length `shape` implies.
    pub fn validate(&self, shape: &TransducerShape) -> Result<()> {
        let (h, jh, w) = (shape.pred_hidden, shape.joint_hidden, shape.joint_width());
        if h == 0 || jh == 0 || shape.vocab == 0 || shape.durations.is_empty() {
            return Err(kernel_err(format!("empty transducer shape {shape:?}")));
        }
        if self.layers.is_empty() {
            return Err(kernel_err("transducer has no LSTM layers"));
        }
        if shape.blank as usize >= shape.vocab {
            return Err(kernel_err(format!(
                "blank {} outside the vocabulary of {}",
                shape.blank, shape.vocab
            )));
        }
        let mut checks = vec![
            ("embedding", self.embedding.len(), shape.vocab * h),
            ("pred_proj_w", self.pred_proj_w.len(), jh * h),
            ("pred_proj_b", self.pred_proj_b.len(), jh),
            ("head_w", self.head_w.len(), w * jh),
            ("head_b", self.head_b.len(), w),
        ];
        for l in &self.layers {
            checks.extend([
                ("weight_ih", l.weight_ih.len(), 4 * h * h),
                ("weight_hh", l.weight_hh.len(), 4 * h * h),
                ("bias_ih", l.bias_ih.len(), 4 * h),
                ("bias_hh", l.bias_hh.len(), 4 * h),
            ]);
        }
        for (name, got, want) in checks {
            if got != want {
                return Err(kernel_err(format!(
                    "transducer {name} has {got} values, expected {want}"
                )));
            }
        }
        Ok(())
    }
}

/// One loop iteration, as the reference records it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransducerStep {
    pub frame: usize,
    pub prev_token: u32,
    pub token: u32,
    pub duration_index: usize,
    pub duration: usize,
}

/// What a device greedy loop returns.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TransducerOutput {
    pub tokens: Vec<u32>,
    pub frames: Vec<usize>,
    pub steps: Vec<TransducerStep>,
    pub prednet_evals: usize,
}

/// A placed decoder that runs the greedy loop on its device.
pub trait DeviceTransducer: Send + Sync {
    /// Decode `encoder_projected`, `[frames][joint_hidden]` already through
    /// the joint's encoder projection (bias included), resident on the same
    /// device.
    fn greedy(&self, encoder_projected: &DeviceTensor, frames: usize) -> Result<TransducerOutput>;
}
