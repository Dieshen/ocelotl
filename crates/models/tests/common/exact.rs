//! A CPU backend that multiplies packed weights in f32: the reference for GPU models,
//! which do not round their inputs to 8 bits as llama.cpp's CPU and the usual kernels do.

use std::collections::BTreeMap;
use std::sync::Mutex;

use ocelotl_core::Result;
use ocelotl_kernels::bf16::{Bf16Activations, Bf16MatrixRef};
use ocelotl_kernels::cubecl_backend::GPU_F32_KIND;
use ocelotl_kernels::k_quant::{GgmlKQuantKind, GgmlKQuantMatrixRef};
use ocelotl_kernels::q8_0::{Q8_0Activations, Q8_0MatrixRef};
use ocelotl_kernels::{
    CpuKernelBackend, CubeClKernelBackend, KernelBackend, KernelContext, LinearWeight,
    RopeArithmetic,
};
use ocelotl_loader::{GgmlTensorType, GgufQuantizedRows, LoadedGgufKQuantTensorBytes};
use rayon::prelude::*;

/// The CPU backend with every weight matrix applied in f32, recording the
/// largest activation each matrix shape is given.
#[derive(Debug)]
pub struct ExactLinears {
    cpu: CpuKernelBackend,
    peaks: Mutex<BTreeMap<(usize, usize), f32>>,
    /// Round the layers in K-quants as the GPU does for a prompt.
    rounds: bool,
}

/// Whether prompts are rounded here: on CUDA, and on Vulkan and ROCm cards
/// without tensor cores.
pub fn should_round() -> bool {
    let small = LinearWeight::F32(vec![0.0; 256]);
    let gpu = CubeClKernelBackend::new_gpu(0);
    let kind = gpu.place_linear(&small, 16, 16).unwrap().kind();
    cfg!(feature = "cubecl-cuda")
        || cfg!(any(feature = "cubecl-vulkan", feature = "cubecl-hip")) && kind == GPU_F32_KIND
}

/// Which formats those are: not Q5_K on CUDA, where it fails the logit gate.
fn rounded_here(tensor_type: GgmlTensorType) -> bool {
    match tensor_type {
        GgmlTensorType::Q4K | GgmlTensorType::Q6K => true,
        GgmlTensorType::Q5K => !cfg!(feature = "cubecl-cuda"),
        _ => false,
    }
}

/// Inputs that share a scale.
const INPUT_GROUP: usize = if cfg!(feature = "cubecl-cuda") {
    64
} else {
    32
};

/// `values` to 8 bits and back, each `group` of them with one scale.
fn round_to_bytes(values: &mut [f32], group: usize) {
    for group in values.chunks_exact_mut(group) {
        let scale = group.iter().fold(0.0_f32, |m, v| m.max(v.abs())) / 127.0;
        if scale > 0.0 {
            for v in group {
                *v = (*v / scale).round() * scale;
            }
        }
    }
}

impl ExactLinears {
    pub fn new(cpu: CpuKernelBackend, rounds: bool) -> Self {
        Self {
            cpu,
            peaks: Mutex::default(),
            rounds,
        }
    }

    pub fn print_peaks(&self) {
        for ((inp, out), peak) in self.peaks.lock().unwrap().iter() {
            println!("largest activation into a {inp} -> {out} matrix: {peak:.1}");
        }
    }

    fn note_peak(&self, x: &[f32], shape: (usize, usize)) {
        let peak = x.par_iter().map(|v| v.abs()).reduce(|| 0.0, f32::max);
        let mut peaks = self.peaks.lock().unwrap();
        let entry = peaks.entry(shape).or_insert(0.0);
        *entry = entry.max(peak);
    }

    fn packed(
        &self,
        x: &[f32],
        rows: usize,
        (tensor_type, data): (GgmlTensorType, &[u8]),
        (width, outputs): (usize, usize),
        out: &mut [f32],
    ) -> Result<()> {
        self.note_peak(x, (width, outputs));
        let weights = GgufQuantizedRows::new(LoadedGgufKQuantTensorBytes {
            name: "w".into(),
            shape: vec![width, outputs],
            tensor_type,
            data: data.to_vec(),
        })?;
        // The output matrix, wider than any layer's, is not rounded.
        let rounds = self.rounds && outputs < 100_000 && rounded_here(tensor_type);
        let mut x = x.to_vec();
        if rounds {
            round_to_bytes(&mut x, INPUT_GROUP);
        }
        // One output feature per task, transposed into `out` afterwards.
        let columns: Vec<f32> = (0..outputs)
            .into_par_iter()
            .map(|o| {
                let mut w = Vec::with_capacity(width);
                weights.dequantize_row_into(o, &mut w)?;
                if rounds {
                    round_to_bytes(&mut w, 256);
                }
                Ok(x.chunks_exact(width)
                    .map(|row| dot(row, &w))
                    .collect::<Vec<_>>())
            })
            .collect::<Result<Vec<_>>>()?
            .concat();
        out.par_chunks_mut(outputs)
            .enumerate()
            .for_each(|(r, dst)| {
                for (o, d) in dst.iter_mut().enumerate() {
                    *d = columns[o * rows + r];
                }
            });
        Ok(())
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; 16];
    for (a, b) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        for i in 0..16 {
            lanes[i] += a[i] * b[i];
        }
    }
    lanes.iter().sum()
}

#[allow(clippy::too_many_arguments)]
impl KernelBackend for ExactLinears {
    fn name(&self) -> &'static str {
        "cpu-exact-linears"
    }
    fn context(&self) -> &KernelContext {
        self.cpu.context()
    }
    fn cpu_thread_pool(&self) -> Option<&rayon::ThreadPool> {
        self.cpu.cpu_thread_pool()
    }
    fn linear_q8_k_k_quant(
        &self,
        x: &[f32],
        rows: usize,
        m: GgmlKQuantMatrixRef<'_>,
        out: &mut [f32],
    ) -> Result<()> {
        let tensor_type = match m.kind {
            GgmlKQuantKind::Q4K => GgmlTensorType::Q4K,
            GgmlKQuantKind::Q5K => GgmlTensorType::Q5K,
            GgmlKQuantKind::Q6K => GgmlTensorType::Q6K,
        };
        let shape = (m.input_features, m.output_features);
        self.packed(x, rows, (tensor_type, m.data), shape, out)
    }
    fn linear_q8_0(
        &self,
        x: &[f32],
        rows: usize,
        m: Q8_0MatrixRef<'_>,
        _: Q8_0Activations,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) -> Result<()> {
        assert!(bias.is_none(), "no model here has biases");
        let shape = (m.input_features, m.output_features);
        self.packed(x, rows, (GgmlTensorType::Q8_0, m.data), shape, out)
    }
    fn linear_bf16(
        &self,
        x: &[f32],
        rows: usize,
        m: Bf16MatrixRef<'_>,
        _: Bf16Activations,
        out: &mut [f32],
    ) -> Result<()> {
        self.cpu.linear_bf16(x, rows, m, Bf16Activations::F32, out)
    }
    fn linear_out_by_in(
        &self,
        x: &[f32],
        rows: usize,
        in_features: usize,
        w: &[f32],
        out_features: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) -> Result<()> {
        self.note_peak(x, (in_features, out_features));
        self.cpu
            .linear_out_by_in(x, rows, in_features, w, out_features, bias, out)
    }
    fn matmul(
        &self,
        a: &[f32],
        a_shape: (usize, usize),
        b: &[f32],
        b_shape: (usize, usize),
        out: &mut [f32],
    ) -> Result<()> {
        self.note_peak(a, b_shape);
        self.cpu.matmul(a, a_shape, b, b_shape, out)
    }
    fn scaled_dot_product_attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq: usize,
        nq: usize,
        nkv: usize,
        hd: usize,
        out: &mut [f32],
    ) -> Result<()> {
        self.cpu
            .scaled_dot_product_attention(q, k, v, seq, nq, nkv, hd, out)
    }
    fn scaled_dot_product_attention_with_scale(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq: usize,
        nq: usize,
        nkv: usize,
        hd: usize,
        scale: f32,
        out: &mut [f32],
    ) -> Result<()> {
        self.cpu
            .scaled_dot_product_attention_with_scale(q, k, v, seq, nq, nkv, hd, scale, out)
    }
    fn scaled_dot_product_attention_windowed_with_scale(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq: usize,
        nq: usize,
        nkv: usize,
        hd: usize,
        window: usize,
        scale: f32,
        out: &mut [f32],
    ) -> Result<()> {
        self.cpu.scaled_dot_product_attention_windowed_with_scale(
            q, k, v, seq, nq, nkv, hd, window, scale, out,
        )
    }
    fn scaled_dot_product_attention_incremental(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq: usize,
        nq: usize,
        nkv: usize,
        hd: usize,
        out: &mut [f32],
    ) -> Result<()> {
        self.cpu
            .scaled_dot_product_attention_incremental(q, k, v, seq, nq, nkv, hd, out)
    }
    fn rope_apply_inplace_with_arithmetic(
        &self,
        x: &mut [f32],
        hd: usize,
        pos: usize,
        theta: f32,
        factors: Option<&[f32]>,
        arithmetic: RopeArithmetic,
    ) -> Result<()> {
        self.cpu
            .rope_apply_inplace_with_arithmetic(x, hd, pos, theta, factors, arithmetic)
    }
    fn rope_apply_inplace(&self, x: &mut [f32], hd: usize, pos: usize, theta: f32) -> Result<()> {
        self.cpu.rope_apply_inplace(x, hd, pos, theta)
    }
    fn rmsnorm(
        &self,
        x: &[f32],
        rows: usize,
        hidden: usize,
        w: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> Result<()> {
        self.cpu.rmsnorm(x, rows, hidden, w, eps, out)
    }
    fn mlp_gated_silu(
        &self,
        _: &[f32],
        _: usize,
        _: usize,
        _: usize,
        _: &[f32],
        _: &[f32],
        _: &[f32],
        _: &mut [f32],
        _: &mut [f32],
        _: &mut [f32],
    ) -> Result<()> {
        unreachable!("no model here asks for one")
    }
    fn vec_add(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        self.cpu.vec_add(a, b, out)
    }
}
