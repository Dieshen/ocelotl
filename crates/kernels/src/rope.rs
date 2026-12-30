//! Rotary Position Embedding (RoPE) — CPU reference.
//!
//! Half-rotation convention (HF / Llama / Qwen2.5): pair element `i` with
//! element `i + head_dim/2`, rotate by angle `pos * inv_freq[i]` where
//! `inv_freq[i] = theta^(-2i / head_dim)` for `i in 0..head_dim/2`.
//!
//! Phase-1 scope (M3.4): kernel function only. RoPE configuration is taken
//! as parameters; metadata-driven configuration and invalid-head-dim
//! rejection at the model boundary defer to Phase 2 (per
//! `docs/tasks/m3-single-model-forward.md` M3.4 "Done when" line + the
//! M3 Phase 1 scope split recorded in the assignments board).

use ocelotl_core::{KernelError, OcelotlError, Result};

use crate::kernel_err;

const CPU_BACKEND: &str = "cpu";

/// Apply rotary position embeddings in place.
///
/// The slice `x` is treated as a contiguous row of `num_heads` head vectors,
/// each of length `head_dim`. The same rotation (defined by `position` and
/// `theta`) is applied independently to every head.
///
/// Half-rotation convention: for each head, element `i` (in `0..head_dim/2`)
/// is paired with element `i + head_dim/2`. Let
/// `inv_freq_i = theta.powf(-2.0 * (i as f32) / (head_dim as f32))`,
/// `angle = (position as f32) * inv_freq_i`, `c = angle.cos()`,
/// `s = angle.sin()`. Then:
///
/// ```text
/// out[i]            = x[i]            * c - x[i + head_dim/2] * s
/// out[i + head_dim/2] = x[i]          * s + x[i + head_dim/2] * c
/// ```
///
/// At `position = 0` this is the identity (`cos(0) = 1`, `sin(0) = 0`).
///
/// # Errors
///
/// Returns `KernelError` (backend = `"cpu"`) when:
/// - `head_dim` is zero,
/// - `head_dim` is odd (RoPE pairs elements; an odd dim has no valid pairing),
/// - `x.len()` is not a positive multiple of `head_dim`.
///
/// `position = 0` and any non-negative position are valid; very large
/// positions may lose precision because `f32::cos`/`f32::sin` argument
/// reduction degrades for large arguments — that is upstream's problem
/// (the model owns the max-position contract), not the kernel's.
///
/// # Example
///
/// ```
/// use ocelotl_kernels::rope_apply_inplace;
/// // head_dim=4, two heads laid out contiguously: [h0_0, h0_1, h0_2, h0_3,
/// //                                              h1_0, h1_1, h1_2, h1_3]
/// let mut x = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
/// // position 0 is the identity.
/// rope_apply_inplace(&mut x, 4, 0, 10_000.0).unwrap();
/// assert_eq!(x, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
/// ```
pub fn rope_apply_inplace(
    x: &mut [f32],
    head_dim: usize,
    position: usize,
    theta: f32,
) -> Result<()> {
    rope_apply_inplace_with_arithmetic(
        x,
        head_dim,
        position,
        theta,
        None,
        RopeArithmetic::Reference,
    )
}

/// How a RoPE computes its angles and rotation. Chosen by each caller; there
/// is no default and no global setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeArithmetic {
    /// `inv_freq_i = theta^(-2i / head_dim)` per pair, rotation as separate
    /// multiplies and adds (the module-level formula).
    Reference,
    /// llama.cpp b11606's NEOX RoPE as its Windows x64 release computes it
    /// (built by clang, linking the Windows UCRT): the angle built by repeated
    /// multiplication (`rope_trig_tables_ggml`) and each rotation line
    /// contracted by clang to one fused multiply-add, which ocelotl writes
    /// out as `mul_add` (`apply_rope_tables_ggml`). The remaining platform
    /// dependency is `f32::cos`/`sin`/`powf`: on `x86_64-pc-windows-msvc` they
    /// gave the same bits as the UCRT's `cosf`/`sinf`/`powf` the release calls
    /// (`fixtures/kernels/rope_neox_ggml_b11606.json`). Other targets run the
    /// same code with their own libm, so bits may differ in the last place.
    GgmlX86,
}

/// RoPE in place with an explicit [`RopeArithmetic`], optionally with
/// per-pair frequency factors (`freq_factors[i]` divides pair `i`'s frequency).
pub fn rope_apply_inplace_with_arithmetic(
    x: &mut [f32],
    head_dim: usize,
    position: usize,
    theta: f32,
    freq_factors: Option<&[f32]>,
    arithmetic: RopeArithmetic,
) -> Result<()> {
    let half = validate_rope_shape(CPU_BACKEND, x.len(), head_dim)?;
    if let Some(factors) = freq_factors {
        validate_rope_freq_factors(CPU_BACKEND, factors, half)?;
    }
    match arithmetic {
        RopeArithmetic::Reference => {
            let (cos, sin) = match freq_factors {
                Some(factors) => rope_trig_tables_with_factors(head_dim, position, theta, factors),
                None => rope_trig_tables(head_dim, position, theta),
            };
            apply_rope_tables(x, head_dim, half, &cos, &sin);
        }
        RopeArithmetic::GgmlX86 => {
            let (cos, sin) = rope_trig_tables_ggml(head_dim, position, theta, freq_factors);
            apply_rope_tables_ggml(x, head_dim, &cos, &sin);
        }
    }
    Ok(())
}

/// Apply RoPE in place with per-pair frequency factors.
///
/// `freq_factors[i]` divides the base inverse frequency for pair `i`, matching
/// llama.cpp's Gemma4 global-attention path.
pub fn rope_apply_inplace_with_factors(
    x: &mut [f32],
    head_dim: usize,
    position: usize,
    theta: f32,
    freq_factors: &[f32],
) -> Result<()> {
    rope_apply_inplace_with_arithmetic(
        x,
        head_dim,
        position,
        theta,
        Some(freq_factors),
        RopeArithmetic::Reference,
    )
}

pub(crate) fn apply_rope_tables(
    x: &mut [f32],
    head_dim: usize,
    half: usize,
    cos: &[f32],
    sin: &[f32],
) {
    for head_offset in (0..x.len()).step_by(head_dim) {
        for i in 0..half {
            let lo = head_offset + i;
            let hi = head_offset + i + half;
            let x_lo = x[lo];
            let x_hi = x[hi];
            x[lo] = x_lo * cos[i] - x_hi * sin[i];
            x[hi] = x_lo * sin[i] + x_hi * cos[i];
        }
    }
}

fn validate_rope_freq_factors(
    backend: &'static str,
    freq_factors: &[f32],
    expected: usize,
) -> Result<()> {
    if freq_factors.len() < expected {
        return Err(rope_err(
            backend,
            format!(
                "rope_apply_inplace freq_factors.len()={} must be at least head_dim/2={expected}",
                freq_factors.len()
            ),
        ));
    }
    for (idx, factor) in freq_factors.iter().take(expected).enumerate() {
        if !factor.is_finite() || *factor <= 0.0 {
            return Err(rope_err(
                backend,
                format!(
                    "rope_apply_inplace freq_factors[{idx}] must be finite and > 0, got {factor}"
                ),
            ));
        }
    }

    Ok(())
}

pub(crate) fn validate_rope_shape(
    backend: &'static str,
    x_len: usize,
    head_dim: usize,
) -> Result<usize> {
    if head_dim == 0 {
        return Err(rope_err(
            backend,
            "rope_apply_inplace head_dim must be non-zero".to_string(),
        ));
    }
    if head_dim % 2 != 0 {
        return Err(rope_err(
            backend,
            format!("rope_apply_inplace head_dim must be even, got {head_dim}"),
        ));
    }
    if x_len == 0 || x_len % head_dim != 0 {
        return Err(rope_err(
            backend,
            format!(
                "rope_apply_inplace x.len()={x_len} must be a positive multiple of head_dim={head_dim}"
            ),
        ));
    }

    Ok(head_dim / 2)
}

pub(crate) fn rope_trig_tables(
    head_dim: usize,
    position: usize,
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let pos_f = position as f32;
    let head_dim_f = head_dim as f32;
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);

    for i in 0..half {
        let exponent = -2.0_f32 * (i as f32) / head_dim_f;
        let inv_freq = theta.powf(exponent);
        let angle = pos_f * inv_freq;
        cos.push(angle.cos());
        sin.push(angle.sin());
    }

    (cos, sin)
}

fn rope_trig_tables_with_factors(
    head_dim: usize,
    position: usize,
    theta: f32,
    freq_factors: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let pos_f = position as f32;
    let head_dim_f = head_dim as f32;
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);

    for (i, factor) in freq_factors.iter().take(half).enumerate() {
        let exponent = -2.0_f32 * (i as f32) / head_dim_f;
        let inv_freq = theta.powf(exponent) / *factor;
        let angle = pos_f * inv_freq;
        cos.push(angle.cos());
        sin.push(angle.sin());
    }

    (cos, sin)
}

/// ggml's NEOX `rotate_pairs` as the b11606 x86 release computes it: the
/// compiler contracted each line to one fused multiply-add,
/// `lo = fma(x0, cos, -(x1 * sin))`, `hi = fma(x0, sin, x1 * cos)`.
pub(crate) fn apply_rope_tables_ggml(x: &mut [f32], head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = head_dim / 2;
    for head in x.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let (x0, x1) = (head[i], head[i + half]);
            head[i] = x0.mul_add(cos[i], -(x1 * sin[i]));
            head[i + half] = x0.mul_add(sin[i], x1 * cos[i]);
        }
    }
}

/// ggml's `ggml_rope_cache_init` for NEOX RoPE with `freq_scale` 1 and
/// `ext_factor` 0: `theta_scale = powf(base, -2 / head_dim)` once, then the
/// angle is built by repeated multiplication (`theta *= theta_scale`), divided
/// by the pair's frequency factor, and passed to `cosf`/`sinf`.
pub(crate) fn rope_trig_tables_ggml(
    head_dim: usize,
    position: usize,
    theta: f32,
    freq_factors: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let theta_scale = theta.powf(-2.0_f32 / head_dim as f32);
    let mut angle_base = position as f32;
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);
    for i in 0..half {
        let factor = freq_factors.map_or(1.0, |f| f[i]);
        let angle = angle_base / factor;
        cos.push(angle.cos());
        sin.push(angle.sin());
        angle_base *= theta_scale;
    }
    (cos, sin)
}

/// [`RopeArithmetic::GgmlX86`]'s cos and sin tables for positions
/// `positions`, each `[positions][head_dim / 2]`: the layout
/// `CubeClKernelBackend::rope_tables_d` rotates by.
pub fn rope_tables_ggml(
    head_dim: usize,
    positions: std::ops::Range<usize>,
    theta: f32,
    freq_factors: Option<&[f32]>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let half = validate_rope_shape(CPU_BACKEND, head_dim, head_dim)?;
    if let Some(factors) = freq_factors {
        validate_rope_freq_factors(CPU_BACKEND, factors, half)?;
    }
    let mut cos = Vec::with_capacity(positions.len() * half);
    let mut sin = Vec::with_capacity(positions.len() * half);
    for position in positions {
        let (c, s) = rope_trig_tables_ggml(head_dim, position, theta, freq_factors);
        cos.extend(c);
        sin.extend(s);
    }
    Ok((cos, sin))
}

fn rope_err(backend: &'static str, message: impl Into<String>) -> OcelotlError {
    if backend == CPU_BACKEND {
        return kernel_err(message);
    }

    OcelotlError::Kernel(KernelError {
        backend: backend.to_string(),
        message: message.into(),
    })
}

#[cfg(test)]
mod tests {
    use ocelotl_core::{KernelError, OcelotlError};

    use super::*;

    // --- Test 1: position 0 identity ---
    //
    // At pos=0, angle=0 for every i, so cos=1 and sin=0. The formula
    // reduces to x[i] = x[i]*1 - x[i+half]*0 = x[i] (and similarly for
    // the upper half). This is the simplest sanity check for the kernel
    // wiring and exercises the same arithmetic path as a non-zero
    // position; if this fails, the implementation is fundamentally
    // broken before any trig is involved.

    #[test]
    fn rope_at_position_zero_is_identity_for_single_head() {
        // Single head, head_dim=4.
        let mut x = [0.5_f32, -1.25, 3.0, 7.5];
        let original = x;

        rope_apply_inplace(&mut x, 4, 0, 10_000.0)
            .expect("position 0 with valid shape must succeed");

        assert_eq!(
            x, original,
            "RoPE at position 0 must be the identity transform"
        );
    }

    #[test]
    fn rope_at_position_zero_is_identity_for_multiple_heads() {
        // Two heads, head_dim=4. Same rotation applied per head; at pos=0
        // every head is identity.
        let mut x = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let original = x;

        rope_apply_inplace(&mut x, 4, 0, 10_000.0)
            .expect("position 0 with valid shape must succeed");

        assert_eq!(x, original, "position 0 must be identity across every head");
    }

    // --- Test 2: hand-computed non-zero position ---
    //
    // Setup: head_dim=4, theta=10000, position=1, single head with input
    // x = [1.0, 0.0, 0.0, 1.0]. half = 2.
    //
    // Pair indices: (0, 2) and (1, 3).
    //
    // Frequencies:
    //   i=0: inv_freq_0 = 10000^(-0/4) = 10000^0 = 1.0
    //        angle      = 1 * 1.0      = 1.0 rad
    //        cos(1.0)   ≈ 0.5403023058681398
    //        sin(1.0)   ≈ 0.8414709848078965
    //   i=1: inv_freq_1 = 10000^(-2/4) = 10000^(-0.5) = 1/100 = 0.01
    //        angle      = 1 * 0.01     = 0.01 rad
    //        cos(0.01)  ≈ 0.9999500004166653
    //        sin(0.01)  ≈ 0.009999833334166664
    //
    // Apply to x = [1.0, 0.0, 0.0, 1.0]:
    //   pair (0, 2): x[0]=1, x[2]=0
    //     new x[0] = 1*c0 - 0*s0 = c0 ≈ 0.5403023
    //     new x[2] = 1*s0 + 0*c0 = s0 ≈ 0.8414710
    //   pair (1, 3): x[1]=0, x[3]=1
    //     new x[1] = 0*c1 - 1*s1 = -s1 ≈ -0.0099998
    //     new x[3] = 0*s1 + 1*c1 = c1  ≈ 0.9999500
    //
    // Expected: [c0, -s1, s0, c1]
    //         ≈ [0.5403023, -0.009999833, 0.8414710, 0.9999500]
    //
    // Tolerance: 1e-6. All four expected values come from a 64-bit math
    // computation but the kernel runs in f32; 4*f32::EPSILON (~5e-7) is
    // tight enough to catch logic bugs (wrong pair, swapped sign,
    // missed inv_freq) but loose enough to absorb the 32-vs-64-bit
    // rounding gap on the trig calls.

    #[test]
    fn rope_at_position_one_with_unit_input_matches_hand_computation() {
        let head_dim = 4_usize;
        let theta = 10_000.0_f32;
        let position = 1_usize;

        let mut x = [1.0_f32, 0.0, 0.0, 1.0];

        rope_apply_inplace(&mut x, head_dim, position, theta)
            .expect("well-formed RoPE call must succeed");

        // Hand-computed values (see test comment for derivation).
        let c0 = 0.540_302_3_f32; // cos(1.0)
        let s0 = 0.841_471_f32; // sin(1.0)
        let c1 = 0.999_95_f32; // cos(0.01)
        let s1 = 0.009_999_833_f32; // sin(0.01)
        let expected = [c0, -s1, s0, c1];

        let tol = 1.0e-6_f32;
        for (idx, (got, want)) in x.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - want).abs() < tol,
                "RoPE position-1 mismatch at index {idx}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn rope_frequency_factors_divide_inverse_frequency_per_pair() {
        let head_dim = 4_usize;
        let theta = 10_000.0_f32;
        let position = 1_usize;
        let mut x = [1.0_f32, 0.0, 0.0, 1.0];

        rope_apply_inplace_with_factors(&mut x, head_dim, position, theta, &[2.0, 4.0])
            .expect("well-formed factored RoPE call must succeed");

        let c0 = 0.5_f32.cos();
        let s0 = 0.5_f32.sin();
        let c1 = 0.0025_f32.cos();
        let s1 = 0.0025_f32.sin();
        let expected = [c0, -s1, s0, c1];

        let tol = 1.0e-6_f32;
        for (idx, (got, want)) in x.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - want).abs() < tol,
                "factored RoPE mismatch at index {idx}: got {got}, want {want}"
            );
        }
    }

    // --- Validation tests ---

    #[test]
    fn rope_rejects_zero_head_dim() {
        let mut x = [1.0_f32, 2.0, 3.0, 4.0];
        let err =
            rope_apply_inplace(&mut x, 0, 0, 10_000.0).expect_err("zero head_dim must be rejected");

        match err {
            OcelotlError::Kernel(KernelError { backend, message }) => {
                assert_eq!(backend, "cpu");
                assert!(
                    message.contains("head_dim"),
                    "expected message to mention head_dim, got {message:?}"
                );
            }
            other => panic!("expected KernelError, got {other:?}"),
        }
    }

    #[test]
    fn rope_rejects_odd_head_dim() {
        // head_dim=3 has no valid pairing under the half-rotation
        // convention. RoPE on an odd dim is not defined here; surface
        // the precondition explicitly.
        let mut x = [1.0_f32, 2.0, 3.0];
        let err =
            rope_apply_inplace(&mut x, 3, 0, 10_000.0).expect_err("odd head_dim must be rejected");

        match err {
            OcelotlError::Kernel(KernelError { backend, message }) => {
                assert_eq!(backend, "cpu");
                assert!(
                    message.contains("even"),
                    "expected message to mention even, got {message:?}"
                );
            }
            other => panic!("expected KernelError, got {other:?}"),
        }
    }

    #[test]
    fn rope_rejects_length_not_multiple_of_head_dim() {
        // 5 elements, head_dim=4 → not a multiple.
        let mut x = [1.0_f32, 2.0, 3.0, 4.0, 5.0];
        let err = rope_apply_inplace(&mut x, 4, 0, 10_000.0)
            .expect_err("non-multiple length must be rejected");
        assert!(matches!(err, OcelotlError::Kernel(_)));
    }

    #[test]
    fn rope_rejects_empty_slice() {
        // An empty slice has no head rows to rotate. Reject explicitly so
        // the caller sees a typed error rather than a silent no-op.
        let mut x: [f32; 0] = [];
        let err =
            rope_apply_inplace(&mut x, 4, 0, 10_000.0).expect_err("empty slice must be rejected");
        assert!(matches!(err, OcelotlError::Kernel(_)));
    }

    #[test]
    fn rope_frequency_factors_reject_short_or_invalid_tables() {
        let mut x = [1.0_f32, 0.0, 0.0, 1.0];
        let err = rope_apply_inplace_with_factors(&mut x, 4, 1, 10_000.0, &[1.0])
            .expect_err("short factor table must be rejected");
        assert!(matches!(err, OcelotlError::Kernel(_)));

        let mut x = [1.0_f32, 0.0, 0.0, 1.0];
        let err = rope_apply_inplace_with_factors(&mut x, 4, 1, 10_000.0, &[1.0, 0.0])
            .expect_err("zero factor must be rejected");
        assert!(matches!(err, OcelotlError::Kernel(_)));
    }

    #[test]
    #[cfg_attr(
        not(all(windows, target_env = "msvc")),
        ignore = "the reference calls the Windows UCRT's cosf/sinf; this target's libm may differ"
    )]
    fn ggml_order_rope_matches_ggml_bit_for_bit() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/kernels/rope_neox_ggml_b11606.json");
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json");
        let bits = |v: &serde_json::Value| -> Vec<u32> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_u64().unwrap() as u32)
                .collect()
        };
        for case in fixture["cases"].as_array().unwrap() {
            let head_dim = case["head_dim"].as_u64().unwrap() as usize;
            let n_head = case["n_head"].as_u64().unwrap() as usize;
            let base = f32::from_bits(case["freq_base_f32_bits"].as_u64().unwrap() as u32);
            let factors: Option<Vec<f32>> = case["freq_factors_f32_bits"].as_array().map(|_| {
                bits(&case["freq_factors_f32_bits"])
                    .into_iter()
                    .map(f32::from_bits)
                    .collect()
            });
            let x: Vec<f32> = bits(&case["x_f32_bits"])
                .into_iter()
                .map(f32::from_bits)
                .collect();
            let want = bits(&case["expected_f32_bits"]);
            let row = head_dim * n_head;
            for (p, position) in case["positions"].as_array().unwrap().iter().enumerate() {
                let position = position.as_u64().unwrap() as usize;
                let mut got = x[p * row..(p + 1) * row].to_vec();
                rope_apply_inplace_with_arithmetic(
                    &mut got,
                    head_dim,
                    position,
                    base,
                    factors.as_deref(),
                    RopeArithmetic::GgmlX86,
                )
                .expect("rope");
                let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                let differing = got
                    .iter()
                    .zip(&want[p * row..(p + 1) * row])
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    differing, 0,
                    "head_dim {head_dim} position {position}: {differing}/{row} values differ from ggml's RoPE"
                );
            }
        }
    }
}
