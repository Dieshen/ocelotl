//! The GGUF loader maps every NeMo tensor onto the right field.
//!
//! Loads the same checkpoint twice, from the f32 safetensors and from a Q8_0
//! GGUF, and compares every tensor. A swapped or transposed tensor differs by
//! the weights' own magnitude; correct ones differ only by rounding.

mod common;

use ocelotl_kernels::LinearWeight;
use ocelotl_models::parakeet::model::ParakeetWeights;

/// Q8_0 rounds each value to half a step `d = amax / 127` of its 32-value block,
/// and stores `d` itself as f16, adding up to `127 * d * 2^-11 ~= 0.062 d`:
/// 0.56 steps in all, so 0.6 is the bound. F16 tensors round to 2^-11 relative.
/// A mapping error (swapped or transposed tensor) is tens of steps.
fn close(name: &str, gguf: &[f32], reference: &[f32], quantized: bool, failures: &mut Vec<String>) {
    if gguf.len() != reference.len() {
        failures.push(format!(
            "{name}: {} values vs {}",
            gguf.len(),
            reference.len()
        ));
        return;
    }
    for (block, (g, r)) in gguf.chunks(32).zip(reference.chunks(32)).enumerate() {
        let amax = r.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        for (i, (a, b)) in g.iter().zip(r).enumerate() {
            let tol = if quantized {
                amax / 127.0 * 0.6 + 1e-7
            } else {
                b.abs() * 1e-3 + 1e-6
            };
            if (a - b).abs() > tol {
                failures.push(format!(
                    "{name}[{}]: gguf {a} vs reference {b} (tol {tol})",
                    block * 32 + i
                ));
                return;
            }
        }
    }
}

#[test]
#[ignore = "needs local artifacts: set OCELOTL_PARAKEET_WEIGHTS and OCELOTL_PARAKEET_GGUF"]
fn gguf_weights_match_the_safetensors_tensor_for_tensor() {
    let (Some(st), Some(gg)) = (
        common::env_path("OCELOTL_PARAKEET_WEIGHTS"),
        common::env_path("OCELOTL_PARAKEET_GGUF"),
    ) else {
        panic!("set OCELOTL_PARAKEET_WEIGHTS and OCELOTL_PARAKEET_GGUF");
    };
    let r = ParakeetWeights::from_safetensors(&st).expect("safetensors");
    let g = ParakeetWeights::from_gguf(&gg).expect("gguf");

    let mut failures = Vec::new();
    let (mut compared, mut quantized) = (0usize, 0usize);
    let mut dense = |name: String, a: &[f32], b: &[f32], failures: &mut Vec<String>| {
        compared += 1;
        close(&name, a, b, false, failures);
    };
    let mut lin = |name: String, a: &LinearWeight, b: &LinearWeight, failures: &mut Vec<String>| {
        quantized += usize::from(a.is_quantized());
        close(&name, &a.to_f32(), &b.to_f32(), a.is_quantized(), failures);
    };

    let (s, rs) = (&g.subsample, &r.subsample);
    for (n, a, b) in [
        ("conv0_w", &s.conv0_w, &rs.conv0_w),
        ("conv0_b", &s.conv0_b, &rs.conv0_b),
        ("dw1_w", &s.dw1_w, &rs.dw1_w),
        ("dw1_b", &s.dw1_b, &rs.dw1_b),
        ("pw1_w", &s.pw1_w, &rs.pw1_w),
        ("pw1_b", &s.pw1_b, &rs.pw1_b),
        ("dw2_w", &s.dw2_w, &rs.dw2_w),
        ("dw2_b", &s.dw2_b, &rs.dw2_b),
        ("pw2_w", &s.pw2_w, &rs.pw2_w),
        ("pw2_b", &s.pw2_b, &rs.pw2_b),
        ("linear_b", &s.linear_b, &rs.linear_b),
    ] {
        dense(format!("subsample.{n}"), a, b, &mut failures);
    }
    lin(
        "subsample.linear_w".into(),
        &s.linear_w,
        &rs.linear_w,
        &mut failures,
    );

    assert_eq!(g.blocks.len(), r.blocks.len());
    for (i, (b, rb)) in g.blocks.iter().zip(&r.blocks).enumerate() {
        for (n, x, y) in [
            ("norm_ff1_w", &b.norm_ff1_w, &rb.norm_ff1_w),
            ("norm_ff1_b", &b.norm_ff1_b, &rb.norm_ff1_b),
            ("norm_attn_w", &b.norm_attn_w, &rb.norm_attn_w),
            ("norm_attn_b", &b.norm_attn_b, &rb.norm_attn_b),
            ("bias_u", &b.bias_u, &rb.bias_u),
            ("bias_v", &b.bias_v, &rb.bias_v),
            ("norm_conv_w", &b.norm_conv_w, &rb.norm_conv_w),
            ("norm_conv_b", &b.norm_conv_b, &rb.norm_conv_b),
            ("dw", &b.dw, &rb.dw),
            ("bn_mean", &b.bn_mean, &rb.bn_mean),
            ("bn_var", &b.bn_var, &rb.bn_var),
            ("bn_w", &b.bn_w, &rb.bn_w),
            ("bn_b", &b.bn_b, &rb.bn_b),
            ("norm_ff2_w", &b.norm_ff2_w, &rb.norm_ff2_w),
            ("norm_ff2_b", &b.norm_ff2_b, &rb.norm_ff2_b),
            ("norm_out_w", &b.norm_out_w, &rb.norm_out_w),
            ("norm_out_b", &b.norm_out_b, &rb.norm_out_b),
        ] {
            dense(format!("block{i}.{n}"), x, y, &mut failures);
        }
        for (n, x, y) in [
            ("ff1_l1", &b.ff1_l1, &rb.ff1_l1),
            ("ff1_l2", &b.ff1_l2, &rb.ff1_l2),
            ("q_proj", &b.q_proj, &rb.q_proj),
            ("k_proj", &b.k_proj, &rb.k_proj),
            ("v_proj", &b.v_proj, &rb.v_proj),
            ("o_proj", &b.o_proj, &rb.o_proj),
            ("pos_proj", &b.pos_proj, &rb.pos_proj),
            ("pw1", &b.pw1, &rb.pw1),
            ("pw2", &b.pw2, &rb.pw2),
            ("ff2_l1", &b.ff2_l1, &rb.ff2_l1),
            ("ff2_l2", &b.ff2_l2, &rb.ff2_l2),
        ] {
            lin(format!("block{i}.{n}"), x, y, &mut failures);
        }
    }

    let (p, rp) = (&g.prednet, &r.prednet);
    dense(
        "prednet.embedding".into(),
        &p.embedding,
        &rp.embedding,
        &mut failures,
    );
    assert_eq!(p.layers.len(), rp.layers.len());
    for (l, (x, y)) in p.layers.iter().zip(&rp.layers).enumerate() {
        lin(
            format!("lstm{l}.weight_ih"),
            &x.weight_ih,
            &y.weight_ih,
            &mut failures,
        );
        lin(
            format!("lstm{l}.weight_hh"),
            &x.weight_hh,
            &y.weight_hh,
            &mut failures,
        );
        dense(
            format!("lstm{l}.bias_ih"),
            &x.bias_ih,
            &y.bias_ih,
            &mut failures,
        );
        dense(
            format!("lstm{l}.bias_hh"),
            &x.bias_hh,
            &y.bias_hh,
            &mut failures,
        );
    }
    let (j, rj) = (&g.joint, &r.joint);
    lin(
        "joint.enc_proj_w".into(),
        &j.enc_proj_w,
        &rj.enc_proj_w,
        &mut failures,
    );
    lin(
        "joint.pred_proj_w".into(),
        &j.pred_proj_w,
        &rj.pred_proj_w,
        &mut failures,
    );
    lin("joint.head_w".into(), &j.head_w, &rj.head_w, &mut failures);
    dense(
        "joint.enc_proj_b".into(),
        &j.enc_proj_b,
        &rj.enc_proj_b,
        &mut failures,
    );
    dense(
        "joint.pred_proj_b".into(),
        &j.pred_proj_b,
        &rj.pred_proj_b,
        &mut failures,
    );
    dense("joint.head_b".into(), &j.head_b, &rj.head_b, &mut failures);

    assert!(
        failures.is_empty(),
        "{} tensors differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
    // Guard against a comparison that silently skipped: 11 + 24*17 + 1 + 4 + 3
    // dense tensors, and every linear in a Q8_0 GGUF held quantized.
    assert_eq!(compared, 11 + 24 * 17 + 1 + 2 * 2 + 3);
    assert_eq!(
        quantized,
        1 + 24 * 11 + 2 * 2 + 3,
        "linears not held as Q8_0"
    );
}
