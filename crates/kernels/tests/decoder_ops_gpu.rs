//! Decoder GPU primitives against the CPU kernels.
//!
//! Needs a GPU, so ignored by default:
//! `cargo test --release -p ocelotl-kernels --features cubecl-vulkan
//! --test decoder_ops_gpu -- --ignored --nocapture`
//!
//! Limits are llama.cpp's own for a backend against its CPU
//! (`tests/test-backend-ops.cpp`, b11606): NMSE `5e-4` for a matrix product,
//! `5e-7` for a GELU, `1e-7` for everything else.

#![cfg(feature = "_gpu")]

use ocelotl_kernels::cubecl_backend::{DeviceQueue, TOP_GROUP, best_of, top_of};
use ocelotl_kernels::encoder::FullAttentionShape;
use ocelotl_kernels::{CpuKernelBackend, CubeClKernelBackend, DeviceTensor, KernelBackend, mlp};

const NMSE_DEFAULT: f64 = 1e-7;
const NMSE_GELU: f64 = 5e-7;

fn data(len: usize, seed: u32, amplitude: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32 * 2.0 - 1.0) * amplitude
        })
        .collect()
}

fn assert_nmse(what: &str, got: &[f32], want: &[f32], limit: f64) {
    assert_eq!(got.len(), want.len(), "{what}");
    assert!(got.iter().all(|v| v.is_finite()), "{what}: not finite");
    let error: f64 = got
        .iter()
        .zip(want)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum();
    let power: f64 = want.iter().map(|v| f64::from(*v).powi(2)).sum();
    let nmse = error / power;
    println!("{what}: NMSE {nmse:.2e} (limit {limit:.0e})");
    assert!(nmse <= limit, "{what}: NMSE {nmse:e} > {limit:e}");
}

#[test]
#[ignore = "needs a GPU"]
fn causal_attention_matches_the_cpu() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let cpu = CpuKernelBackend::scalar();
    // Rows off every tile size, windows on both sides of a tile edge, both
    // Gemma-size heads, and a window wider than the prompt.
    for (rows, head_dim, window) in [
        (77, 256, None),
        (77, 512, None),
        (77, 256, Some(16)),
        (77, 256, Some(17)),
        (77, 40, Some(1)),
        (600, 256, Some(512)),
        (20, 256, Some(512)),
    ] {
        let shape = FullAttentionShape {
            rows,
            past: 0,
            q_heads: 8,
            kv_heads: 2,
            head_dim,
            causal: true,
            window,
            scale: 1.0,
        };
        // Scores spread over several nats, so the mask and the softmax matter.
        let q = data(rows * 8 * head_dim, 1, 0.5);
        let k = data(rows * 2 * head_dim, 2, 0.5);
        let v = data(rows * 2 * head_dim, 3, 1.0);
        let mut want = vec![0.0; q.len()];
        match window {
            Some(w) => cpu
                .scaled_dot_product_attention_windowed_with_scale(
                    &q, &k, &v, rows, 8, 2, head_dim, w, 1.0, &mut want,
                )
                .unwrap(),
            None => cpu
                .scaled_dot_product_attention_with_scale(
                    &q, &k, &v, rows, 8, 2, head_dim, 1.0, &mut want,
                )
                .unwrap(),
        }
        let up = |x: &[f32]| gpu.upload(x).unwrap();
        let out = gpu.alloc(q.len()).unwrap();
        let spans = gpu.text_spans(&[rows]).unwrap();
        gpu.attention_full_d(&up(&q), &up(&k), &up(&v), &spans, shape, &out)
            .unwrap();
        let got = out.to_host_owned().unwrap();
        assert_nmse(
            &format!("attention rows={rows} head_dim={head_dim} window={window:?}"),
            &got,
            &want,
            NMSE_DEFAULT,
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn elementwise_decoder_ops_match_the_cpu() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let up = |x: &[f32]| gpu.upload(x).unwrap();
    // A GELU'd gate times some columns of a table. Within +-3 the curve is far
    // from both its asymptotes; wider inputs would bury an error in it under
    // values GELU passes through, so those are checked one by one.
    let (rows, width, stride, offset) = (300, 8, 32, 20);
    let mut x = data((rows - 1) * width, 4, 3.0);
    x.extend([0.0, -0.0, 9.99, -9.99, 10.0, -10.0, 5.0e4, -5.0e4]);
    let table = data(rows * stride, 6, 1.0);
    let mut curve = x.clone();
    mlp::gelu_tanh_inplace(&mut curve);
    let want: Vec<f32> = (0..rows * width)
        .map(|i| curve[i] * table[i / width * stride + offset + i % width])
        .collect();
    let (gate, columns) = (up(&x), up(&table));
    gpu.gelu_gate_columns_d(&gate, rows, &columns, stride, offset)
        .unwrap();
    let got = gate.to_host_owned().unwrap();
    let inside = (rows - 1) * width;
    assert_nmse("gelu gate", &got[..inside], &want[..inside], NMSE_GELU);
    for (g, w) in got[inside..].iter().zip(&want[inside..]) {
        assert!((g - w).abs() <= 1e-2, "gelu gate edge: {g} vs {w}");
    }
    for bad in [offset + 3, stride - 4] {
        let result = gpu.gelu_gate_columns_d(&gate, rows, &columns, stride, bad);
        assert!(result.is_err(), "column {bad}");
    }

    // More rows than one workgroup copies.
    let (rows, width) = (150, 12);
    let x = data(rows * width, 11, 1.0);
    for first in [0, 1, 77, rows - 1] {
        let got = gpu.rows_from_d(&up(&x), width, first).unwrap();
        assert_eq!(got.to_host_owned().unwrap(), x[first * width..], "{first}");
    }
    for (width, first) in [(width, rows), (width, usize::MAX), (10, 0), (0, 0), (16, 0)] {
        let result = gpu.rows_from_d(&up(&x), width, first);
        assert!(result.is_err(), "row {first} of {width}");
    }

    // Lengths of their own, so that a piece in another's place shows.
    let pieces = [data(3000, 1, 1.0), data(16, 2, 1.0), data(1001, 3, 1.0)];
    let tensors = pieces.each_ref().map(|piece| up(piece));
    let mut read = Vec::new();
    gpu.read_each_d(&tensors, |i, values| read.push((i, values.to_vec())))
        .unwrap();
    assert_eq!(read, pieces.into_iter().enumerate().collect::<Vec<_>>());
    gpu.read_each_d(&[], |_, _| panic!("nothing to read"))
        .unwrap();
    let host = DeviceTensor::from_host(vec![1.0]);
    assert!(gpu.read_each_d(&[host], |_, _| ()).is_err());

    let (a, b) = (data(3000, 5, 1.0), data(3000, 7, 1.0));
    let want: Vec<f32> = a.iter().zip(&b).map(|(a, b)| (a + b) * 0.3).collect();
    let sum = up(&a);
    gpu.add_scale_inplace_d(&sum, &up(&b), 0.3).unwrap();
    let got = sum.to_host_owned().unwrap();
    assert_nmse("add then scale", &got, &want, NMSE_DEFAULT);
    assert!(gpu.add_scale_inplace_d(&sum, &up(&b[1..]), 0.3).is_err());
}

#[test]
#[ignore = "needs a GPU"]
fn rope_rejects_tables_shorter_than_the_rows_it_rotates() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let (rows, heads, head_dim) = (3, 2, 8);
    let x = gpu.upload(&data(rows * heads * head_dim, 7, 1.0)).unwrap();
    let full = gpu.upload(&vec![1.0; rows * head_dim / 2]).unwrap();
    let short = gpu.upload(&vec![1.0; rows * head_dim / 2 - 1]).unwrap();
    gpu.rope_tables_d(&x, &full, &full, head_dim, heads)
        .unwrap();
    for (cos, sin, head_dim, heads) in [
        (&short, &full, head_dim, heads),
        (&full, &short, head_dim, heads),
        // Wider heads than the tables were built for.
        (&full, &full, 2 * head_dim, 1),
        (&full, &full, head_dim, 0),
    ] {
        assert!(gpu.rope_tables_d(&x, cos, sin, head_dim, heads).is_err());
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_top_of_groups_is_the_first_of_the_largest() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let top = |x: &[f32]| {
        let groups = gpu.group_tops_d(&gpu.upload(x).unwrap()).unwrap();
        assert_eq!(groups.len(), x.len().div_ceil(TOP_GROUP) * 3);
        top_of(&groups.to_host_owned().unwrap())
    };
    let len = 3 * TOP_GROUP + 77;
    let x = data(len, 21, 1.0);
    // At the ends of threads' shares, of a group, and of the values.
    for at in [0, 255, 256, 1023, 1024, 2047, 3000, len - 1] {
        let mut x = x.clone();
        x[at] = 2.0;
        assert_eq!(top(&x), Some((at, 2.0)));
        // An equal one later, in the same group or another, is not the first.
        for later in [at + 1, at + 256, at + 300, len - 1] {
            if later > at && later < len {
                let mut x = x.clone();
                x[later] = 2.0;
                assert_eq!(top(&x), Some((at, 2.0)), "{at} and {later}");
            }
        }
        for broken in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            x[at] = broken;
            assert_eq!(top(&x), None, "{broken} at {at}");
        }
    }
    // All below zero, where a result nothing wrote would win.
    let below: Vec<f32> = x.iter().map(|v| v - 5.0).collect();
    let want = (0..len)
        .max_by(|a, b| below[*a].total_cmp(&below[*b]))
        .unwrap();
    assert_eq!(top(&below), Some((want, below[want])));
    assert_eq!(top_of(&[]), None);
}

/// The host's part alone, so without a GPU.
#[test]
fn the_best_of_sorted_groups_are_merged_in_order() {
    // Two values and their places for each group, and its count of broken ones.
    let groups = [
        [5.0, 3.0, 7.0, 1.0, 0.0],
        [9.0, 5.0, 2.0, 4.0, 0.0],
        [5.0, f32::MIN, 0.0, -1.0, 0.0],
    ];
    let (second, equal) = ((TOP_GROUP + 2, 9.0), (7, 5.0));
    assert_eq!(best_of(groups.as_flattened(), 2), Some(vec![second, equal]));
    assert_eq!(best_of(&groups[2], 2), Some(vec![(0, 5.0)]));
    // Equals that are both kept: the one from the earlier group first.
    let equals = [[5.0, 3.0, 7.0, 1.0, 0.0], [5.0, 4.0, 2.0, 6.0, 0.0]];
    let later = (TOP_GROUP + 2, 5.0);
    assert_eq!(best_of(equals.as_flattened(), 2), Some(vec![equal, later]));
    // Also where nothing of the group would be kept.
    let mut broken = groups;
    broken[2][4] = 1.0;
    assert_eq!(best_of(broken.as_flattened(), 2), None);
    assert_eq!(best_of(&[], 2), Some(vec![]));
}

#[test]
#[ignore = "needs a GPU"]
fn the_best_of_groups_are_those_of_a_sort() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let best = |x: &[f32], keep: usize| {
        let groups = gpu.group_bests_d(&gpu.upload(x).unwrap(), keep).unwrap();
        best_of(&groups.to_host_owned().unwrap(), keep)
    };
    let sorted = |x: &[f32], keep: usize| {
        let mut all: Vec<_> = x.iter().copied().enumerate().collect();
        // Stable: of equals the first stays first.
        all.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        all.truncate(keep);
        all
    };
    // The last group is shorter than most of the `keep`s.
    let len = 3 * TOP_GROUP + 7;
    let x = data(len, 23, 1.0);
    let below: Vec<f32> = x.iter().map(|v| v - 5.0).collect();
    // Few different values, so the last one kept has equals that are not.
    let equals: Vec<f32> = x.iter().map(|v| (v * 4.0).round()).collect();
    let rising: Vec<f32> = (0..len).map(|i| i as f32).collect();
    let falling: Vec<f32> = (0..len).map(|i| -(i as f32)).collect();
    // All of the largest in the second group.
    let mut together = x.clone();
    for (i, value) in together[TOP_GROUP + 300..][..64].iter_mut().enumerate() {
        *value = 2.0 + (i * 37 % 64) as f32;
    }
    for (what, x) in [
        ("random", &x),
        ("below zero", &below),
        ("equals", &equals),
        ("rising", &rising),
        ("falling", &falling),
        ("together", &together),
    ] {
        for keep in [1, 2, 40, 257, TOP_GROUP] {
            assert_eq!(best(x, keep), Some(sorted(x, keep)), "{what}, {keep}");
        }
    }
    // Fewer values than wanted.
    assert_eq!(best(&x[..5], 40), Some(sorted(&x[..5], 40)));
    for at in [0, 255, 256, 1023, 1024, len - 1] {
        for broken in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut x = x.clone();
            x[at] = broken;
            assert_eq!(best(&x, 40), None, "{broken} at {at}");
        }
    }
    let x = gpu.upload(&x).unwrap();
    assert!(gpu.group_bests_d(&x, 0).is_err());
    assert!(gpu.group_bests_d(&x, TOP_GROUP + 1).is_err());
}

/// Needs a device that records: CUDA, ROCm, and Vulkan through CubeCL.
#[test]
#[ignore = "needs a GPU"]
fn a_recording_replays_on_what_its_inputs_hold_now() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let len = 3000;
    let input = gpu.upload(&data(len, 1, 1.0)).unwrap();
    let factor = gpu.upload(&data(len, 2, 1.0)).unwrap();
    // `(input + factor) * 0.5`, through a tensor that starts as the input.
    let launches = || {
        let x = gpu.share_d(&input)?;
        gpu.add_scale_inplace_d(&x, &factor, 0.5)?;
        Ok(x)
    };
    let (recording, out) = gpu.record(launches).unwrap();
    let want = |x: &[f32]| -> Vec<f32> {
        let factor = factor.to_host_owned().unwrap();
        x.iter().zip(factor).map(|(x, f)| (x + f) * 0.5).collect()
    };
    for seed in 3..6 {
        let x = data(len, seed, 1.0);
        gpu.overwrite_d(&input, &x).unwrap();
        // Other work of the same sizes, which would land on the recording's
        // memory if that were given away.
        for other in 0..8 {
            let other = gpu.upload(&data(len, 100 + other, 9.0)).unwrap();
            gpu.scale_inplace_d(&other, 2.0).unwrap();
        }
        recording.replay().unwrap();
        assert_nmse(
            "replayed",
            &out.to_host_owned().unwrap(),
            &want(&x),
            NMSE_DEFAULT,
        );
    }
    assert!(gpu.overwrite_d(&input, &[0.0]).is_err());

    // Another thread has another queue: refused there, fine in this one.
    let queue = DeviceQueue::current();
    std::thread::scope(|threads| {
        let other = threads.spawn(|| {
            assert!(recording.replay().is_err());
            queue.run(|| recording.replay()).unwrap();
        });
        other.join().unwrap();
    });
}

/// Whatever ends a recording early, the queue works as before afterwards.
#[test]
#[ignore = "needs a GPU"]
fn a_recording_that_fails_leaves_the_queue_usable() {
    let gpu = CubeClKernelBackend::new_gpu(0);
    let x = gpu.upload(&data(3000, 1, 1.0)).unwrap();
    let works = |what: &str| {
        let y = gpu.upload(&data(3000, 7, 1.0)).unwrap();
        gpu.scale_inplace_d(&y, 2.0).unwrap();
        let want: Vec<f32> = data(3000, 7, 1.0).iter().map(|v| v * 2.0).collect();
        assert_nmse(what, &y.to_host_owned().unwrap(), &want, NMSE_DEFAULT);
        gpu.record(|| gpu.scale_inplace_d(&y, 1.0)).unwrap();
    };
    for fail_at in [1, 2] {
        let mut call = 0;
        let failed = gpu.record(|| {
            call += 1;
            gpu.scale_inplace_d(&x, 1.0)?;
            if call == fail_at {
                gpu.scale_inplace_d(&DeviceTensor::from_host(vec![1.0]), 1.0)?;
            }
            Ok(())
        });
        assert!(failed.is_err());
        works(&format!("after an error in call {fail_at}"));

        let mut call = 0;
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            gpu.record(|| {
                call += 1;
                gpu.scale_inplace_d(&x, 1.0)?;
                assert_ne!(call, fail_at, "on purpose");
                Ok(())
            })
        }));
        assert!(panicked.is_err());
        works(&format!("after a panic in call {fail_at}"));
    }
}
