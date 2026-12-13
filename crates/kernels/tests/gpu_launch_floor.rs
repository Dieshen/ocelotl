//! Probe: what one kernel launch costs on the wgpu runtime, synced and queued.
//!
//! The Parakeet encoder as per-op device kernels is roughly 24 blocks x ~30
//! launches. This measures whether that launch count alone fits a 100 ms
//! window. Run with and without `cubecl/vulkan` to compare WGSL and SPIR-V:
//! `cargo test --release -p ocelotl-kernels --features cubecl-wgpu[,cubecl/vulkan]
//! --test gpu_launch_floor -- --ignored --nocapture`

#![cfg(feature = "cubecl-wgpu")]

use std::time::Instant;

use cubecl::prelude::*;
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

#[cube(launch_unchecked)]
fn bump(x: &mut Array<f32>) {
    if ABSOLUTE_POS < x.len() {
        x[ABSOLUTE_POS] += 1.0;
    }
}

#[test]
#[ignore = "needs a GPU"]
fn launch_floor() {
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let n = 188 * 1024;
    let buf = client.create_from_slice(f32::as_bytes(&vec![0.0_f32; n]));
    let launch = || unsafe {
        bump::launch_unchecked::<WgpuRuntime>(
            &client,
            CubeCount::Static((n as u32).div_ceil(256), 1, 1),
            CubeDim::new_1d(256),
            ArrayArg::from_raw_parts(buf.clone(), n),
        );
    };
    // Warm-up: pipeline compilation lands here, and is reported on its own.
    let t = Instant::now();
    launch();
    let _ = client.read_one(buf.clone()).expect("sync");
    let first = t.elapsed().as_secs_f64();

    const N: usize = 200;
    let t = Instant::now();
    for _ in 0..N {
        launch();
        let _ = client.read_one(buf.clone()).expect("sync");
    }
    let synced = t.elapsed().as_secs_f64() / N as f64;

    let t = Instant::now();
    for _ in 0..N {
        launch();
    }
    let _ = client.read_one(buf.clone()).expect("sync");
    let queued = t.elapsed().as_secs_f64() / N as f64;

    let got = f32::from_bytes(&client.read_one(buf.clone()).expect("read"))[0];
    assert_eq!(got, (1 + 2 * N) as f32, "every launch must have run");
    eprintln!(
        "LAUNCH_FLOOR first={:.1}ms synced={:.1}us queued={:.1}us per launch (188x1024 f32 elementwise)",
        first * 1e3,
        synced * 1e6,
        queued * 1e6
    );
}
