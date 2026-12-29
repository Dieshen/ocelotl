//! Launches recorded once and replayed in one call.
//!
//! A decoder makes the same few hundred launches for every token it writes. On
//! CUDA, making them one by one costs 1.4 of 15.6 ms a token. On an RX 6600M it is
//! 1.5 to 2% of a token, on Vulkan and on ROCm. docs/benchmarks/gemma4-gpu.md.

use cubecl::client::Graph;
use cubecl::prelude::*;
use cubecl::server::ServerError;
use cubecl_environment::bytes::Bytes;
use cubecl_environment::stream::StreamId;
use ocelotl_core::Result;

use super::decoder_ops::resident;
use super::{CubeClKernelBackend, cubecl_wgpu_err, gpu_device};
use crate::{DeviceTensor, KernelBackend};

/// The order in which the device does things: what runs in one queue runs in
/// turn, whichever thread asks. By default each thread has its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceQueue(StreamId);

impl DeviceQueue {
    /// The queue of this thread, or of the [`Self::run`] it is in.
    pub fn current() -> Self {
        Self(StreamId::current())
    }

    /// Do everything `work` asks of the device in this queue.
    pub fn run<T>(self, work: impl FnOnce() -> T) -> T {
        self.0.executes(work)
    }
}

/// What [`CubeClKernelBackend::record`] recorded.
///
/// It reads and writes the device memory it was recorded with, whatever the
/// tensors hold since. That memory is not given to anything else while this
/// lives: CubeCL guards every page a recording touched.
pub struct Recording {
    graph: Graph,
    queue: DeviceQueue,
}

impl Recording {
    /// Do the recorded launches again, after everything asked for so far in the
    /// queue they were recorded in. Whatever they read must have been written in
    /// that queue too, so this fails in any other.
    pub fn replay(&self) -> Result<()> {
        if DeviceQueue::current() != self.queue {
            return Err(cubecl_wgpu_err(
                "a recording was replayed in another queue than its own",
            ));
        }
        // SAFETY: the pages are guarded, so the memory is still that of the
        // recording, and one queue keeps this in order with the writes before
        // it and the reads after it.
        unsafe { self.graph.replay() }.map_err(|e| failed("replaying", &e))
    }
}

fn failed(what: &str, e: &ServerError) -> ocelotl_core::OcelotlError {
    cubecl_wgpu_err(format!("{what} a recording failed: {e:?}"))
}

/// Ends a recording that an error or a panic left open: until then the queue
/// would record everything asked of it and do nothing.
struct OpenWindow<'a>(Option<&'a super::Client>);

impl Drop for OpenWindow<'_> {
    fn drop(&mut self) {
        if let Some(client) = self.0.take() {
            // The error that got us here is the one to report.
            let _ = client.stop_capture();
        }
    }
}

impl CubeClKernelBackend {
    /// Call `launches` twice, once to do them and once to record them. The
    /// recording does the same with the same memory, so between replays change
    /// inputs with [`Self::overwrite_d`]. Returned with it is what the second call
    /// returned: tensors in there hold nothing until the first replay.
    ///
    /// `launches` may start kernels and nothing else. An upload or a read in it is
    /// an error, and so is anything the device cannot record.
    ///
    /// While this runs, a thread whose queue shares a device stream with this one
    /// is refused. CubeCL has 128 streams and deals them out in turn.
    pub fn record<T>(&self, mut launches: impl FnMut() -> Result<T>) -> Result<(Recording, T)> {
        let client = gpu_device().client();
        client
            .graph_prepare()
            .map_err(|e| failed("preparing", &e))?;
        let mut window = OpenWindow(Some(&client));
        drop(launches()?);
        client.start_capture().map_err(|e| failed("starting", &e))?;
        let made = launches()?;
        window.0 = None;
        let graph = client.stop_capture().map_err(|e| failed("ending", &e))?;
        let queue = DeviceQueue::current();
        Ok((Recording { graph, queue }, made))
    }

    /// Write `values` into the memory `x` holds now. An upload gives a tensor new
    /// memory instead, which a recording would not see.
    pub fn overwrite_d(&self, x: &DeviceTensor, values: &[f32]) -> Result<()> {
        const OP: &str = "overwrite_d";
        let x = resident(OP, "x", x)?;
        super::decoder_ops::check_len(OP, "x", x, Some(values.len()))?;
        overwrite(&x.client, &x.clone_handle(), f32::as_bytes(values));
        Ok(())
    }

    /// A tensor that starts with the memory of `x`. Most kernels give the tensor
    /// they change new memory, so changing this one leaves `x` as it was.
    pub fn share_d(&self, x: &DeviceTensor) -> Result<DeviceTensor> {
        let x = resident("share_d", "x", x)?;
        let shared = self.alloc(x.len_f32)?;
        resident("share_d", "shared", &shared)?.set_handle(x.clone_handle());
        Ok(shared)
    }
}

pub(super) fn overwrite(client: &super::Client, handle: &cubecl::server::Handle, bytes: &[u8]) {
    client.write(handle, Bytes::from_bytes_vec(bytes.to_vec()));
}
