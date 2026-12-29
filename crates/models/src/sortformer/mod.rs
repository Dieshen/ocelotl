//! Sortformer (NVIDIA) speaker diarization: who spoke when.
//!
//! [`diarize`] is the way in. It takes a recording through what the network
//! [hears](audio), its [encoder], the [head] that turns rows into speakers, and the
//! [choice](speaker_cache) of earlier frames the network is given again.

pub mod audio;
pub mod diarize;
pub mod encoder;
pub mod head;
#[cfg(test)]
mod reference;
pub mod speaker_cache;
pub mod weights;
