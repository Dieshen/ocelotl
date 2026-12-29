//! Sortformer (NVIDIA) speaker diarization: who spoke when.
//!
//! Here are what the network hears, its encoder, the head that turns rows into speakers,
//! and which earlier frames the network is given again. The loop that runs a whole
//! recording through them is not here yet.

pub mod audio;
pub mod encoder;
pub mod head;
#[cfg(test)]
mod reference;
pub mod speaker_cache;
pub mod weights;
