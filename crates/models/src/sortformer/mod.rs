//! Sortformer (NVIDIA) speaker diarization: who spoke when.
//!
//! Here are what the network hears, its encoder, and which earlier frames it is given
//! again. What turns the encoder's rows into speakers is not here yet.

pub mod audio;
pub mod encoder;
pub mod speaker_cache;
pub mod weights;
