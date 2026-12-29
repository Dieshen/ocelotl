//! Sortformer (NVIDIA) speaker diarization: who spoke when.
//!
//! Two ends of it are here: what the network hears, and which earlier frames it is
//! given again. The network between them is not.

pub mod audio;
pub mod speaker_cache;
