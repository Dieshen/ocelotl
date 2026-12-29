//! Sortformer (NVIDIA) speaker diarization: who spoke when.
//!
//! Two ends of it are here: what the network hears, and which earlier frames it is
//! given again. Of the network between them there are only the weights.

pub mod audio;
pub mod speaker_cache;
pub mod weights;
