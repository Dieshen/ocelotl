//! Qwen-family model implementations.
//!
//! Each family is its own submodule (`qwen2_5`, `qwen35`, `qwen3_5`). The publicly
//! visible family types are re-exported at this level so call sites read
//! `ocelotl_models::qwen::Qwen2_5Model` rather than exposing the internal
//! per-family file layout (`qwen2_5/config.rs`, `qwen2_5/model.rs`, etc.).

pub mod pplx_embed;
pub mod qwen2_5;
pub mod qwen35;
pub mod qwen3_5;

#[cfg(feature = "_gpu")]
pub use pplx_embed::PplxEmbedGpu;
pub use pplx_embed::{Harrier06bModel, PplxEmbedConfig, PplxEmbedModel};
pub use qwen2_5::{
    Qwen2_5Config, Qwen2_5LayerWeights, Qwen2_5Model, Qwen2_5Weights, required_tensor_names,
    transpose_2d, validate_qwen2_5_tensors,
};
pub use qwen3_5::{Qwen3_5Config, parse_qwen3_5_config_json};
#[cfg(feature = "_gpu")]
pub use qwen35::device::{Qwen35DeviceModel, Qwen35DeviceState};
pub use qwen35::{ExpertsShape, FeedForward, Qwen35Config, Qwen35Model, Qwen35State};
