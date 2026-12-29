//! The weights of `Nemotron-3-Diarization`, from its GGUF
//! (`general.architecture = sortformer`).
//!
//! The network's shape is fixed here rather than read from the file. A file that
//! says anything else, in its settings or in the name, shape or type of a tensor, is
//! refused: most differences would still run, and give wrong speakers.

use std::collections::BTreeMap;
use std::path::Path;

use ocelotl_core::{OcelotlError, Result, RuntimeError};
use ocelotl_kernels::encoder::PackedLinear;
use ocelotl_loader::{GgmlTensorType, GgufManifest, GgufMetadataValue, inspect_gguf};

use super::audio::MEL_BANDS;
use crate::audio::nemo::FFT_BINS;
use crate::embedding::{Weights, load_weights};

/// Blocks of the encoder.
pub const BLOCKS: usize = 31;
/// Width of the encoder.
pub const WIDTH: usize = 512;
/// Attention heads of a block.
pub const HEADS: usize = 8;
/// Width inside a block's feed-forward layer.
pub const FEED_FORWARD: usize = 2_048;
/// Width of the layers after the encoder.
pub const HEAD_WIDTH: usize = 192;
/// Mel frames joined into one row of the encoder, and outputs made from each.
pub const FRAMES_PER_ROW: usize = 8;
/// Speakers told apart.
pub const SPEAKERS: usize = 8;
/// Rows the upsampler sees at once: the one before, its own and the next.
pub const UPSAMPLE_KERNEL: usize = 3;

/// A LayerNorm.
#[derive(Debug, Clone)]
pub struct Norm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// A linear layer with a bias.
#[derive(Debug, Clone)]
pub struct Affine {
    pub weight: PackedLinear,
    pub bias: Vec<f32>,
}

/// One block of the encoder.
#[derive(Debug, Clone)]
pub struct Block {
    pub attention_norm: Norm,
    pub query: PackedLinear,
    pub key: PackedLinear,
    pub value: PackedLinear,
    pub attention_out: Affine,
    pub feed_forward_norm: Norm,
    pub expand: Affine,
    pub contract: Affine,
}

/// What turns the encoder's rows into speakers, which [`super::head`] runs.
#[derive(Debug, Clone)]
pub struct Head {
    /// From the encoder's width to the head's.
    pub project: Affine,
    /// From [`UPSAMPLE_KERNEL`] rows end to end, the earliest first, to
    /// [`FRAMES_PER_ROW`] rows. In the file it is a convolution.
    pub upsample: Affine,
    pub hidden: Affine,
    pub speakers: Affine,
}

/// The encoder, which [`super::encoder`] runs.
#[derive(Debug, Clone)]
pub struct Encoder {
    pub heads: usize,
    /// From [`FRAMES_PER_ROW`] joined mel frames to one row.
    pub stack: PackedLinear,
    pub embed_norm: Norm,
    pub blocks: Vec<Block>,
    pub final_norm: Norm,
}

/// Every weight that inference reads. Linear layers in Q8_0 stay in 8 bits.
#[derive(Debug, Clone)]
pub struct SortformerWeights {
    /// `[band][bin]`, for [`super::audio::FrontEnd`].
    pub filterbank: Vec<f32>,
    /// The row that stands for silence in the speaker cache.
    pub silence: Vec<f32>,
    pub encoder: Encoder,
    pub head: Head,
}

impl SortformerWeights {
    pub fn from_gguf(path: &Path) -> Result<Self> {
        let manifest = inspect_gguf(path)?;
        check(&manifest)?;
        let names: Vec<String> = tensors()
            .into_iter()
            .map(|t| t.name)
            .filter(|name| !name.starts_with(TRAINING_ONLY))
            .collect();
        let mut file = Tensors(load_weights(path, &manifest, &names)?);

        let weights = Self {
            filterbank: file.take("preprocessor.fb")?.into_f32(),
            silence: file.take("learnable_sil_emb")?.into_f32(),
            encoder: file.encoder(EncoderSize::RELEASED)?,
            head: file.head(HeadSize::RELEASED)?,
        };
        match file.0.keys().next() {
            None => Ok(weights),
            Some(name) => Err(refused(format!("tensor `{name}` was read but not used"))),
        }
    }
}

/// What the encoder's tensors do not say by themselves.
#[derive(Debug, Clone, Copy)]
pub(super) struct EncoderSize {
    pub bands: usize,
    pub width: usize,
    pub heads: usize,
    pub feed_forward: usize,
    pub blocks: usize,
}

impl EncoderSize {
    const RELEASED: Self = Self {
        bands: MEL_BANDS,
        width: WIDTH,
        heads: HEADS,
        feed_forward: FEED_FORWARD,
        blocks: BLOCKS,
    };
}

/// The same for the head.
#[derive(Debug, Clone, Copy)]
pub(super) struct HeadSize {
    pub width: usize,
    pub inner: usize,
    pub speakers: usize,
}

impl HeadSize {
    const RELEASED: Self = Self {
        width: WIDTH,
        inner: HEAD_WIDTH,
        speakers: SPEAKERS,
    };
}

/// Tensors read and not yet used.
pub(super) struct Tensors(pub BTreeMap<String, Weights>);

impl Tensors {
    fn take(&mut self, name: &str) -> Result<Weights> {
        self.0
            .remove(name)
            .ok_or_else(|| refused(format!("tensor `{name}` was not read")))
    }

    /// In a function of its own so that a test can put a small encoder together with it.
    pub(super) fn encoder(&mut self, size: EncoderSize) -> Result<Encoder> {
        let (width, wide) = (size.width, size.feed_forward);
        let blocks = (0..size.blocks)
            .map(|i| {
                let name = |s: &str| format!("encoder.layers.{i}.{s}");
                let [query, key, value] = split_qkv(self.take(&name("attn.w_qkv.weight"))?);
                Ok(Block {
                    attention_norm: self.norm(&name("norm1"))?,
                    query: query.into_linear(width, width)?,
                    key: key.into_linear(width, width)?,
                    value: value.into_linear(width, width)?,
                    attention_out: self.affine(&name("attn.out_proj"), width, width)?,
                    feed_forward_norm: self.norm(&name("norm2"))?,
                    expand: self.affine(&name("ffn.net.0"), width, wide)?,
                    contract: self.affine(&name("ffn.net.3"), wide, width)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Encoder {
            heads: size.heads,
            stack: self
                .take("encoder.pre_encode.proj.weight")?
                .into_linear(FRAMES_PER_ROW * size.bands, width)?,
            embed_norm: self.norm("encoder.embed_norm")?,
            blocks,
            final_norm: self.norm("encoder.final_norm")?,
        })
    }

    /// Apart from `from_gguf` for the same reason as [`Self::encoder`].
    pub(super) fn head(&mut self, size: HeadSize) -> Result<Head> {
        let inner = size.inner;
        let kernel = self.take("subpixel_upsample.weight")?.into_f32();
        let upsample = PackedLinear::new(
            &by_row_then_value(&kernel, inner),
            UPSAMPLE_KERNEL * inner,
            FRAMES_PER_ROW * inner,
        )?;
        Ok(Head {
            project: self.affine("encoder_proj", size.width, inner)?,
            upsample: Affine {
                weight: upsample,
                bias: self.take("subpixel_upsample.bias")?.into_f32(),
            },
            hidden: self.affine("head.first_hidden_to_hidden", inner, inner)?,
            speakers: self.affine("head.single_hidden_to_spks", inner, size.speakers)?,
        })
    }

    fn norm(&mut self, name: &str) -> Result<Norm> {
        Ok(Norm {
            weight: self.take(&format!("{name}.weight"))?.into_f32(),
            bias: self.take(&format!("{name}.bias"))?.into_f32(),
        })
    }

    fn affine(&mut self, name: &str, inputs: usize, outputs: usize) -> Result<Affine> {
        Ok(Affine {
            weight: self
                .take(&format!("{name}.weight"))?
                .into_linear(inputs, outputs)?,
            bias: self.take(&format!("{name}.bias"))?.into_f32(),
        })
    }
}

/// One matrix makes queries, keys and values: a third of its outputs each, in that
/// order. An output is a row, and Q8_0 blocks lie within a row, so 8-bit weights are
/// split as they are.
fn split_qkv(weights: Weights) -> [Weights; 3] {
    fn thirds<T: Clone>(all: &[T]) -> [Vec<T>; 3] {
        let third = all.len() / 3;
        [0, 1, 2].map(|i| all[i * third..(i + 1) * third].to_vec())
    }
    match weights {
        Weights::F32(all) => thirds(&all).map(Weights::F32),
        Weights::Q8(all) => thirds(&all).map(Weights::Q8),
    }
}

/// A convolution's weights, `[output][value][row]`, as `[output][row][value]`: those of a
/// linear layer over its rows end to end.
fn by_row_then_value(kernel: &[f32], values: usize) -> Vec<f32> {
    let one_output = |of: &[f32]| -> Vec<f32> {
        (0..UPSAMPLE_KERNEL * values)
            .map(|i| of[i % values * UPSAMPLE_KERNEL + i / values])
            .collect()
    };
    kernel
        .chunks_exact(UPSAMPLE_KERNEL * values)
        .flat_map(one_output)
        .collect()
}

/// A third output head, used to train the model and by nothing here.
const TRAINING_ONLY: &str = "head.activity_head.";

/// A tensor the file must have.
struct Tensor {
    name: String,
    /// In the file's order, the innermost dimension first.
    shape: Vec<usize>,
    /// The weight of a linear layer, which may be in Q8_0.
    linear: bool,
}

/// All 360 of them.
fn tensors() -> Vec<Tensor> {
    let mut all = Vec::new();
    let mut add = |name: String, shape: &[usize], linear| {
        all.push(Tensor {
            name,
            shape: shape.to_vec(),
            linear,
        });
    };
    add("preprocessor.fb".into(), &[FFT_BINS, MEL_BANDS], false);
    add("learnable_sil_emb".into(), &[WIDTH], false);
    let joined = FRAMES_PER_ROW * MEL_BANDS;
    add(
        "encoder.pre_encode.proj.weight".into(),
        &[joined, WIDTH],
        true,
    );

    let mut norms = vec!["encoder.embed_norm".into(), "encoder.final_norm".into()];
    let mut affine = vec![
        ("encoder_proj".into(), WIDTH, HEAD_WIDTH),
        ("head.first_hidden_to_hidden".into(), HEAD_WIDTH, HEAD_WIDTH),
        ("head.single_hidden_to_spks".into(), HEAD_WIDTH, SPEAKERS),
        (format!("{TRAINING_ONLY}1"), HEAD_WIDTH, 3),
    ];
    for i in 0..BLOCKS {
        let name = |s: &str| format!("encoder.layers.{i}.{s}");
        add(name("attn.w_qkv.weight"), &[WIDTH, 3 * WIDTH], true);
        norms.extend([name("norm1"), name("norm2")]);
        affine.extend([
            (name("attn.out_proj"), WIDTH, WIDTH),
            (name("ffn.net.0"), WIDTH, FEED_FORWARD),
            (name("ffn.net.3"), FEED_FORWARD, WIDTH),
        ]);
    }
    for (name, width) in norms
        .into_iter()
        .map(|name| (name, WIDTH))
        .chain([(format!("{TRAINING_ONLY}0"), HEAD_WIDTH)])
    {
        add(format!("{name}.weight"), &[width], false);
        add(format!("{name}.bias"), &[width], false);
    }
    for (name, inputs, outputs) in affine {
        add(format!("{name}.weight"), &[inputs, outputs], true);
        add(format!("{name}.bias"), &[outputs], false);
    }
    let upsampled = FRAMES_PER_ROW * HEAD_WIDTH;
    add(
        "subpixel_upsample.weight".into(),
        &[UPSAMPLE_KERNEL, HEAD_WIDTH, upsampled],
        false,
    );
    add("subpixel_upsample.bias".into(), &[upsampled], false);
    all
}

/// The settings that change what the network computes, or what it is given.
fn settings() -> Vec<(&'static str, GgufMetadataValue)> {
    use GgufMetadataValue::{Bool, F32, U32};
    let text = |value: &str| GgufMetadataValue::String(value.into());
    let size = |value: usize| U32(value as u32);
    vec![
        ("general.architecture", text("sortformer")),
        ("sortformer.version", text("v3")),
        ("sortformer.encoder.type", text("transformer_rope")),
        ("sortformer.encoder.d_model", size(WIDTH)),
        ("sortformer.encoder.n_layers", size(BLOCKS)),
        ("sortformer.encoder.n_heads", size(HEADS)),
        ("sortformer.encoder.d_ff", size(FEED_FORWARD)),
        ("sortformer.encoder.feat_in", size(MEL_BANDS)),
        (
            "sortformer.encoder.subsampling_type",
            text("feature_stacking"),
        ),
        (
            "sortformer.encoder.subsampling_factor",
            size(FRAMES_PER_ROW),
        ),
        ("sortformer.encoder.xscaling", Bool(false)),
        ("sortformer.encoder.use_bias", Bool(true)),
        ("sortformer.encoder.qkv_bias", Bool(false)),
        ("sortformer.encoder.qk_norm", Bool(false)),
        ("sortformer.encoder.pre_block_norm", Bool(true)),
        ("sortformer.encoder.rope_base", F32(10_000.0)),
        ("sortformer.encoder.rotary_fraction", F32(1.0)),
        ("sortformer.transformer.n_layers", U32(0)),
        ("sortformer.transformer.hidden_size", size(HEAD_WIDTH)),
        ("sortformer.num_speakers", size(SPEAKERS)),
        ("sortformer.high_resolution", Bool(true)),
        ("sortformer.output_subsampling_factor", U32(1)),
        ("sortformer.upsample_factor", size(FRAMES_PER_ROW)),
        ("sortformer.learnable_silence", Bool(true)),
        ("sortformer.preprocessor.sample_rate", U32(16_000)),
        ("sortformer.preprocessor.window_size", F32(0.025)),
        ("sortformer.preprocessor.window_stride", F32(0.01)),
        ("sortformer.preprocessor.n_fft", U32(512)),
        ("sortformer.preprocessor.features", size(MEL_BANDS)),
        ("sortformer.preprocessor.normalize", text("NA")),
        ("sortformer.preprocessor.preemph", F32(0.97)),
        (
            "sortformer.preprocessor.log_zero_guard",
            F32(1.0 / 16_777_216.0),
        ),
    ]
}

fn check(manifest: &GgufManifest) -> Result<()> {
    for (key, expected) in settings() {
        match manifest.metadata_value(key) {
            Some(value) if *value == expected => {}
            found => {
                return Err(refused(format!("`{key}` is {found:?}, not {expected:?}")));
            }
        }
    }
    let mut found = BTreeMap::new();
    for tensor in &manifest.tensors {
        if found.insert(tensor.name.as_str(), tensor).is_some() {
            return Err(refused(format!("tensor `{}` is there twice", tensor.name)));
        }
    }
    for Tensor {
        name,
        shape,
        linear,
    } in tensors()
    {
        let tensor = found
            .remove(name.as_str())
            .ok_or_else(|| refused(format!("tensor `{name}` is missing")))?;
        if tensor.shape != shape {
            return Err(refused(format!(
                "tensor `{name}` has the shape {:?}, not {shape:?}",
                tensor.shape
            )));
        }
        match tensor.tensor_type {
            GgmlTensorType::F32 | GgmlTensorType::F16 => {}
            GgmlTensorType::Q8_0 if linear => {}
            other => {
                return Err(refused(format!("tensor `{name}` is in {other:?}")));
            }
        }
    }
    match found.keys().next() {
        None => Ok(()),
        Some(name) => Err(refused(format!("tensor `{name}` is not part of the model"))),
    }
}

fn refused(message: String) -> OcelotlError {
    OcelotlError::Runtime(RuntimeError {
        message: format!("Sortformer GGUF: {message}"),
    })
}

#[cfg(test)]
mod tests {
    use ocelotl_kernels::q8_0::{Q8_0_BLOCK_BYTES, QK8_0};
    use ocelotl_loader::{
        GgmlTensorType, GgufMetadataEntry, GgufTensorEntry, load_gguf_tensor_dequantized_f32,
    };

    use super::*;

    fn header() -> GgufManifest {
        GgufManifest {
            version: 3,
            metadata: settings()
                .into_iter()
                .map(|(key, value)| GgufMetadataEntry {
                    key: key.into(),
                    value,
                })
                .collect(),
            tensors: tensors()
                .into_iter()
                .map(|t| GgufTensorEntry {
                    tensor_type: match t.linear {
                        true => GgmlTensorType::Q8_0,
                        false => GgmlTensorType::F32,
                    },
                    name: t.name,
                    shape: t.shape,
                    offset: 0,
                    file_offset: 0,
                    byte_len: None,
                })
                .collect(),
            alignment: 32,
            data_start: 0,
            file_len: 0,
        }
    }

    #[test]
    fn a_header_that_is_not_this_model_is_refused() {
        type Change = fn(&mut GgufManifest);
        fn tensor<'a>(m: &'a mut GgufManifest, name: &str) -> &'a mut GgufTensorEntry {
            m.tensors.iter_mut().find(|t| t.name == name).unwrap()
        }
        fn set(m: &mut GgufManifest, key: &str, value: GgufMetadataValue) {
            m.metadata.iter_mut().find(|e| e.key == key).unwrap().value = value;
        }
        check(&header()).unwrap();
        assert_eq!(header().tensors.len(), 360);
        let changes: [(Change, &str); 9] = [
            (
                |m| {
                    set(
                        m,
                        "general.architecture",
                        GgufMetadataValue::String("asr".into()),
                    )
                },
                "general.architecture",
            ),
            (
                |m| {
                    set(
                        m,
                        "sortformer.encoder.rope_base",
                        GgufMetadataValue::F32(1e6),
                    )
                },
                "rope_base",
            ),
            (
                |m| m.metadata.retain(|e| e.key != "sortformer.encoder.qk_norm"),
                "qk_norm",
            ),
            (
                |m| {
                    m.tensors
                        .retain(|t| t.name != "encoder.layers.30.norm2.bias")
                },
                "encoder.layers.30.norm2.bias",
            ),
            (
                |m| {
                    let mut extra = m.tensors[0].clone();
                    extra.name = "encoder.layers.31.norm1.bias".into();
                    m.tensors.push(extra);
                },
                "encoder.layers.31.norm1.bias",
            ),
            (
                |m| {
                    let twice = m.tensors[7].clone();
                    m.tensors.push(twice);
                },
                "twice",
            ),
            (
                |m| {
                    tensor(m, "encoder.layers.3.attn.w_qkv.weight")
                        .shape
                        .reverse()
                },
                "encoder.layers.3.attn.w_qkv.weight",
            ),
            (
                |m| tensor(m, "encoder.final_norm.bias").tensor_type = GgmlTensorType::Q8_0,
                "encoder.final_norm.bias",
            ),
            (
                |m| tensor(m, "encoder_proj.weight").tensor_type = GgmlTensorType::Q4K,
                "encoder_proj.weight",
            ),
        ];
        for (change, named) in changes {
            let mut header = header();
            change(&mut header);
            let error = check(&header).expect_err(named).to_string();
            assert!(error.contains(named), "{named}: {error}");
        }
    }

    #[test]
    fn queries_keys_and_values_are_the_rows_in_that_order() {
        // Two outputs of 32 inputs for each of the three.
        let rows = |first: f32| (0..2 * 32).map(|i| first + i as f32).collect::<Vec<_>>();
        let all = [rows(0.0), rows(100.0), rows(200.0)].concat();
        for (part, first) in split_qkv(Weights::F32(all))
            .into_iter()
            .zip([0.0, 100.0, 200.0])
        {
            assert_eq!(part.into_f32(), rows(first));
        }

        let row = 32 / QK8_0 * Q8_0_BLOCK_BYTES;
        let raw: Vec<u8> = (0..6 * row).map(|i| (i / row) as u8).collect();
        for (part, first) in split_qkv(Weights::Q8(raw)).into_iter().zip([0, 2, 4]) {
            let Weights::Q8(part) = part else {
                panic!("no longer in 8 bits");
            };
            assert_eq!(part, [vec![first; row], vec![first + 1; row]].concat());
        }
    }

    /// Every weight of the real file ends up in its place.
    #[test]
    #[ignore = "requires OCELOTL_SORTFORMER_GGUF"]
    fn sortformer_weights_are_the_files() {
        let path = std::env::var("OCELOTL_SORTFORMER_GGUF").expect("OCELOTL_SORTFORMER_GGUF");
        let path = Path::new(&path);
        let w = SortformerWeights::from_gguf(path).unwrap();
        let file = |name: &str| load_gguf_tensor_dequantized_f32(path, name).unwrap().values;
        let mut seen = 0;
        let mut same = |got: &[f32], name: &str| {
            assert!(got == file(name), "{name}");
            seen += 1;
        };
        same(&w.filterbank, "preprocessor.fb");
        same(&w.silence, "learnable_sil_emb");
        same(
            &w.encoder.stack.to_out_by_in(),
            "encoder.pre_encode.proj.weight",
        );
        same(&w.encoder.embed_norm.weight, "encoder.embed_norm.weight");
        same(&w.encoder.embed_norm.bias, "encoder.embed_norm.bias");
        assert_eq!(w.encoder.blocks.len(), 31);
        for (i, b) in w.encoder.blocks.iter().enumerate() {
            let name = |s: &str| format!("encoder.layers.{i}.{s}");
            let qkv = [&b.query, &b.key, &b.value].map(PackedLinear::to_out_by_in);
            assert!(
                [
                    &b.query,
                    &b.value,
                    &b.attention_out.weight,
                    &b.expand.weight
                ]
                .iter()
                .all(|l| l.to_q8_0().is_some()),
                "block {i} is no longer in 8 bits"
            );
            same(&b.attention_norm.weight, &name("norm1.weight"));
            same(&b.attention_norm.bias, &name("norm1.bias"));
            same(&qkv.concat(), &name("attn.w_qkv.weight"));
            same(
                &b.attention_out.weight.to_out_by_in(),
                &name("attn.out_proj.weight"),
            );
            same(&b.attention_out.bias, &name("attn.out_proj.bias"));
            same(&b.feed_forward_norm.weight, &name("norm2.weight"));
            same(&b.feed_forward_norm.bias, &name("norm2.bias"));
            same(&b.expand.weight.to_out_by_in(), &name("ffn.net.0.weight"));
            same(&b.expand.bias, &name("ffn.net.0.bias"));
            same(&b.contract.weight.to_out_by_in(), &name("ffn.net.3.weight"));
            same(&b.contract.bias, &name("ffn.net.3.bias"));
        }
        same(&w.encoder.final_norm.weight, "encoder.final_norm.weight");
        same(&w.encoder.final_norm.bias, "encoder.final_norm.bias");
        same(&w.head.project.weight.to_out_by_in(), "encoder_proj.weight");
        same(&w.head.project.bias, "encoder_proj.bias");
        // Back to a convolution: output, value, row.
        let rows = w.head.upsample.weight.to_out_by_in();
        let kernel: Vec<f32> = rows
            .chunks_exact(3 * 192)
            .flat_map(|of| (0..3 * 192).map(|i| of[i % 3 * 192 + i / 3]))
            .collect();
        same(&kernel, "subpixel_upsample.weight");
        same(&w.head.upsample.bias, "subpixel_upsample.bias");
        same(
            &w.head.hidden.weight.to_out_by_in(),
            "head.first_hidden_to_hidden.weight",
        );
        same(&w.head.hidden.bias, "head.first_hidden_to_hidden.bias");
        same(
            &w.head.speakers.weight.to_out_by_in(),
            "head.single_hidden_to_spks.weight",
        );
        same(&w.head.speakers.bias, "head.single_hidden_to_spks.bias");
        // All but the activity head, which only training reads.
        assert_eq!(seen, 360 - 4);
    }
}
