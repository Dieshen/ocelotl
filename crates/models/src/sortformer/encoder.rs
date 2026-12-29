//! Sortformer's encoder on the CPU: rows of 80 ms in, rows of 80 ms out.
//!
//! Eight mel frames are joined into a row. Then come 31 blocks in which every row sees
//! every other, whether earlier or later. It is NeMo's `TransformerEncoder` as the
//! released model sets it up: norms before each layer, rotary positions, and GELU by way
//! of erf.
//!
//! [`Encoder::join`] is apart from [`Encoder::encode`] because the speaker cache holds
//! joined rows. A step encodes the cache, the queue and the new rows together, and
//! counts positions from the first of them.

use std::ops::Range;

use ocelotl_core::{InvalidRequestError, OcelotlError, Result};
use ocelotl_kernels::CpuKernelBackend;
use ocelotl_kernels::encoder::{FullAttentionShape, RopeTables};

use super::weights::{Affine, Block, Encoder, FRAMES_PER_ROW, Norm};

/// PyTorch's default, which NeMo keeps.
const NORM_EPSILON: f32 = 1e-5;
const ROPE_BASE: f32 = 10_000.0;

impl Encoder {
    /// Join mel frames, `[frame][band]`, into rows. The last row is filled up with zeros.
    pub fn join(&self, kernels: &CpuKernelBackend, mel: &[f32]) -> Result<Vec<f32>> {
        let joined = self.stack.in_features();
        let bands = joined / FRAMES_PER_ROW;
        if mel.len() % bands != 0 {
            return Err(invalid("mel", mel.len(), bands));
        }
        let mut filled = mel.to_vec();
        filled.resize(mel.len().next_multiple_of(joined), 0.0);
        let mut rows = vec![0.0; filled.len() / joined * self.stack.out_features()];
        kernels.linear_packed(&filled, &self.stack, &mut rows)?;
        Ok(rows)
    }

    /// Encode joined rows, the first at position 0.
    pub fn encode(&self, kernels: &CpuKernelBackend, rows: &[f32]) -> Result<Vec<f32>> {
        // Inside the pool, so that the stages do not each wake it from outside.
        kernels.install(|| {
            let mut x = normalized(kernels, rows, &self.embed_norm)?;
            self.run_blocks(kernels, 0..self.blocks.len(), &mut x)?;
            normalized(kernels, &x, &self.final_norm)
        })
    }

    fn run_blocks(
        &self,
        kernels: &CpuKernelBackend,
        blocks: Range<usize>,
        x: &mut [f32],
    ) -> Result<()> {
        let width = self.embed_norm.weight.len();
        let head_dim = width / self.heads;
        let rows = x.len() / width;
        let rope = RopeTables::new(head_dim, &[rows], ROPE_BASE)?;
        let attention = FullAttentionShape {
            rows,
            past: 0,
            q_heads: self.heads,
            kv_heads: self.heads,
            head_dim,
            causal: false,
            window: None,
            scale: 1.0 / (head_dim as f32).sqrt(),
        };
        for block in &self.blocks[blocks] {
            block.attend(kernels, &rope, attention, x)?;
            block.feed_forward(kernels, x)?;
        }
        Ok(())
    }
}

impl Block {
    /// `x += attention(norm(x))`
    fn attend(
        &self,
        kernels: &CpuKernelBackend,
        rope: &RopeTables,
        shape: FullAttentionShape,
        x: &mut [f32],
    ) -> Result<()> {
        let normed = normalized(kernels, x, &self.attention_norm)?;
        let mut query = vec![0.0; x.len()];
        let mut key = vec![0.0; x.len()];
        let mut value = vec![0.0; x.len()];
        kernels.linear_packed(&normed, &self.query, &mut query)?;
        kernels.linear_packed(&normed, &self.key, &mut key)?;
        kernels.linear_packed(&normed, &self.value, &mut value)?;
        kernels.rope_rows(&mut query, shape.q_heads, rope)?;
        kernels.rope_rows(&mut key, shape.kv_heads, rope)?;
        let mut heard = vec![0.0; x.len()];
        kernels.attention_full(&query, &key, &value, shape, &mut heard)?;
        self.attention_out.add_to(kernels, &heard, x)
    }

    /// `x += contract(gelu(expand(norm(x))))`
    fn feed_forward(&self, kernels: &CpuKernelBackend, x: &mut [f32]) -> Result<()> {
        let normed = normalized(kernels, x, &self.feed_forward_norm)?;
        let rows = x.len() / self.expand.weight.in_features();
        let mut wide = vec![0.0; rows * self.expand.weight.out_features()];
        self.expand.add_to(kernels, &normed, &mut wide)?;
        kernels.gelu_erf_rows(&mut wide);
        self.contract.add_to(kernels, &wide, x)
    }
}

impl Affine {
    /// `out += weight * x + bias`
    fn add_to(&self, kernels: &CpuKernelBackend, x: &[f32], out: &mut [f32]) -> Result<()> {
        let mut y = vec![0.0; out.len()];
        kernels.linear_packed(x, &self.weight, &mut y)?;
        let rows = out.chunks_exact_mut(self.bias.len());
        for (out, y) in rows.zip(y.chunks_exact(self.bias.len())) {
            for ((out, y), bias) in out.iter_mut().zip(y).zip(&self.bias) {
                *out += y + bias;
            }
        }
        Ok(())
    }
}

fn normalized(kernels: &CpuKernelBackend, x: &[f32], norm: &Norm) -> Result<Vec<f32>> {
    let width = norm.weight.len();
    if x.len() % width != 0 {
        return Err(invalid("rows", x.len(), width));
    }
    let mut out = vec![0.0; x.len()];
    kernels.layer_norm_rows(x, &norm.weight, &norm.bias, NORM_EPSILON, &mut out)?;
    Ok(out)
}

fn invalid(field: &str, values: usize, width: usize) -> OcelotlError {
    OcelotlError::InvalidRequest(InvalidRequestError {
        field: field.into(),
        message: format!("{values} values are not rows of {width}"),
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    use ocelotl_kernels::CpuKernelMode;
    use ocelotl_kernels::encoder::PackedLinear;
    use serde_json::Value;

    use super::super::weights::{EncoderSize, SortformerWeights, Tensors};
    use super::*;
    use crate::embedding::Weights;

    /// NeMo's values for every stage, and how far from them a right answer may be.
    struct Reference {
        about: Value,
        stages: Vec<(String, usize, Vec<f32>)>,
    }

    impl Reference {
        fn read(folder: &Path) -> Self {
            let file = |kind: &str| std::fs::read(folder.join(format!("encoder.{kind}"))).unwrap();
            let about: Value = serde_json::from_slice(&file("json")).unwrap();
            let values = floats(&file("f32"));
            let mut rest = values.as_slice();
            let stages = about["stages"].as_array().unwrap().iter().map(|stage| {
                let shape: Vec<usize> = serde_json::from_value(stage["shape"].clone()).unwrap();
                let (values, after) = rest.split_at(shape[0] * shape[1]);
                rest = after;
                (
                    stage["name"].as_str().unwrap().into(),
                    shape[1],
                    values.to_vec(),
                )
            });
            let stages = stages.collect();
            assert!(rest.is_empty());
            Self { about, stages }
        }

        fn stage(&self, name: &str) -> (usize, &[f32]) {
            let stage = self.stages.iter().find(|s| s.0 == name).expect(name);
            (stage.1, &stage.2)
        }

        /// How far the furthest row of `got` and the middle one are from the reference, as
        /// parts of the row.
        fn distance(&self, name: &str, got: &[f32]) -> Distance {
            let (width, want) = self.stage(name);
            assert_eq!(got.len(), want.len(), "{name}");
            let length =
                |row: &mut dyn Iterator<Item = f64>| row.map(|x| x * x).sum::<f64>().sqrt();
            let rows = got.chunks_exact(width).zip(want.chunks_exact(width));
            let mut rows: Vec<f64> = rows
                .map(|(got, want)| {
                    let mut off = got
                        .iter()
                        .zip(want)
                        .map(|(g, w)| f64::from(*g) - f64::from(*w));
                    length(&mut off) / length(&mut want.iter().map(|w| f64::from(*w)))
                })
                .collect();
            // A NaN without a sign sorts last, so it is the furthest, and fails.
            rows.iter_mut().for_each(|d| *d = d.abs());
            rows.sort_by(f64::total_cmp);
            Distance {
                furthest: rows[rows.len() - 1],
                middle: rows[rows.len() / 2],
            }
        }

        /// Fails if `got` is past `limit`, and returns the larger part of it used.
        fn hold(&self, name: &str, got: &[f32], limit: Distance) -> f64 {
            let far = self.distance(name, got);
            let parts = [far.furthest / limit.furthest, far.middle / limit.middle];
            let Distance { furthest, middle } = limit;
            assert!(
                parts.iter().all(|p| *p <= 1.0),
                "{name}: {parts:.2?} of {furthest:.1e} for the furthest row and {middle:.1e} for the middle one"
            );
            parts[0].max(parts[1])
        }

        /// Runs `encoder` stage by stage and as a whole, and holds each to its limit. Returns
        /// the largest parts of a limit used, by the stages around the blocks, by blocks
        /// alone, and by blocks in a row.
        ///
        /// In f32 the reference is NeMo. A block alone gets its own limit or block 1's,
        /// whichever is less, and block `n` of a chain `2 n` times block 1's. Where inputs
        /// are rounded to 8 bits, so are the reference's. A block alone gets its own limit,
        /// and one in a chain the limit found for the chain: attention spreads a value that
        /// falls to the other side of a step to every row, which `2 n` does not allow for.
        fn check(&self, encoder: &Encoder, kernels: &CpuKernelBackend, rounded: bool) -> [f64; 3] {
            let f32_limits = &self.about["limits"]["f32"];
            let limits = if rounded {
                &self.about["limits"]["eight_bit"]
            } else {
                f32_limits
            };
            let blocks: Vec<_> = limits["blocks"]
                .as_array()
                .unwrap()
                .iter()
                .map(Distance::read)
                .collect();
            assert_eq!(blocks.len(), encoder.blocks.len());
            let (alone, in_a_row) = match rounded {
                true => ("rounded_block_", "rounded_chain_"),
                false => ("block_", "block_"),
            };
            let end = if rounded { "" } else { "_in" };
            let nth = |kind: &str, n: usize| format!("{kind}{n:02}{end}");
            let nemo = |name: &str| self.stage(name).1;
            let chain_limit = |n: usize| match rounded {
                true => Distance::read(&limits["chain"][n - 1]),
                false => blocks[0].times(2.0 * n as f64),
            };

            let joined = encoder.join(kernels, nemo("mel")).unwrap();
            let name = if rounded { "rounded_joined" } else { "joined" };
            let mut around = self.hold(name, &joined, Distance::read(&limits["joined"]));
            let last = nemo(&format!("block_{:02}_in", blocks.len()));
            for (name, x, norm) in [
                ("block_00_in", nemo("joined"), &encoder.embed_norm),
                ("encoded", last, &encoder.final_norm),
            ] {
                let normed = normalized(kernels, x, norm).unwrap();
                around = around.max(self.hold(name, &normed, Distance::read(&f32_limits[name])));
            }

            let (mut by_one, mut by_all) = (0.0_f64, 0.0_f64);
            let mut chained = nemo("block_00_in").to_vec();
            for (i, own) in blocks.iter().enumerate() {
                let n = i + 1;
                let mut one = nemo(&format!("block_{i:02}_in")).to_vec();
                encoder.run_blocks(kernels, i..n, &mut one).unwrap();
                let limit = if rounded {
                    *own
                } else {
                    own.or_less(blocks[0])
                };
                by_one = by_one.max(self.hold(&nth(alone, n), &one, limit));
                encoder.run_blocks(kernels, i..n, &mut chained).unwrap();
                by_all = by_all.max(self.hold(&nth(in_a_row, n), &chained, chain_limit(n)));
            }
            let encoded = encoder.encode(kernels, nemo("joined")).unwrap();
            let n = blocks.len() + 1;
            let name = if rounded {
                nth(in_a_row, n)
            } else {
                "encoded".into()
            };
            by_all = by_all.max(self.hold(&name, &encoded, chain_limit(n)));
            let Distance { furthest, middle } = self.distance("encoded", &encoded);
            println!(
                "    encoded, from NeMo's f32: furthest row {furthest:.1e}, middle {middle:.1e}"
            );
            [around, by_one, by_all]
        }
    }

    /// Of a stage from its reference, for its furthest row and its middle one.
    #[derive(Debug, Clone, Copy)]
    struct Distance {
        furthest: f64,
        middle: f64,
    }

    impl Distance {
        /// A lone number is for the furthest row, and so for every row.
        fn read(limit: &Value) -> Self {
            let of = |row: &str| {
                limit
                    .as_f64()
                    .unwrap_or_else(|| limit[row].as_f64().unwrap())
            };
            Self {
                furthest: of("furthest"),
                middle: of("middle"),
            }
        }

        fn times(self, by: f64) -> Self {
            Self {
                furthest: self.furthest * by,
                middle: self.middle * by,
            }
        }

        fn or_less(self, other: Self) -> Self {
            Self {
                furthest: self.furthest.min(other.furthest),
                middle: self.middle.min(other.middle),
            }
        }
    }

    fn floats(bytes: &[u8]) -> Vec<f32> {
        let words = bytes.chunks_exact(4);
        words
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }

    fn fixtures() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/sortformer")
    }

    /// The fixture's network, put together as the released one is. Its weights are whole
    /// numbers times a power of two, so Q8_0 holds the same values as f32.
    fn tiny(about: &Value, eight_bit: bool) -> Encoder {
        let bytes = std::fs::read(fixtures().join("encoder.i8")).unwrap();
        let mut rest = bytes.as_slice();
        let mut tensors = Tensors(BTreeMap::new());
        for tensor in about["weights"].as_array().unwrap() {
            let shape: Vec<usize> = serde_json::from_value(tensor["shape"].clone()).unwrap();
            let shift = tensor["shift"].as_u64().unwrap() as u16;
            let (whole, after) = rest.split_at(shape.iter().product());
            rest = after;
            let weights = if eight_bit && shape.len() == 2 {
                // 2^-shift in f16 is its exponent alone.
                let scale = ((15 - shift) << 10).to_le_bytes();
                let blocks = whole
                    .chunks_exact(32)
                    .flat_map(|q| [&scale[..], q].concat());
                Weights::Q8(blocks.collect())
            } else {
                let scale = 0.5_f32.powi(shift.into());
                Weights::F32(whole.iter().map(|b| f32::from(*b as i8) * scale).collect())
            };
            let name = format!("encoder.{}", tensor["name"].as_str().unwrap());
            tensors.0.insert(name, weights);
        }
        let size = EncoderSize {
            bands: 4,
            width: 32,
            heads: 2,
            feed_forward: 64,
            blocks: 2,
        };
        let encoder = tensors.encoder(size).unwrap();
        assert!(rest.is_empty() && tensors.0.is_empty());
        encoder
    }

    /// The same encoder with every weight in f32.
    fn widened(encoder: &Encoder) -> Encoder {
        let wide = |l: &PackedLinear| {
            PackedLinear::new(&l.to_out_by_in(), l.in_features(), l.out_features()).unwrap()
        };
        let mut encoder = encoder.clone();
        encoder.stack = wide(&encoder.stack);
        for b in &mut encoder.blocks {
            for l in [&mut b.query, &mut b.key, &mut b.value] {
                *l = wide(l);
            }
            for l in [&mut b.attention_out, &mut b.expand, &mut b.contract] {
                l.weight = wide(&l.weight);
            }
        }
        encoder
    }

    fn backends() -> Vec<CpuKernelBackend> {
        let modes = [
            CpuKernelMode::Scalar,
            CpuKernelMode::Optimized,
            CpuKernelMode::Avx2,
        ];
        // A host without AVX2 refuses the last.
        let backends = modes.map(|m| CpuKernelBackend::with_mode_and_threads(m, 4));
        backends.into_iter().filter_map(Result::ok).collect()
    }

    fn check_all(name: &str, nemo: &Reference, wide: &Encoder, eight_bit: &Encoder) {
        for kernels in backends() {
            for (weights, encoder) in [("f32", wide), ("Q8_0", eight_bit)] {
                let rounded = weights == "Q8_0" && kernels.rounds_q8_inputs();
                let used = nemo.check(encoder, &kernels, rounded);
                let mode = kernels.mode();
                println!(
                    "{name} {weights} {mode:?}, inputs rounded {rounded}: {used:.2?} of the limits"
                );
            }
        }
    }

    #[test]
    fn a_tiny_encoder_gives_nemos_values() {
        let nemo = Reference::read(&fixtures());
        let (wide, eight_bit) = (tiny(&nemo.about, false), tiny(&nemo.about, true));
        check_all("SORTFORMER_TINY", &nemo, &wide, &eight_bit);
    }

    #[test]
    fn rows_that_do_not_fit_are_refused_and_none_give_none() {
        let encoder = tiny(&Reference::read(&fixtures()).about, false);
        let kernels = CpuKernelBackend::scalar();
        assert!(encoder.join(&kernels, &[0.0; 4 * 8 + 1]).is_err());
        assert!(encoder.encode(&kernels, &[0.0; 33]).is_err());
        assert!(encoder.join(&kernels, &[]).unwrap().is_empty());
        assert!(encoder.encode(&kernels, &[]).unwrap().is_empty());
    }

    /// The released model on a recording, against `generate_encoder.py`'s second form.
    #[test]
    #[ignore = "requires OCELOTL_SORTFORMER_GGUF and OCELOTL_SORTFORMER_ENCODER, a folder"]
    fn sortformer_encoder_gives_nemos_values() {
        let path = |name: &str| PathBuf::from(std::env::var(name).expect(name));
        let nemo = Reference::read(&path("OCELOTL_SORTFORMER_ENCODER"));
        let file = SortformerWeights::from_gguf(&path("OCELOTL_SORTFORMER_GGUF")).unwrap();
        check_all("SORTFORMER", &nemo, &widened(&file.encoder), &file.encoder);
    }
}
