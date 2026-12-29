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
    pub(super) fn add_to(
        &self,
        kernels: &CpuKernelBackend,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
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
pub(super) mod tests {
    use std::path::PathBuf;

    use serde_json::Value;

    use super::super::reference::{
        Distance, Reference, backends, fixtures, in_f32, tiny_weights, warn_unless_rounded,
    };
    use super::super::weights::{EncoderSize, SortformerWeights};
    use super::*;

    impl Reference {
        /// Runs `encoder` stage by stage and as a whole, and holds each to its limit. Returns
        /// the largest parts of a limit used, by the stages around the blocks, by blocks
        /// alone, and by blocks in a row.
        ///
        /// In f32 the reference is NeMo. A block alone gets its own limit or block 1's,
        /// whichever is less, and block `n` of a chain `2 n` times block 1's. Where inputs
        /// are rounded to 8 bits, so are the reference's. A block alone gets its own limit,
        /// and one in a chain the limit found for the chain: attention spreads a value that
        /// falls to the other side of a step to every row, which `2 n` does not allow for.
        fn check_encoder(
            &self,
            encoder: &Encoder,
            kernels: &CpuKernelBackend,
            rounded: bool,
        ) -> [f64; 3] {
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

    /// The fixture's network, put together as the released one is. Its weights are whole
    /// numbers times a power of two, so Q8_0 holds the same values as f32.
    pub fn tiny(about: &Value, eight_bit: bool) -> Encoder {
        let mut tensors = tiny_weights(about, "encoder", eight_bit, |n| format!("encoder.{n}"));
        let size = EncoderSize {
            bands: 4,
            width: 32,
            heads: 2,
            feed_forward: 64,
            blocks: 2,
        };
        let encoder = tensors.encoder(size).unwrap();
        assert!(tensors.0.is_empty());
        encoder
    }

    /// The same encoder with every weight in f32.
    pub fn widened(encoder: &Encoder) -> Encoder {
        let mut encoder = encoder.clone();
        encoder.stack = in_f32(&encoder.stack);
        for b in &mut encoder.blocks {
            for l in [&mut b.query, &mut b.key, &mut b.value] {
                *l = in_f32(l);
            }
            for l in [&mut b.attention_out, &mut b.expand, &mut b.contract] {
                l.weight = in_f32(&l.weight);
            }
        }
        encoder
    }

    fn check_all(name: &str, nemo: &Reference, wide: &Encoder, eight_bit: &Encoder) {
        for kernels in backends() {
            for (weights, encoder) in [("f32", wide), ("Q8_0", eight_bit)] {
                let rounded = weights == "Q8_0" && kernels.rounds_q8_inputs();
                let used = nemo.check_encoder(encoder, &kernels, rounded);
                let mode = kernels.mode();
                println!(
                    "{name} {weights} {mode:?}, inputs rounded {rounded}: {used:.2?} of the limits"
                );
            }
        }
    }

    #[test]
    fn a_tiny_encoder_gives_nemos_values() {
        let nemo = Reference::read(&fixtures(), "encoder");
        let (wide, eight_bit) = (tiny(&nemo.about, false), tiny(&nemo.about, true));
        warn_unless_rounded();
        check_all("SORTFORMER_TINY", &nemo, &wide, &eight_bit);
    }

    #[test]
    fn rows_that_do_not_fit_are_refused_and_none_give_none() {
        let encoder = tiny(&Reference::read(&fixtures(), "encoder").about, false);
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
        let nemo = Reference::read(&path("OCELOTL_SORTFORMER_ENCODER"), "encoder");
        let file = SortformerWeights::from_gguf(&path("OCELOTL_SORTFORMER_GGUF")).unwrap();
        check_all("SORTFORMER", &nemo, &widened(&file.encoder), &file.encoder);
    }
}
