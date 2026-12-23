//! What the text-embedding models have in common: how one pass over a sequence
//! becomes one vector.

use ocelotl_core::{OcelotlError, Result, RuntimeError, TokenId};
use ocelotl_kernels::pooling::{l2_normalize, mean_pool};
use ocelotl_loader::{GgufManifest, GgufMetadataValue};

fn rt(message: String) -> OcelotlError {
    OcelotlError::Runtime(RuntimeError { message })
}

/// Which hidden states the sentence vector is taken from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pooling {
    /// The average of every token, BOS and EOS included.
    Mean,
    /// The last token alone, which must be `eos`: the model was trained to write
    /// the sentence there. Only meaningful with causal attention, where it is
    /// the one that saw them all.
    LastToken { eos: TokenId },
}

impl Pooling {
    /// From `<arch>.pooling_type`, in llama.cpp's numbering. A file that states
    /// none, or one we do not implement, is refused: every pooling yields a
    /// plausible unit vector, so a guess would be wrong without looking wrong.
    pub(crate) fn from_manifest(m: &GgufManifest, arch: &str) -> Result<Self> {
        let key = format!("{arch}.pooling_type");
        match m.metadata_value(&key) {
            Some(GgufMetadataValue::U32(1)) => Ok(Self::Mean),
            Some(GgufMetadataValue::U32(3)) => {
                match m.metadata_value("tokenizer.ggml.eos_token_id") {
                    Some(GgufMetadataValue::U32(id)) => Ok(Self::LastToken { eos: TokenId(*id) }),
                    other => Err(rt(format!(
                        "last-token pooling needs `tokenizer.ggml.eos_token_id`, found {other:?}"
                    ))),
                }
            }
            other => Err(rt(format!(
                "embedding GGUF `{key}` is {other:?}; mean (1) and last token (3) are supported"
            ))),
        }
    }

    /// Refuse a sequence this pooling would read the wrong token from.
    ///
    /// Leaving EOS off still gives a unit vector of the right length, and it is
    /// an easy mistake: llama.cpp's own `llama-tokenize` omits it for the
    /// vocabulary `llama-embedding` adds it to. Measured on Harrier 0.6b, the
    /// result is a cosine of 0.71 to 0.75 with the right answer.
    pub(crate) fn check(self, tokens: &[TokenId]) -> Result<()> {
        match (self, tokens.last()) {
            (_, None) => Err(rt("embed requires at least one token".into())),
            (Self::LastToken { eos }, Some(last)) if *last != eos => Err(rt(format!(
                "this model's embedding is read from a final EOS token ({}), but the sequence ends in {}",
                eos.0, last.0
            ))),
            _ => Ok(()),
        }
    }

    /// The first row [`Self::finish`] needs, so a caller may normalize or read
    /// back only `first_row(seq)..seq`.
    pub(crate) fn first_row(self, seq: usize) -> usize {
        match self {
            Self::Mean => 0,
            Self::LastToken { .. } => seq - 1,
        }
    }

    /// Pool the rows from [`Self::first_row`] on and L2-normalize.
    pub(crate) fn finish(self, rows: &[f32], dim: usize) -> Result<Vec<f32>> {
        let mut v = mean_pool(rows, rows.len() / dim, dim)?;
        l2_normalize(&mut v);
        Ok(v)
    }
}

/// `<arch>.attention.causal`. Absent means causal, llama.cpp's default and the
/// ordinary state of the decoder architectures embedders are built from.
pub(crate) fn is_causal(m: &GgufManifest, arch: &str) -> Result<bool> {
    let key = format!("{arch}.attention.causal");
    match m.metadata_value(&key) {
        None => Ok(true),
        Some(GgufMetadataValue::Bool(b)) => Ok(*b),
        Some(other) => Err(rt(format!(
            "embedding GGUF `{key}` is not a bool: {other:?}"
        ))),
    }
}

/// Per-position NEOX cos/sin tables `[n_positions * head_dim/2]`.
#[cfg(feature = "_gpu")]
pub(crate) fn rope_tables(head_dim: usize, n_positions: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = Vec::with_capacity(n_positions * half);
    let mut sin = Vec::with_capacity(n_positions * half);
    for pos in 0..n_positions {
        for i in 0..half {
            let inv_freq = theta.powf(-2.0 * (i as f32) / head_dim as f32);
            let angle = pos as f32 * inv_freq;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    (cos, sin)
}

/// Embed every line of token ids in `OCELOTL_BENCH_TOKENS` and write one line of
/// floats each to `OCELOTL_EMBED_OUT`. The parity tests of each model share it.
#[cfg(test)]
pub(crate) fn dump_for_parity(embed: impl Fn(&[TokenId]) -> Result<Vec<f32>>) {
    use std::io::Write;
    let tokens = std::env::var("OCELOTL_BENCH_TOKENS").expect("set OCELOTL_BENCH_TOKENS");
    let out = std::env::var("OCELOTL_EMBED_OUT").expect("set OCELOTL_EMBED_OUT");
    let mut out = std::fs::File::create(out).expect("create the output file");
    for line in std::fs::read_to_string(tokens)
        .expect("read tokens")
        .lines()
    {
        let ids: Vec<_> = line
            .split_whitespace()
            .map(|t| TokenId(t.parse().expect("a u32 token id")))
            .collect();
        let v = embed(&ids).expect("embed");
        let text: Vec<String> = v.iter().map(|x| format!("{x:e}")).collect();
        writeln!(out, "{}", text.join(" ")).expect("write");
    }
}

/// Time `OCELOTL_BENCH_ITERS` embeds (default 64), one at a time, over the lines
/// of `OCELOTL_BENCH_TOKENS`, after one embed of each to warm up.
#[cfg(all(test, feature = "_gpu"))]
pub(crate) fn time_embeds(label: &str, embed: impl Fn(&[TokenId]) -> Result<Vec<f32>>) {
    let path = std::env::var("OCELOTL_BENCH_TOKENS").expect("set OCELOTL_BENCH_TOKENS");
    let iters: usize = std::env::var("OCELOTL_BENCH_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let prompts: Vec<Vec<TokenId>> = std::fs::read_to_string(path)
        .expect("read tokens")
        .lines()
        .map(|l| l.split_whitespace())
        .map(|ids| {
            ids.map(|t| TokenId(t.parse().expect("a u32 token id")))
                .collect()
        })
        .collect();
    for p in &prompts {
        embed(p).expect("warm up");
    }
    let start = std::time::Instant::now();
    let mut tokens = 0;
    for p in prompts.iter().cycle().take(iters) {
        embed(p).expect("embed");
        tokens += p.len();
    }
    let s = start.elapsed().as_secs_f64();
    eprintln!(
        "{label} embeds={iters} ms_per_embed={:.3} tokens_per_s={:.1}",
        s / iters as f64 * 1000.0,
        tokens as f64 / s
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sequence_without_its_eos_is_refused_only_where_eos_is_read() {
        let (with, without) = ([TokenId(5), TokenId(1)], [TokenId(5)]);
        let last = Pooling::LastToken { eos: TokenId(1) };
        assert!(last.check(&with).is_ok());
        assert!(last.check(&without).is_err());
        assert!(Pooling::Mean.check(&without).is_ok());
        assert!(Pooling::Mean.check(&[]).is_err() && last.check(&[]).is_err());
    }

    #[test]
    fn last_token_pooling_takes_only_the_last_row() {
        let hidden = [9.0, 9.0, 3.0, 4.0];
        let p = Pooling::LastToken { eos: TokenId(1) };
        let v = p.finish(&hidden[p.first_row(2) * 2..], 2).unwrap();
        assert_eq!(v, [0.6, 0.8]);
        let p = Pooling::Mean;
        let v = p.finish(&hidden[p.first_row(2) * 2..], 2).unwrap();
        let n = (6.0_f32 * 6.0 + 6.5 * 6.5).sqrt();
        assert!((v[0] - 6.0 / n).abs() < 1e-6 && (v[1] - 6.5 / n).abs() < 1e-6);
    }
}
