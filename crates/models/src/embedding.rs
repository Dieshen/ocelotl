//! What the text-embedding models have in common: how one pass over a sequence
//! becomes one vector.

use std::collections::BTreeMap;
use std::path::Path;

use ocelotl_core::{OcelotlError, Result, RuntimeError, TokenId};
use ocelotl_kernels::CpuKernelBackend;
use ocelotl_kernels::encoder::PackedLinear;
use ocelotl_kernels::pooling::{l2_normalize, mean_pool};
use ocelotl_kernels::q8_0::{Q8_0_BLOCK_BYTES, QK8_0, dequantize_rows};
use ocelotl_loader::{
    GgmlTensorType, GgufManifest, GgufMetadataValue, load_gguf_k_quant_tensors_bytes,
    load_gguf_tensors_f32,
};
use rayon::prelude::*;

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
        if !v.iter().all(|x| x.is_finite()) {
            return Err(rt(
                "the embedding is not finite: a value overflowed (on a device, try F32)".into(),
            ));
        }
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

/// Most tokens in one batch on the device: enough rows to be limited by
/// arithmetic, and scores take memory by the square of the length.
#[cfg(feature = "_gpu")]
const DEVICE_BATCH_TOKENS: usize = 2048;

/// Most tokens in one batch on the CPU. Texts shorter than this share one read
/// of the weights. 64 and 128 measured the same, and 256 slower.
const CPU_BATCH_TOKENS: usize = 64;

/// Embed `texts` on the CPU, returning them in the order given.
///
/// With enough batches to go round, each thread takes whole ones: splitting
/// every layer of a text over the pool took 50 ms a text against 35, for Harrier
/// 270m at 128 tokens. With fewer, they run in turn on the whole pool.
pub(crate) fn embed_on_cpu(
    kernels: &CpuKernelBackend,
    texts: &[&[TokenId]],
    forward: impl Fn(&CpuKernelBackend, &[&[TokenId]]) -> Result<Vec<Vec<f32>>> + Sync,
) -> Result<Vec<Vec<f32>>> {
    let lengths: Vec<usize> = texts.iter().map(|t| t.len()).collect();
    let mut batches = batches(CPU_BATCH_TOKENS, &lengths);
    // Longest first, so no thread is left with a long one at the end.
    batches.reverse();
    let run = |kernels: &CpuKernelBackend, batch: &Vec<usize>| {
        forward(
            kernels,
            &batch.iter().map(|i| texts[*i]).collect::<Vec<_>>(),
        )
    };
    let done: Vec<Vec<Vec<f32>>> = kernels.install(|| {
        if batches.len() < kernels.num_threads() {
            batches
                .iter()
                .map(|b| run(kernels, b))
                .collect::<Result<_>>()
        } else {
            let single = kernels.single_threaded();
            let work = batches.par_iter().with_max_len(1);
            work.map(|b| run(&single, b)).collect::<Result<_>>()
        }
    })?;
    let mut out = vec![Vec::new(); texts.len()];
    for (i, v) in batches.iter().flatten().zip(done.into_iter().flatten()) {
        out[*i] = v;
    }
    Ok(out)
}

/// Embed `texts` on the device in batches of similar length, returning them in
/// the order given.
#[cfg(feature = "_gpu")]
pub(crate) fn embed_in_batches(
    texts: &[&[TokenId]],
    forward: impl Fn(&[&[TokenId]]) -> Result<Vec<Vec<f32>>>,
) -> Result<Vec<Vec<f32>>> {
    let mut out = vec![Vec::new(); texts.len()];
    for batch in batches(
        DEVICE_BATCH_TOKENS,
        &texts.iter().map(|t| t.len()).collect::<Vec<_>>(),
    ) {
        let members: Vec<&[TokenId]> = batch.iter().map(|i| texts[*i]).collect();
        for (i, v) in batch.iter().zip(forward(&members)?) {
            out[*i] = v;
        }
    }
    Ok(out)
}

/// Group text indices, shortest first. The limit counts every text as long as
/// its batch's longest, which is what attention pays for.
fn batches(limit: usize, lengths: &[usize]) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by_key(|i| lengths[*i]);
    let mut out: Vec<Vec<usize>> = Vec::new();
    for i in order {
        match out.last_mut() {
            Some(batch) if (batch.len() + 1) * lengths[i] <= limit => batch.push(i),
            _ => out.push(vec![i]),
        }
    }
    out
}

/// A tensor as an embedder keeps it.
pub(crate) enum Weights {
    F32(Vec<f32>),
    /// Raw `block_q8_0` rows.
    Q8(Vec<u8>),
}

/// The tensors `names` of a GGUF, each left in 8 bits if it is Q8_0.
pub(crate) fn load_weights(
    path: &Path,
    manifest: &GgufManifest,
    names: &[String],
) -> Result<BTreeMap<String, Weights>> {
    let (q8, dense): (Vec<&String>, Vec<&String>) = names.iter().partition(|name| {
        let tensor = manifest.tensors.iter().find(|t| t.name == **name);
        tensor.is_some_and(|t| t.tensor_type == GgmlTensorType::Q8_0)
    });
    let mut all: BTreeMap<_, _> = load_gguf_tensors_f32(path, &dense)?
        .into_iter()
        .map(|t| (t.name, Weights::F32(t.values)))
        .collect();
    for t in load_gguf_k_quant_tensors_bytes(path, &q8)? {
        all.insert(t.name, Weights::Q8(t.data));
    }
    Ok(all)
}

impl Weights {
    pub(crate) fn into_f32(self) -> Vec<f32> {
        match self {
            Self::F32(v) => v,
            Self::Q8(raw) => dequantize_rows(&raw),
        }
    }

    pub(crate) fn into_linear(self, in_dim: usize, out_dim: usize) -> Result<PackedLinear> {
        match self {
            Self::F32(v) => PackedLinear::new(&v, in_dim, out_dim),
            Self::Q8(raw) => PackedLinear::from_q8_0(&raw, in_dim, out_dim),
        }
    }

    /// Append row `index` of a table `dim` wide, times `scale`.
    fn push_row(&self, index: usize, dim: usize, scale: f32, out: &mut Vec<f32>) -> Option<()> {
        match self {
            Self::F32(v) => {
                let row = v.get(index * dim..(index + 1) * dim)?;
                out.extend(row.iter().map(|x| x * scale));
            }
            Self::Q8(raw) => {
                let bytes = dim / QK8_0 * Q8_0_BLOCK_BYTES;
                let row = raw.get(index * bytes..(index + 1) * bytes)?;
                out.extend(dequantize_rows(row).iter().map(|x| x * scale));
            }
        }
        Some(())
    }
}

/// The embedding rows of every text, end to end, times `scale`.
pub(crate) fn gather_rows(
    table: &Weights,
    dim: usize,
    scale: f32,
    texts: &[&[TokenId]],
) -> Result<Vec<f32>> {
    let mut rows = Vec::with_capacity(texts.iter().map(|t| t.len()).sum::<usize>() * dim);
    for token in texts.iter().copied().flatten() {
        table
            .push_row(token.0 as usize, dim, scale, &mut rows)
            .ok_or_else(|| rt(format!("token id {} out of vocab range", token.0)))?;
    }
    Ok(rows)
}

/// NEOX cos/sin tables `[rows][head_dim / 2]` for texts laid end to end, each
/// starting again at position 0.
#[cfg(feature = "_gpu")]
pub(crate) fn rope_tables(head_dim: usize, lengths: &[usize], theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let longest = lengths.iter().copied().max().unwrap_or(0);
    let freqs: Vec<f32> = (0..half)
        .map(|i| theta.powf(-2.0 * (i as f32) / head_dim as f32))
        .collect();
    let angles = (0..longest).flat_map(|pos| freqs.iter().map(move |f| pos as f32 * f));
    let (cos, sin): (Vec<f32>, Vec<f32>) = angles.map(|a| (a.cos(), a.sin())).unzip();
    let lay = |t: &[f32]| -> Vec<f32> {
        let texts = lengths.iter().flat_map(|n| &t[..n * half]);
        texts.copied().collect()
    };
    (lay(&cos), lay(&sin))
}

/// Pool each text out of the normalized rows of a batch.
pub(crate) fn pool_texts(
    pooling: Pooling,
    rows: &[f32],
    dim: usize,
    lengths: &[usize],
) -> Result<Vec<Vec<f32>>> {
    let mut rest = rows;
    let mut pool = |n: &usize| {
        let (text, after) = rest.split_at(n * dim);
        rest = after;
        pooling.finish(&text[pooling.first_row(*n) * dim..], dim)
    };
    lengths.iter().map(&mut pool).collect()
}

/// Embed every line of token ids in `OCELOTL_BENCH_TOKENS` and write one line of
/// floats each to `OCELOTL_EMBED_OUT`. The parity tests of each model share it.
#[cfg(test)]
pub(crate) fn dump_for_parity(embed: impl Fn(&[&[TokenId]]) -> Result<Vec<Vec<f32>>>) {
    use std::io::Write;
    let out = std::env::var("OCELOTL_EMBED_OUT").expect("set OCELOTL_EMBED_OUT");
    let mut out = std::fs::File::create(out).expect("create the output file");
    let texts = bench_texts();
    let refs: Vec<&[TokenId]> = texts.iter().map(Vec::as_slice).collect();
    for v in embed(&refs).expect("embed") {
        let text: Vec<String> = v.iter().map(|x| format!("{x:e}")).collect();
        writeln!(out, "{}", text.join(" ")).expect("write");
    }
}

/// F16 when `OCELOTL_EMBED_F16` is set, for the device tests.
#[cfg(all(test, feature = "_gpu"))]
pub(crate) fn bench_precision() -> ocelotl_kernels::cubecl_backend::Precision {
    use ocelotl_kernels::cubecl_backend::Precision;
    match std::env::var("OCELOTL_EMBED_F16") {
        Ok(_) => Precision::F16,
        Err(_) => Precision::F32,
    }
}

/// The token ids of `OCELOTL_BENCH_TOKENS`, one text a line.
#[cfg(test)]
fn bench_texts() -> Vec<Vec<TokenId>> {
    let path = std::env::var("OCELOTL_BENCH_TOKENS").expect("set OCELOTL_BENCH_TOKENS");
    let id = |t: &str| TokenId(t.parse().expect("a u32 token id"));
    std::fs::read_to_string(path)
        .expect("read tokens")
        .lines()
        .map(|l| l.split_whitespace().map(id).collect())
        .collect()
}

/// Time every text of `OCELOTL_BENCH_TOKENS` as one call, after a warm-up:
/// the median of `OCELOTL_BENCH_ITERS` calls (default 5).
#[cfg(test)]
pub(crate) fn time_embeds(label: &str, embed: impl Fn(&[&[TokenId]]) -> Result<Vec<Vec<f32>>>) {
    let iters = std::env::var("OCELOTL_BENCH_ITERS").map_or(5, |s| s.parse().expect("a count"));
    let texts = bench_texts();
    let refs: Vec<&[TokenId]> = texts.iter().map(Vec::as_slice).collect();
    let tokens: usize = texts.iter().map(Vec::len).sum();
    let time = || {
        let start = std::time::Instant::now();
        embed(&refs).expect("embed");
        start.elapsed().as_secs_f64()
    };
    time();
    let mut times: Vec<f64> = (0..iters).map(|_| time()).collect();
    times.sort_by(f64::total_cmp);
    let s = times[iters / 2];
    eprintln!(
        "{label} texts={} ms_per_embed={:.3} tokens_per_s={:.1} slowest_call={:.2}x",
        texts.len(),
        s / texts.len() as f64 * 1000.0,
        tokens as f64 / s,
        times[iters - 1] / s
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
    fn batches_hold_every_text_once_within_the_limit() {
        let lengths = [700, 3, 2048, 700, 5000, 3, 650, 1];
        let got = batches(2048, &lengths);
        assert_eq!(got, [vec![7, 1, 5], vec![6, 0], vec![3], vec![2], vec![4]]);
        let texts: Vec<Vec<TokenId>> = lengths
            .iter()
            .map(|n| vec![TokenId(*n as u32); *n])
            .collect();
        let refs: Vec<&[TokenId]> = texts.iter().map(Vec::as_slice).collect();
        let want: Vec<Vec<f32>> = lengths.iter().map(|n| vec![*n as f32]).collect();
        let first = |b: &[&[TokenId]]| Ok(b.iter().map(|t| vec![t[0].0 as f32]).collect());
        // Fewer batches than threads, and more.
        for threads in [1, 2, 64] {
            let mode = ocelotl_kernels::CpuKernelMode::Optimized;
            let kernels = CpuKernelBackend::with_mode_and_threads(mode, threads).unwrap();
            let out = embed_on_cpu(&kernels, &refs, |_, b| first(b)).unwrap();
            assert_eq!(out, want, "answers come back in the order asked");
        }
        #[cfg(feature = "_gpu")]
        assert_eq!(embed_in_batches(&refs, first).unwrap(), want);
    }

    #[cfg(feature = "_gpu")]
    #[test]
    fn rope_positions_start_again_with_each_text() {
        let (cos, sin) = rope_tables(4, &[2, 3], 1e4);
        let (one_cos, one_sin) = rope_tables(4, &[3], 1e4);
        assert_eq!(cos, [&one_cos[..4], &one_cos[..]].concat());
        assert_eq!(sin, [&one_sin[..4], &one_sin[..]].concat());
    }

    #[test]
    fn an_overflowed_forward_is_an_error_and_not_a_vector() {
        assert!(Pooling::Mean.finish(&[1.0, f32::INFINITY], 2).is_err());
        assert!(Pooling::Mean.finish(&[1.0, f32::NAN], 2).is_err());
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
