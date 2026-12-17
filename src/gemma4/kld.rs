//! Scores logits against a llama.cpp `--kl-divergence-base` file, with the
//! same arithmetic as llama.cpp's `tools/perplexity/perplexity.cpp` at the
//! pinned tag in `fixtures/gemma4/llama_cpp_reference.json`.
//!
//! File layout written by `llama-perplexity --kl-divergence-base`:
//! `"_logits_"`, then `n_ctx`, `n_vocab`, `n_chunk` as 32-bit integers, then
//! `n_ctx * n_chunk` token ids, then for each chunk `n_ctx - 1 - n_ctx / 2`
//! records of `nv = 2 * ((n_vocab + 1) / 2) + 4` little-endian `u16`. A record
//! starts with two `f32` (scale, minimum log-prob) packed into four `u16`,
//! followed by one quantized log-prob per vocabulary entry.
//!
//! Test-only: Gemma4 is the one user. It moves to `ocelotl_models::eval` with
//! the second model that scores against llama.cpp this way.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

const MAGIC: &[u8; 8] = b"_logits_";

#[derive(Debug, Clone)]
pub(crate) struct KldBaseHeader {
    pub n_ctx: usize,
    pub n_vocab: usize,
    pub n_chunk: usize,
    /// `n_ctx * n_chunk` token ids, as tokenized by llama.cpp.
    pub tokens: Vec<u32>,
}

impl KldBaseHeader {
    /// llama.cpp scores positions `n_ctx / 2 ..= n_ctx - 2` of each chunk,
    /// each predicting the token after it.
    pub fn first_scored_position(&self) -> usize {
        self.n_ctx / 2
    }

    pub fn scored_per_chunk(&self) -> usize {
        self.n_ctx - 1 - self.n_ctx / 2
    }

    pub fn record_len(&self) -> usize {
        record_len(self.n_vocab)
    }

    pub fn chunk_tokens(&self, chunk: usize) -> &[u32] {
        &self.tokens[chunk * self.n_ctx..(chunk + 1) * self.n_ctx]
    }
}

pub(crate) fn record_len(n_vocab: usize) -> usize {
    2 * n_vocab.div_ceil(2) + 4
}

pub(crate) struct KldBaseReader {
    reader: BufReader<File>,
    header: KldBaseHeader,
    chunks_read: usize,
}

impl KldBaseReader {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let mut reader = BufReader::with_capacity(1 << 22, File::open(path)?);
        let mut magic = [0_u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(invalid_data("missing _logits_ magic"));
        }
        let n_ctx = read_i32(&mut reader)?;
        let n_vocab = read_i32(&mut reader)?;
        let n_chunk = read_i32(&mut reader)?;
        if n_ctx < 4 || n_vocab < 2 || n_chunk < 1 {
            return Err(invalid_data(&format!(
                "implausible header n_ctx={n_ctx} n_vocab={n_vocab} n_chunk={n_chunk}"
            )));
        }
        let (n_ctx, n_vocab, n_chunk) = (n_ctx as usize, n_vocab as usize, n_chunk as usize);
        let mut raw = vec![0_u8; n_ctx * n_chunk * 4];
        reader.read_exact(&mut raw)?;
        let tokens = raw
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        Ok(Self {
            reader,
            header: KldBaseHeader {
                n_ctx,
                n_vocab,
                n_chunk,
                tokens,
            },
            chunks_read: 0,
        })
    }

    pub fn header(&self) -> &KldBaseHeader {
        &self.header
    }

    /// The next chunk's `scored_per_chunk() * record_len()` values, or `None`
    /// after the last chunk.
    pub fn next_chunk(&mut self) -> std::io::Result<Option<Vec<u16>>> {
        if self.chunks_read == self.header.n_chunk {
            return Ok(None);
        }
        let values = self.header.scored_per_chunk() * self.header.record_len();
        let mut raw = vec![0_u8; values * 2];
        self.reader.read_exact(&mut raw)?;
        self.chunks_read += 1;
        Ok(Some(
            raw.chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect(),
        ))
    }
}

fn read_i32(reader: &mut impl Read) -> std::io::Result<i32> {
    let mut b = [0_u8; 4];
    reader.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn invalid_data(message: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message.to_string())
}

pub(crate) fn record_header(record: &[u16]) -> (f32, f32) {
    let scale = f32::from_bits(u32::from(record[0]) | (u32::from(record[1]) << 16));
    let min_log_prob = f32::from_bits(u32::from(record[2]) | (u32::from(record[3]) << 16));
    (scale, min_log_prob)
}

/// The one decoding of a stored entry: llama.cpp's base writer keeps
/// `(log_prob - min_log_prob) / scale` as a u16, so this is its log-probability
/// (the floor, `min_log_prob`, for a clipped entry `q == 0`). Every reader of a
/// base record goes through here.
pub(crate) fn base_log_prob(scale: f32, min_log_prob: f32, q: u16) -> f32 {
    scale * f32::from(q) + min_log_prob
}

/// A base record's stored log-probabilities as f32, one per vocabulary entry,
/// for use as logits. llama.cpp's writer clips everything more than 16 nats
/// below the top token to the floor (`q == 0`); decoded at the floor, the
/// ~262k clipped entries would carry about `262144 * e^-16 = 0.03` of
/// spurious probability and inflate every divergence scored against them, so
/// they decode to `FLOOR_DROP` nats below the floor instead.
pub(crate) fn decode_base_record(record: &[u16], n_vocab: usize) -> Vec<f32> {
    const FLOOR_DROP: f32 = 30.0;
    let (scale, min_log_prob) = record_header(record);
    record[4..4 + n_vocab]
        .iter()
        .map(|&q| {
            if q == 0 {
                min_log_prob - FLOOR_DROP
            } else {
                base_log_prob(scale, min_log_prob, q)
            }
        })
        .collect()
}

/// Negative log-likelihood of `target` under a decoded base record.
pub(crate) fn base_nll(record: &[u16], target: usize) -> f64 {
    let (scale, min_log_prob) = record_header(record);
    f64::from(-base_log_prob(scale, min_log_prob, record[4 + target]))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TokenScore {
    pub kld: f64,
    pub same_top: bool,
    /// Negative log-likelihood of the target under the scored logits.
    pub nll: f64,
    /// Negative log-likelihood of the target under the decoded base record.
    pub nll_base: f64,
}

/// One scored position, as llama.cpp's KLD `log_softmax` computes it.
pub(crate) fn score_token(logits: &[f32], record: &[u16], target: usize) -> TokenScore {
    let n_vocab = logits.len();
    let mut max_logit = logits[0];
    let mut imax = 0;
    for (i, &logit) in logits.iter().enumerate().skip(1) {
        if logit > max_logit {
            max_logit = logit;
            imax = i;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &logit in logits {
        sum_exp += f64::from((logit - max_logit).exp());
    }
    let log_sum_exp = sum_exp.ln() as f32;
    let (scale, min_log_prob) = record_header(record);
    let log_probs = &record[4..4 + n_vocab];

    let nll = max_logit + log_sum_exp - logits[target];

    let shifted_max = max_logit + log_sum_exp;
    let mut sum = 0.0_f64;
    let mut imax_base = 0;
    let mut p_log_base_max = 0.0_f32;
    for i in 0..n_vocab {
        let p_log_base = base_log_prob(scale, min_log_prob, log_probs[i]);
        if i == 0 || p_log_base > p_log_base_max {
            p_log_base_max = p_log_base;
            imax_base = i;
        }
        if p_log_base > -16.0 {
            let p_base = p_log_base.exp();
            sum += f64::from(p_base * (p_log_base - logits[i] + shifted_max));
        }
    }
    TokenScore {
        kld: sum,
        same_top: imax == imax_base,
        nll: f64::from(nll),
        nll_base: base_nll(record, target),
    }
}

/// Inverse of [`score_token`]'s decoding: llama.cpp's base writer. Used to
/// build synthetic base records in tests.
#[cfg(test)]
pub(crate) fn encode_base_record(logits: &[f32]) -> Vec<u16> {
    let n_vocab = logits.len();
    let mut max_logit = logits[0];
    let mut min_logit = logits[0];
    for &logit in &logits[1..] {
        max_logit = max_logit.max(logit);
        min_logit = min_logit.min(logit);
    }
    min_logit = min_logit.max(max_logit - 16.0);
    let mut sum_exp = 0.0_f64;
    for &logit in logits {
        sum_exp += f64::from((logit - max_logit).exp());
    }
    let log_sum_exp = sum_exp.ln() as f32;
    let min_log_prob = min_logit - max_logit - log_sum_exp;
    let scale = (max_logit - min_logit) / 65535.0;
    let mut record = vec![0_u16; record_len(n_vocab)];
    let (scale_bits, min_bits) = (scale.to_bits(), min_log_prob.to_bits());
    record[0] = scale_bits as u16;
    record[1] = (scale_bits >> 16) as u16;
    record[2] = min_bits as u16;
    record[3] = (min_bits >> 16) as u16;
    if scale != 0.0 {
        let inv_scale = 1.0 / scale;
        for (dst, &logit) in record[4..4 + n_vocab].iter_mut().zip(logits) {
            *dst = if logit > min_logit {
                (inv_scale * (logit - min_logit)).round_ties_even() as u16
            } else {
                0
            };
        }
    }
    record
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct KldSummary {
    pub count: usize,
    pub mean_kld: f64,
    pub median_kld: f64,
    pub p99_kld: f64,
    pub p999_kld: f64,
    pub max_kld: f64,
    pub same_top: f64,
    pub ppl: f64,
    pub ppl_base: f64,
}

/// Summary statistics with llama.cpp's median and percentile definitions
/// (KLD values sorted as `f32`, linear interpolation between neighbours).
pub(crate) fn summarize(scores: &[TokenScore]) -> KldSummary {
    assert!(!scores.is_empty(), "no scored tokens");
    let count = scores.len();
    let mut values: Vec<f32> = scores.iter().map(|s| s.kld as f32).collect();
    values.sort_by(f32::total_cmp);
    let median = if count % 2 == 0 {
        0.5 * (values[count / 2] + values[count / 2 - 1])
    } else {
        values[count / 2]
    };
    let percentile = |fraction: f32| -> f32 {
        let p = fraction * (values.len() - 1) as f32;
        let ip = p as usize;
        let frac = p - ip as f32;
        (1.0 - frac) * values[ip] + frac * values[(ip + 1).min(values.len() - 1)]
    };
    let n = count as f64;
    KldSummary {
        count,
        mean_kld: scores.iter().map(|s| s.kld).sum::<f64>() / n,
        median_kld: f64::from(median),
        p99_kld: f64::from(percentile(0.990)),
        p999_kld: f64::from(percentile(0.999)),
        max_kld: f64::from(*values.last().unwrap()),
        same_top: scores.iter().filter(|s| s.same_top).count() as f64 / n,
        ppl: (scores.iter().map(|s| s.nll).sum::<f64>() / n).exp(),
        ppl_base: (scores.iter().map(|s| s.nll_base).sum::<f64>() / n).exp(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log_softmax(logits: &[f32]) -> Vec<f64> {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = logits
            .iter()
            .map(|&l| (l as f64 - max).exp())
            .sum::<f64>()
            .ln()
            + max;
        logits.iter().map(|&l| l as f64 - lse).collect()
    }

    fn exact_kld(base: &[f32], scored: &[f32]) -> f64 {
        let p = log_softmax(base);
        let q = log_softmax(scored);
        p.iter().zip(&q).map(|(lp, lq)| lp.exp() * (lp - lq)).sum()
    }

    fn sample_logits(seed: f32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| 4.0 * ((i as f32) * 0.731 + seed).sin() + 0.5 * ((i as f32) * 2.3).cos())
            .collect()
    }

    #[test]
    fn identical_logits_score_near_zero_and_agree_on_top_1() {
        let logits = sample_logits(0.3, 97);
        let record = encode_base_record(&logits);
        let score = score_token(&logits, &record, 5);
        assert!(score.kld.abs() < 1.0e-5, "kld {}", score.kld);
        assert!(score.same_top);
        assert!((score.nll - score.nll_base).abs() < 1.0e-3);
    }

    #[test]
    fn kld_matches_the_exact_divergence_within_quantization_error() {
        let base = sample_logits(0.3, 97);
        let scored: Vec<f32> = base
            .iter()
            .enumerate()
            .map(|(i, l)| l + 0.4 * ((i as f32) * 1.7).sin())
            .collect();
        let score = score_token(&scored, &encode_base_record(&base), 5);
        let exact = exact_kld(&base, &scored);
        assert!(exact > 1.0e-3, "test is blind: exact kld {exact}");
        assert!(
            (score.kld - exact).abs() < 1.0e-3 * exact.max(1.0),
            "kld {} vs exact {exact}",
            score.kld
        );
    }

    #[test]
    fn decoded_record_round_trips_log_probabilities_within_one_step() {
        let logits = sample_logits(0.7, 97);
        let record = encode_base_record(&logits);
        let decoded = decode_base_record(&record, logits.len());
        let exact = log_softmax(&logits);
        let (scale, min_log_prob) = record_header(&record);
        let mut clipped = 0;
        for (i, (&d, &e)) in decoded.iter().zip(&exact).enumerate() {
            if record[4 + i] == 0 {
                // At the writer's floor: dropped far below it, so the clipped
                // tail carries no probability.
                clipped += 1;
                assert!(
                    d < min_log_prob - 20.0,
                    "entry {i}: clipped entry decoded {d}"
                );
            } else {
                assert!(
                    (f64::from(d) - e).abs() <= f64::from(scale),
                    "entry {i}: decoded {d}, exact {e}, step {scale}"
                );
            }
        }
        assert!(
            clipped >= 1 && clipped < logits.len(),
            "both kinds of entry checked"
        );
    }

    #[test]
    fn top_1_disagreement_is_detected() {
        let base = sample_logits(0.3, 97);
        let mut scored = base.clone();
        let top = base
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let other = (top + 1) % scored.len();
        scored[other] = base[top] + 1.0;
        assert!(!score_token(&scored, &encode_base_record(&base), 0).same_top);
    }

    #[test]
    fn percentiles_follow_llama_cpp_interpolation() {
        let scores: Vec<TokenScore> = (0..11)
            .map(|i| TokenScore {
                kld: f64::from(i),
                same_top: i % 2 == 0,
                nll: 1.0,
                nll_base: 2.0,
            })
            .collect();
        let s = summarize(&scores);
        assert_eq!(s.count, 11);
        assert!((s.mean_kld - 5.0).abs() < 1e-12);
        assert_eq!(s.median_kld, 5.0);
        // p = 0.99 * 10 = 9.9 -> 0.1 * 9 + 0.9 * 10
        assert!((s.p99_kld - 9.9).abs() < 1e-5, "{}", s.p99_kld);
        assert_eq!(s.max_kld, 10.0);
        assert!((s.same_top - 6.0 / 11.0).abs() < 1e-12);
        assert!((s.ppl - 1.0_f64.exp()).abs() < 1e-12);
        assert!((s.ppl_base - 2.0_f64.exp()).abs() < 1e-12);
    }

    #[test]
    fn reader_round_trips_a_written_file() {
        let dir = std::env::temp_dir().join(format!("ocelotl-kld-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.kld");
        let (n_ctx, n_vocab, n_chunk) = (8_usize, 5_usize, 2_usize);
        let scored = n_ctx - 1 - n_ctx / 2;
        let mut bytes = MAGIC.to_vec();
        for v in [n_ctx, n_vocab, n_chunk] {
            bytes.extend_from_slice(&(v as i32).to_le_bytes());
        }
        for t in 0..(n_ctx * n_chunk) as u32 {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        let mut records = Vec::new();
        for r in 0..n_chunk * scored {
            let record = encode_base_record(&sample_logits(r as f32, n_vocab));
            assert_eq!(record.len(), record_len(n_vocab));
            for v in &record {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            records.push(record);
        }
        std::fs::write(&path, bytes).unwrap();

        let mut reader = KldBaseReader::open(&path).unwrap();
        let header = reader.header().clone();
        assert_eq!(
            (header.n_ctx, header.n_vocab, header.n_chunk),
            (n_ctx, n_vocab, n_chunk)
        );
        assert_eq!(header.scored_per_chunk(), 3);
        assert_eq!(header.first_scored_position(), 4);
        assert_eq!(header.chunk_tokens(1)[0], 8);
        let first = reader.next_chunk().unwrap().unwrap();
        assert_eq!(first, records[..scored].concat());
        let second = reader.next_chunk().unwrap().unwrap();
        assert_eq!(second, records[scored..].concat());
        assert!(reader.next_chunk().unwrap().is_none());
        std::fs::remove_dir_all(&dir).ok();
    }
}
