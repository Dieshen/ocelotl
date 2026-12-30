//! Confident disagreement: how often a backend picks a different top-1 token
//! than llama.cpp CPU where llama.cpp CPU was sure of its pick.
//!
//! The thresholds and the allowance come from llama.cpp CUDA against CPU
//! alone, never from the backend being judged. For llama.cpp CUDA, take the
//! CPU lead (top-1 over top-2 log-probability, in nats) at every position
//! where CUDA's top-1 differs; the thresholds `X` are that distribution's p50,
//! p90 and p99. At each `X`, `c` is CUDA's count of disagreements with a CPU
//! lead above `X`, and the backend may have at most `c + 2 * sqrt(c)` of its
//! own. The percentile grid and the two-sigma counting margin are chosen, not
//! measured.
//!
//! Test-only, like `kld`: it moves with that module.

use super::kld::record_header;

/// The percentiles of CPU lead over CUDA's disagreements used as thresholds.
pub(crate) const GRID_PERCENTILES: [u32; 3] = [50, 90, 99];

/// Top-1 token of a base record and its lead over the runner-up, in nats.
/// Ties keep the lowest token id, as llama.cpp's own top-1 does. The lead is
/// measured on the stored 16-bit log-probabilities, so it is a multiple of
/// the record's quantization step.
pub(crate) fn record_top1_lead(record: &[u16], n_vocab: usize) -> (usize, f64) {
    let (scale, _) = record_header(record);
    let values = &record[4..4 + n_vocab];
    let (mut top, mut first, mut second) = (0_usize, values[0], 0_u16);
    for (i, &v) in values.iter().enumerate().skip(1) {
        if v > first {
            second = first;
            first = v;
            top = i;
        } else if v > second {
            second = v;
        }
    }
    (top, f64::from(scale) * f64::from(first - second))
}

/// Linear-interpolation percentile of sorted values, the same definition
/// llama.cpp uses for its KLD percentiles.
pub(crate) fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    assert!(!sorted.is_empty(), "no values");
    let p = fraction * (sorted.len() - 1) as f64;
    let ip = p as usize;
    let frac = p - ip as f64;
    (1.0 - frac) * sorted[ip] + frac * sorted[(ip + 1).min(sorted.len() - 1)]
}

/// Counting-statistics allowance: `c` plus two Poisson standard deviations.
/// The one margin of the gate: the confident rule and the overall top-1
/// disagreement rule both use it.
pub(crate) fn allowed(c: usize) -> f64 {
    c as f64 + 2.0 * (c as f64).sqrt()
}

/// Number of leads strictly above `x`.
pub(crate) fn count_above(leads: &[f64], x: f64) -> usize {
    leads.iter().filter(|&&lead| lead > x).count()
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Threshold {
    pub percentile: u32,
    pub lead_nats: f64,
    pub cuda_count: usize,
    pub allowed: f64,
}

/// Thresholds and allowances from the CPU leads at CUDA's disagreements.
pub(crate) fn thresholds_from_cuda(cuda_flip_leads: &[f64]) -> Vec<Threshold> {
    let mut sorted = cuda_flip_leads.to_vec();
    sorted.sort_by(f64::total_cmp);
    GRID_PERCENTILES
        .iter()
        .map(|&p| {
            let lead_nats = percentile(&sorted, f64::from(p) / 100.0);
            let cuda_count = count_above(&sorted, lead_nats);
            Threshold {
                percentile: p,
                lead_nats,
                cuda_count,
                allowed: allowed(cuda_count),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logit_gate::kld::encode_base_record;

    #[test]
    fn top1_lead_reads_the_top_two_stored_log_probs() {
        // The runner-up comes before the top token, so the old top must be
        // demoted to second when the new top is found.
        let mut logits = vec![0.0_f32; 50];
        logits[3] = 4.25;
        logits[7] = 5.0;
        logits[12] = 4.0;
        let record = encode_base_record(&logits);
        let (top, lead) = record_top1_lead(&record, logits.len());
        assert_eq!(top, 7);
        let (scale, _) = record_header(&record);
        assert!(
            (lead - 0.75).abs() <= f64::from(scale),
            "lead {lead} not within one step ({scale}) of 0.75"
        );
    }

    #[test]
    fn top1_lead_keeps_the_lowest_id_on_a_tie_and_reports_zero_lead() {
        let mut logits = vec![0.0_f32; 20];
        logits[3] = 2.0;
        logits[9] = 2.0;
        let (top, lead) = record_top1_lead(&encode_base_record(&logits), logits.len());
        assert_eq!((top, lead), (3, 0.0));
    }

    #[test]
    fn allowance_is_count_plus_two_poisson_sigmas() {
        assert_eq!(allowed(0), 0.0);
        assert_eq!(allowed(4), 8.0);
        assert_eq!(allowed(25), 35.0);
    }

    #[test]
    fn thresholds_come_from_the_flip_leads_alone() {
        // 101 leads 0.00, 0.01, ..., 1.00: p50 = 0.50, p90 = 0.90, p99 = 0.99.
        let leads: Vec<f64> = (0..=100).rev().map(|i| f64::from(i) / 100.0).collect();
        let grid = thresholds_from_cuda(&leads);
        let got: Vec<(u32, usize)> = grid.iter().map(|t| (t.percentile, t.cuda_count)).collect();
        assert_eq!(got, vec![(50, 50), (90, 10), (99, 1)]);
        assert!((grid[1].lead_nats - 0.90).abs() < 1e-12);
        assert_eq!(grid[2].allowed, 3.0);
    }

    #[test]
    fn count_above_is_strict() {
        assert_eq!(count_above(&[0.1, 0.5, 0.5, 0.9], 0.5), 1);
    }
}
