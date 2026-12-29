//! Token sampling strategies.
//!
//! [`greedy_sample`] takes the largest of all logits. [`sample_best`] draws from
//! the few largest, which a device model may find without giving up the rest.
//! Requests do not reach the second yet: `crate::validate_request` rejects any
//! mode but the greedy one.

use ocelotl_core::{OcelotlError, Result, RuntimeError, TokenId};

/// Pick the token id whose logit is largest.
///
/// Tie-break: when multiple logits share the maximum value, the **lowest
/// token id** wins. This matches the NumPy/PyTorch `argmax` convention and
/// is the contract downstream code (and reproducibility tests) rely on.
///
/// # Errors
///
/// Returns `RuntimeError` when `logits` is empty — a vocab of size zero is
/// nonsensical and caller code should never reach the sampler with one.
///
/// # Preconditions
///
/// Logits are expected to be finite. NaN handling is unspecified for M1:
/// because the scan uses `>` (which is `false` for any NaN comparison), a
/// NaN logit can never displace the running best, so a NaN never "wins"
/// unless every logit is NaN — in which case index 0 is returned. A future
/// hardening pass will reject NaN explicitly with a typed error.
pub fn greedy_sample(logits: &[f32]) -> Result<TokenId> {
    if logits.is_empty() {
        return Err(OcelotlError::Runtime(RuntimeError {
            message: "greedy_sample requires at least one logit".to_string(),
        }));
    }

    // Strict `>` is load-bearing for tie-break: `Iterator::max_by` returns
    // the *last* element among equals, which would give the highest index
    // on a tie — the opposite of the NumPy/PyTorch argmax contract. A
    // hand-rolled scan that only updates on a strict improvement keeps the
    // first occurrence and therefore the lowest token id.
    let mut best_idx = 0usize;
    let mut best_val = logits[0];
    for (idx, &val) in logits.iter().enumerate().skip(1) {
        if val > best_val {
            best_idx = idx;
            best_val = val;
        }
    }

    Ok(TokenId(best_idx as u32))
}

/// Pick one of `best`, the tokens with the largest logits, largest first.
///
/// The steps and their order are llama.cpp's (`llama-sampler.cpp`, b11606) for
/// top-k, top-p, temperature: top-k is how many `best` holds; `top_p` keeps the
/// first tokens whose probabilities, before the temperature, add up to it, with the
/// one that gets there; the rest is a draw at `temperature`. At 0 or below, the
/// first token.
///
/// `draw` is a random number in `[0, 1)` from the caller, who so decides whether a
/// text can be repeated.
///
/// # Errors
///
/// `RuntimeError` if `best` is empty, not finite or not in order, if `top_p` is not
/// above 0, if `temperature` is not finite, or if `draw` is outside its range.
pub fn sample_best(
    best: &[(TokenId, f32)],
    top_p: f32,
    temperature: f32,
    draw: f32,
) -> Result<TokenId> {
    let refuse = |message: &str| {
        Err(OcelotlError::Runtime(RuntimeError {
            message: format!("sample_best: {message}"),
        }))
    };
    let Some(&(first, largest)) = best.first() else {
        return refuse("no tokens to pick from");
    };
    if !best.iter().all(|(_, logit)| logit.is_finite()) {
        return refuse("a logit is not finite");
    }
    if !best.is_sorted_by(|a, b| a.1 >= b.1) {
        return refuse("the logits are not in order, largest first");
    }
    if top_p.is_nan() || top_p <= 0.0 {
        return refuse("top_p must be above 0");
    }
    if !temperature.is_finite() {
        return refuse("the temperature is not finite");
    }
    if !(0.0..1.0).contains(&draw) {
        return refuse("the draw must be in [0, 1)");
    }
    if temperature <= 0.0 {
        return Ok(first);
    }
    // Against the largest, so that no power overflows.
    let weights = |temperature: f32| -> Vec<f64> {
        best.iter()
            .map(|(_, logit)| {
                ((f64::from(*logit) - f64::from(largest)) / f64::from(temperature)).exp()
            })
            .collect()
    };
    let mut kept = best.len();
    if top_p < 1.0 {
        let plain = weights(1.0);
        let enough = f64::from(top_p) * plain.iter().sum::<f64>();
        let mut sum = 0.0;
        for (at, weight) in plain.iter().enumerate() {
            sum += weight;
            if sum >= enough {
                kept = at + 1;
                break;
            }
        }
    }
    let tempered = &weights(temperature)[..kept];
    let target = f64::from(draw) * tempered.iter().sum::<f64>();
    let mut sum = 0.0;
    for ((token, _), weight) in best.iter().zip(tempered) {
        sum += weight;
        if sum > target {
            return Ok(*token);
        }
    }
    // Not reached: a draw is below 1, so the target is below the last sum.
    Ok(best[kept - 1].0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tokens 10, 11, ... with these probabilities, largest first.
    fn best(probabilities: &[f32]) -> Vec<(TokenId, f32)> {
        (10..)
            .zip(probabilities)
            .map(|(token, p)| (TokenId(token), p.ln()))
            .collect()
    }

    /// How often each token comes up over even draws.
    fn shares(best: &[(TokenId, f32)], top_p: f32, temperature: f32) -> Vec<f32> {
        const DRAWS: usize = 10_000;
        let mut counts = vec![0; best.len()];
        for i in 0..DRAWS {
            let draw = (i as f32 + 0.5) / DRAWS as f32;
            let token = sample_best(best, top_p, temperature, draw).unwrap();
            counts[token.0 as usize - 10] += 1;
        }
        counts.iter().map(|c| *c as f32 / DRAWS as f32).collect()
    }

    fn assert_shares(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-3, "{got:?}, expected {want:?}");
        }
    }

    #[test]
    fn sample_best_draws_tokens_as_often_as_they_are_probable() {
        let best = best(&[0.5, 0.3, 0.2]);
        assert_shares(&shares(&best, 1.0, 1.0), &[0.5, 0.3, 0.2]);
        // At one half, probabilities are squared: 25, 9 and 4 of 38.
        assert_shares(
            &shares(&best, 1.0, 0.5),
            &[25.0 / 38.0, 9.0 / 38.0, 4.0 / 38.0],
        );
    }

    #[test]
    fn sample_best_keeps_the_token_that_reaches_top_p() {
        let best = best(&[0.5, 0.3, 0.2]);
        assert_shares(&shares(&best, 0.6, 1.0), &[0.625, 0.375, 0.0]);
        assert_shares(&shares(&best, 0.4, 1.0), &[1.0, 0.0, 0.0]);
        assert_shares(&shares(&best, 0.9, 1.0), &[0.5, 0.3, 0.2]);
    }

    #[test]
    fn sample_best_applies_top_p_before_the_temperature() {
        // At one half the first token has 0.658 and would be all that 0.6 keeps.
        let best = best(&[0.5, 0.3, 0.2]);
        assert_shares(&shares(&best, 0.6, 0.5), &[25.0 / 34.0, 9.0 / 34.0, 0.0]);
    }

    #[test]
    fn sample_best_takes_the_first_without_a_temperature() {
        let best = best(&[0.4, 0.4, 0.2]);
        for draw in [0.0, 0.5, 0.999] {
            assert_eq!(sample_best(&best, 0.95, 0.0, draw).unwrap(), TokenId(10));
        }
    }

    #[test]
    fn sample_best_stands_large_logits_and_the_ends_of_the_draw() {
        let best = [(TokenId(1), 1e30), (TokenId(2), 1e30), (TokenId(3), -1e30)];
        assert_eq!(sample_best(&best, 0.95, 0.01, 0.0).unwrap(), TokenId(1));
        let last = 1.0 - f32::EPSILON / 2.0;
        assert_eq!(sample_best(&best, 0.95, 0.01, last).unwrap(), TokenId(2));
    }

    #[test]
    fn sample_best_refuses_what_it_cannot_draw_from() {
        let good = best(&[0.6, 0.4]);
        let mut swapped = good.clone();
        swapped.reverse();
        let broken = [(TokenId(1), f32::NAN)];
        for (best, top_p, temperature, draw) in [
            (&[][..], 0.9, 0.7, 0.5),
            (&swapped, 0.9, 0.7, 0.5),
            (&broken, 0.9, 0.7, 0.5),
            (&good, 0.0, 0.7, 0.5),
            (&good, f32::NAN, 0.7, 0.5),
            (&good, 0.9, f32::NAN, 0.5),
            (&good, 0.9, 0.7, 1.0),
            (&good, 0.9, 0.7, -0.1),
            (&good, 0.9, 0.7, f32::NAN),
        ] {
            assert!(sample_best(best, top_p, temperature, draw).is_err());
        }
    }

    #[test]
    fn greedy_sample_picks_index_of_largest_logit() {
        // Peak is at index 3.
        let logits = [0.1, 0.5, 0.3, 0.9, 0.2];

        let token = greedy_sample(&logits).expect("non-empty logits must sample");

        assert_eq!(token, TokenId(3));
    }

    #[test]
    fn greedy_sample_breaks_ties_by_lowest_token_id() {
        // Three-way tie at indices 1, 2, 3 — lowest index must win.
        // This is the NumPy/PyTorch argmax convention and the contract
        // downstream reproducibility tests rely on. The current
        // implementation gets this for free because `Iterator::max_by`
        // returns the *first* element comparing as the maximum; this test
        // pins the behavior so a future refactor cannot quietly change it.
        let logits = [0.1, 0.5, 0.5, 0.5, 0.2];

        let token = greedy_sample(&logits).expect("non-empty logits must sample");

        assert_eq!(token, TokenId(1));
    }

    #[test]
    fn greedy_sample_rejects_empty_logits_with_runtime_error() {
        let logits: [f32; 0] = [];

        let err = greedy_sample(&logits).expect_err("empty logits must error");

        match err {
            OcelotlError::Runtime(rt) => {
                assert!(
                    rt.message.contains("at least one logit"),
                    "expected message to mention the precondition, got {:?}",
                    rt.message
                );
            }
            other => panic!("expected Runtime error, got {other:?}"),
        }
    }
}
