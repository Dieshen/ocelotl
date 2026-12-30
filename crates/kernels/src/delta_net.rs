//! Gated DeltaNet, a linear attention: each head keeps a matrix that maps keys to
//! values, fades it with every token and corrects what it says of the token's key.
//!
//! For a head with matrix `S`, a token does, in this order:
//! `S *= exp(log_decay)`, `S += rate * (v - S k) kᵀ`, `out = S q / sqrt(width)`.
//! That is ggml's `gated_delta_net` (llama.cpp b11606), with its order of operations.

use ocelotl_core::{OcelotlError, Result, RuntimeError};

/// Heads of the keys and values, and the width of both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaNetShape {
    /// Heads of the queries and keys. They serve the value heads in turn: value head
    /// `h` has key head `h % key_heads`. That is the order of a GGUF, whose converter
    /// puts the value heads so; Hugging Face's weights have those of one key head
    /// side by side.
    pub key_heads: usize,
    /// Heads of the values, a multiple of `key_heads`. Each has a matrix.
    pub value_heads: usize,
    /// Values of one head of a query, a key or a value.
    pub width: usize,
}

impl DeltaNetShape {
    /// Values of the matrices of all heads.
    pub fn state_len(&self) -> usize {
        self.value_heads * self.width * self.width
    }
}

/// What each token brings, a row a token.
#[derive(Debug, Clone, Copy)]
pub struct DeltaNetRows<'a> {
    /// `[rows][key_heads][width]`, as is `k`.
    pub q: &'a [f32],
    pub k: &'a [f32],
    /// `[rows][value_heads][width]`.
    pub v: &'a [f32],
    /// `[rows][value_heads]`: the logarithm of what is kept of the matrix.
    pub log_decay: &'a [f32],
    /// `[rows][value_heads]`: how much of the error is corrected.
    pub rate: &'a [f32],
}

/// Take `rows` tokens through every head. `state` holds each head's matrix,
/// `[value_heads][value][key]`, zero before the first token, and is left as the last
/// token leaves it. `out` is `[rows][value_heads][width]`.
pub fn gated_delta_net(
    rows: usize,
    shape: DeltaNetShape,
    tokens: DeltaNetRows<'_>,
    state: &mut [f32],
    out: &mut [f32],
) -> Result<()> {
    let DeltaNetShape {
        key_heads,
        value_heads,
        width,
    } = shape;
    if key_heads == 0 || width == 0 || value_heads == 0 || value_heads % key_heads != 0 {
        return Err(refused(format!("{shape:?} is not a shape")));
    }
    for (name, got, want) in [
        ("q", tokens.q.len(), rows * key_heads * width),
        ("k", tokens.k.len(), rows * key_heads * width),
        ("v", tokens.v.len(), rows * value_heads * width),
        ("log_decay", tokens.log_decay.len(), rows * value_heads),
        ("rate", tokens.rate.len(), rows * value_heads),
        ("state", state.len(), shape.state_len()),
        ("out", out.len(), rows * value_heads * width),
    ] {
        if got != want {
            return Err(refused(format!("{name} has {got} values, expected {want}")));
        }
    }
    let scale = 1.0 / (width as f32).sqrt();
    let mut change = vec![0.0; width];
    for (head, matrix) in state.chunks_exact_mut(width * width).enumerate() {
        for row in 0..rows {
            let key_at = (row * key_heads + head % key_heads) * width;
            let (q, k) = (&tokens.q[key_at..][..width], &tokens.k[key_at..][..width]);
            let at = row * value_heads + head;
            let v = &tokens.v[at * width..][..width];
            let (keep, rate) = (tokens.log_decay[at].exp(), tokens.rate[at]);
            matrix.iter_mut().for_each(|s| *s *= keep);
            for ((change, line), v) in change.iter_mut().zip(matrix.chunks_exact(width)).zip(v) {
                *change = (v - dot(line, k)) * rate;
            }
            for (change, line) in change.iter().zip(matrix.chunks_exact_mut(width)) {
                for (s, k) in line.iter_mut().zip(k) {
                    *s += k * change;
                }
            }
            let out = &mut out[at * width..][..width];
            for (out, line) in out.iter_mut().zip(matrix.chunks_exact(width)) {
                *out = dot(line, q) * scale;
            }
        }
    }
    Ok(())
}

/// Convolve each channel with its own past: `out[row][c]` is the sum over `i` of
/// `x[row + i][c] * weight[c][i]`. `x` is `[history + rows][channels]` with
/// `history = kernel - 1`, oldest row first, and `weight` is `[channels][kernel]`.
pub fn causal_depthwise(
    x: &[f32],
    weight: &[f32],
    channels: usize,
    kernel: usize,
    out: &mut [f32],
) -> Result<()> {
    if channels == 0 || kernel == 0 || weight.len() != channels * kernel {
        return Err(refused(format!(
            "{} weights are not {channels} channels of {kernel}",
            weight.len()
        )));
    }
    if out.len() % channels != 0 || x.len() != out.len() + (kernel - 1) * channels {
        return Err(refused(format!(
            "x has {} values and out {}, with {channels} channels and a kernel of {kernel}",
            x.len(),
            out.len()
        )));
    }
    for (row, out) in out.chunks_exact_mut(channels).enumerate() {
        for (c, (out, weight)) in out.iter_mut().zip(weight.chunks_exact(kernel)).enumerate() {
            let past = x[row * channels + c..].iter().step_by(channels);
            *out = past.zip(weight).map(|(x, w)| x * w).sum();
        }
    }
    Ok(())
}

/// Divide each row of `width` by its length, `sqrt(sum of squares + epsilon)`.
pub fn l2_normalize_rows(x: &mut [f32], width: usize, epsilon: f32) {
    for row in x.chunks_exact_mut(width) {
        let sum: f64 = row.iter().map(|x| f64::from(x * x)).sum();
        let scale = 1.0 / (sum as f32 + epsilon).sqrt();
        row.iter_mut().for_each(|x| *x *= scale);
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn refused(message: String) -> OcelotlError {
    OcelotlError::Runtime(RuntimeError {
        message: format!("gated_delta_net: {message}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (got, want) in got.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{got} is not {want}");
        }
    }

    fn data(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as f32 / u32::MAX as f32 * 2.0 - 1.0
            })
            .collect()
    }

    /// Two tokens worked out by hand: the second has something to forget, and a
    /// key that the matrix already says something about.
    #[test]
    fn two_tokens_worked_out_by_hand() {
        let shape = DeltaNetShape {
            key_heads: 1,
            value_heads: 1,
            width: 2,
        };
        let tokens = DeltaNetRows {
            q: &[1.0, 0.0, 1.0, 1.0],
            k: &[1.0, 0.0, 0.6, 0.8],
            v: &[2.0, 4.0, 1.0, 1.0],
            log_decay: &[0.0, 0.5_f32.ln()],
            rate: &[0.5, 1.0],
        };
        let (mut state, mut out) = (vec![0.0; 4], vec![0.0; 4]);
        gated_delta_net(2, shape, tokens, &mut state, &mut out).unwrap();
        // After the first: [[1, 0], [2, 0]]. It fades to half, says [0.3, 0.6] of the
        // second key, and is corrected by [0.7, 0.4] along it.
        assert_close(&state, &[0.92, 0.56, 1.24, 0.32]);
        let half = 0.5_f32.sqrt();
        assert_close(&out, &[half, 2.0 * half, 1.48 * half, 1.56 * half]);
    }

    /// Four value heads over two key heads: heads 0 and 2 read the first, 1 and 3
    /// the second. Each alone must give what it gives among the others.
    #[test]
    fn value_heads_take_the_key_heads_in_turn() {
        let (rows, width) = (5, 4);
        let shape = DeltaNetShape {
            key_heads: 2,
            value_heads: 4,
            width,
        };
        let (q, k) = (data(rows * 2 * width, 1), data(rows * 2 * width, 2));
        let v = data(rows * 4 * width, 3);
        let log_decay: Vec<f32> = data(rows * 4, 4).iter().map(|g| -g.abs()).collect();
        let rate: Vec<f32> = data(rows * 4, 5).iter().map(|r| r.abs()).collect();
        let start = data(shape.state_len(), 6);
        let (mut state, mut out) = (start.clone(), vec![0.0; v.len()]);
        let tokens = DeltaNetRows {
            q: &q,
            k: &k,
            v: &v,
            log_decay: &log_decay,
            rate: &rate,
        };
        gated_delta_net(rows, shape, tokens, &mut state, &mut out).unwrap();

        /// Head `head` of `heads` of every row.
        fn pick(x: &[f32], heads: usize, head: usize, width: usize) -> Vec<f32> {
            x.chunks_exact(heads * width)
                .flat_map(|row| row[head * width..][..width].to_vec())
                .collect()
        }
        let one = DeltaNetShape {
            key_heads: 1,
            value_heads: 1,
            width,
        };
        for head in 0..4 {
            let matrix = head * width * width..(head + 1) * width * width;
            let (mut alone, mut said) = (start[matrix.clone()].to_vec(), vec![0.0; rows * width]);
            let tokens = DeltaNetRows {
                q: &pick(&q, 2, head % 2, width),
                k: &pick(&k, 2, head % 2, width),
                v: &pick(&v, 4, head, width),
                log_decay: &pick(&log_decay, 4, head, 1),
                rate: &pick(&rate, 4, head, 1),
            };
            gated_delta_net(rows, one, tokens, &mut alone, &mut said).unwrap();
            assert_eq!(state[matrix], alone, "head {head}");
            assert_eq!(pick(&out, 4, head, width), said, "head {head}");
        }
    }

    #[test]
    fn tokens_in_pieces_are_tokens_at_once() {
        let (rows, width) = (7, 8);
        let shape = DeltaNetShape {
            key_heads: 3,
            value_heads: 3,
            width,
        };
        let line = 3 * width;
        let (q, k, v) = (
            data(rows * line, 1),
            data(rows * line, 2),
            data(rows * line, 3),
        );
        let log_decay: Vec<f32> = data(rows * 3, 4).iter().map(|g| -g.abs()).collect();
        let rate: Vec<f32> = data(rows * 3, 5).iter().map(|r| r.abs()).collect();
        let run = |pieces: &[usize]| {
            let (mut state, mut out) = (vec![0.0; shape.state_len()], vec![0.0; rows * line]);
            let mut from = 0;
            for piece in pieces {
                let (wide, narrow) = (
                    from * line..(from + piece) * line,
                    from * 3..(from + piece) * 3,
                );
                let tokens = DeltaNetRows {
                    q: &q[wide.clone()],
                    k: &k[wide.clone()],
                    v: &v[wide.clone()],
                    log_decay: &log_decay[narrow.clone()],
                    rate: &rate[narrow],
                };
                gated_delta_net(*piece, shape, tokens, &mut state, &mut out[wide]).unwrap();
                from += piece;
            }
            (state, out)
        };
        let whole = run(&[rows]);
        assert_eq!(run(&[1; 7]), whole);
        assert_eq!(run(&[3, 4]), whole);
    }

    #[test]
    fn wrong_lengths_and_shapes_are_refused() {
        let shape = |key_heads, value_heads, width| DeltaNetShape {
            key_heads,
            value_heads,
            width,
        };
        let (wide, narrow) = ([0.0; 4], [0.0; 2]);
        let run = |shape: DeltaNetShape, v: &[f32], state: usize| {
            let tokens = DeltaNetRows {
                q: &wide,
                k: &wide,
                v,
                log_decay: &narrow,
                rate: &narrow,
            };
            gated_delta_net(1, shape, tokens, &mut vec![0.0; state], &mut [0.0; 4])
        };
        assert!(run(shape(2, 2, 2), &wide, 8).is_ok());
        assert!(run(shape(2, 2, 2), &wide[1..], 8).is_err());
        assert!(run(shape(2, 2, 2), &wide, 7).is_err());
        assert!(run(shape(2, 3, 2), &wide, 12).is_err());
        assert!(run(shape(0, 2, 2), &wide, 8).is_err());
    }

    /// Two channels, a kernel of three: worked out by hand. The newest row takes the
    /// last weight.
    #[test]
    fn a_channel_is_convolved_with_its_own_past() {
        let x = [0.0, 0.0, 1.0, 10.0, 2.0, 20.0, 3.0, 30.0];
        let weight = [100.0, 10.0, 1.0, 1.0, 0.0, 2.0];
        let mut out = [0.0; 4];
        causal_depthwise(&x, &weight, 2, 3, &mut out).unwrap();
        assert_eq!(out, [12.0, 40.0, 123.0, 70.0]);
        assert!(causal_depthwise(&x[2..], &weight, 2, 3, &mut out).is_err());
        assert!(causal_depthwise(&x, &weight[1..], 2, 3, &mut out).is_err());
    }

    #[test]
    fn a_row_is_divided_by_its_length() {
        let mut x = [3.0, 4.0, 0.0, 0.0, 0.0, 1.0];
        l2_normalize_rows(&mut x, 2, 0.0001);
        let long = 1.0 / 25.0001_f32.sqrt();
        assert_close(
            &x,
            &[
                3.0 * long,
                4.0 * long,
                0.0,
                0.0,
                0.0,
                1.0 / 1.0001_f32.sqrt(),
            ],
        );
    }
}
