//! An FFT in f64 for real frames.
//!
//! In-crate rather than a dependency: each frontend needs one size, and f64
//! throughout, which keeps the low mel bands accurate near their log guard.
//! Twiddles come from exact integer angles `j / n`, so no argument ever needs a
//! lossy range reduction.
//!
//! Two paths, one contract (the transform by definition, which the tests hold
//! both to): powers of two run an iterative radix-2 butterfly over
//! bit-reversed input (Parakeet's 512 points); other sizes whose prime factors
//! are 2, 3 and 5 run a recursive mixed-radix Cooley-Tukey (Whisper's 400 =
//! 2^4 * 5^2).

/// Twiddles (and, for powers of two, the bit-reversal permutation) for an
/// `n`-point transform.
#[derive(Debug, Clone)]
pub struct RealFftPlan {
    n: usize,
    /// `exp(-2 pi i j / n)`: `j < n/2` for powers of two, `j < n` otherwise.
    tw_re: Vec<f64>,
    tw_im: Vec<f64>,
    /// Empty unless `n` is a power of two.
    bit_reverse: Vec<usize>,
}

/// Smallest prime factor of `n` among 2, 3 and 5, if any.
fn small_factor(n: usize) -> Option<usize> {
    [2, 3, 5].into_iter().find(|p| n % p == 0)
}

impl RealFftPlan {
    /// A plan for `n` points: `n >= 2` with no prime factor above 5.
    pub fn new(n: usize) -> Self {
        let mut rest = n;
        while let Some(p) = small_factor(rest) {
            rest /= p;
        }
        assert!(
            n >= 2 && rest == 1,
            "RealFftPlan needs n >= 2 whose prime factors are 2, 3 and 5, got {n}"
        );
        let table = if n.is_power_of_two() { n / 2 } else { n };
        let (tw_re, tw_im) = (0..table)
            .map(|j| {
                let angle = -2.0 * std::f64::consts::PI * (j as f64) / (n as f64);
                (angle.cos(), angle.sin())
            })
            .unzip();
        let bit_reverse = if n.is_power_of_two() {
            let bits = n.trailing_zeros();
            (0..n)
                .map(|i| ((i as u64).reverse_bits() >> (64 - bits)) as usize)
                .collect()
        } else {
            Vec::new()
        };
        Self {
            n,
            tw_re,
            tw_im,
            bit_reverse,
        }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Where input sample `i` goes before [`Self::forward_in_place`]. Powers
    /// of two only.
    #[inline]
    pub fn bit_reverse(&self, i: usize) -> usize {
        self.bit_reverse[i]
    }

    /// Forward transform `X_k = sum_n x_n exp(-2 pi i k n / N)`, in place, over
    /// input already in bit-reversed order (see [`Self::bit_reverse`]); the
    /// output is in natural order. Iterative radix-2 decimation in time; powers
    /// of two only (use [`Self::transform`] for any size).
    pub fn forward_in_place(&self, re: &mut [f64], im: &mut [f64]) {
        let n = self.n;
        assert!(
            n.is_power_of_two(),
            "forward_in_place is the radix-2 path; use transform for {n} points"
        );
        assert!(
            re.len() == n && im.len() == n,
            "FFT buffers must have {n} points"
        );
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            for base in (0..n).step_by(len) {
                for j in 0..half {
                    let (wr, wi) = (self.tw_re[j * step], self.tw_im[j * step]);
                    let (a, b) = (base + j, base + j + half);
                    let vr = re[b] * wr - im[b] * wi;
                    let vi = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - vr;
                    im[b] = im[a] - vi;
                    re[a] += vr;
                    im[a] += vi;
                }
            }
            len *= 2;
        }
    }

    /// The transform of real `x` (natural order, `n` values), any planned size:
    /// returns `(re, im)` of all `n` bins.
    pub fn transform(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = self.n;
        assert!(
            x.len() == n,
            "FFT input must have {n} points, got {}",
            x.len()
        );
        let mut re = vec![0.0; n];
        let mut im = vec![0.0; n];
        if n.is_power_of_two() {
            for (i, v) in x.iter().enumerate() {
                re[self.bit_reverse[i]] = *v;
            }
            self.forward_in_place(&mut re, &mut im);
        } else {
            let zeros = vec![0.0; n];
            self.mixed(x, &zeros, 0, 1, n, &mut re, &mut im);
        }
        (re, im)
    }

    /// Mixed-radix decimation in time: the `len`-point transform of the input
    /// at `start, start + stride, ...`, into `out`. With `p` the smallest prime
    /// factor and `m = len / p`, sub-transform each of the `p` decimated
    /// sequences, then combine:
    /// `X[k + q*m] = sum_r W_len^(r*(k + q*m)) * Y_r[k]`, the twiddle read from
    /// the `n`-point table at index `(r*(k + q*m) mod len) * (n / len)`.
    #[allow(clippy::too_many_arguments)]
    fn mixed(
        &self,
        x_re: &[f64],
        x_im: &[f64],
        start: usize,
        stride: usize,
        len: usize,
        out_re: &mut [f64],
        out_im: &mut [f64],
    ) {
        if len == 1 {
            out_re[0] = x_re[start];
            out_im[0] = x_im[start];
            return;
        }
        let p = small_factor(len).expect("planned sizes factor into 2, 3 and 5");
        let m = len / p;
        let mut sub_re = vec![0.0; len];
        let mut sub_im = vec![0.0; len];
        for r in 0..p {
            self.mixed(
                x_re,
                x_im,
                start + r * stride,
                stride * p,
                m,
                &mut sub_re[r * m..(r + 1) * m],
                &mut sub_im[r * m..(r + 1) * m],
            );
        }
        let scale = self.n / len;
        for k in 0..m {
            for q in 0..p {
                let out = k + q * m;
                let (mut acc_re, mut acc_im) = (0.0_f64, 0.0_f64);
                for r in 0..p {
                    let j = (r * out) % len * scale;
                    let (wr, wi) = (self.tw_re[j], self.tw_im[j]);
                    let (yr, yi) = (sub_re[r * m + k], sub_im[r * m + k]);
                    acc_re += yr * wr - yi * wi;
                    acc_im += yr * wi + yi * wr;
                }
                out_re[out] = acc_re;
                out_im[out] = acc_im;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The transform by definition, f64, exact integer phases: the oracle.
    fn direct(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = x.len();
        (0..n)
            .map(|k| {
                x.iter().enumerate().fold((0.0, 0.0), |(r, i), (t, v)| {
                    let a = -2.0 * std::f64::consts::PI * (((k * t) % n) as f64) / n as f64;
                    (r + v * a.cos(), i + v * a.sin())
                })
            })
            .unzip()
    }

    fn run(plan: &RealFftPlan, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut re = vec![0.0; plan.len()];
        let mut im = vec![0.0; plan.len()];
        for (i, v) in x.iter().enumerate() {
            re[plan.bit_reverse(i)] = *v;
        }
        plan.forward_in_place(&mut re, &mut im);
        (re, im)
    }

    #[test]
    fn matches_the_direct_transform_at_several_sizes() {
        // Powers of two take the radix-2 path, the rest the mixed-radix one,
        // including Whisper's 400 and sizes with every factor 2, 3 and 5.
        for n in [2usize, 3, 5, 8, 12, 45, 64, 400, 512, 480] {
            let plan = RealFftPlan::new(n);
            let x: Vec<f64> = (0..n)
                .map(|i| ((i * 7919 % 211) as f64 / 211.0) - 0.4)
                .collect();
            let (re, im) = plan.transform(&x);
            let (wr, wi) = direct(&x);
            let l1: f64 = x.iter().map(|v| v.abs()).sum();
            for k in 0..n {
                // Both sums carry at most ~n * eps64 * sum|x| of rounding.
                let tol = 4.0 * n as f64 * f64::EPSILON * l1;
                assert!(
                    (re[k] - wr[k]).abs() <= tol && (im[k] - wi[k]).abs() <= tol,
                    "n={n} k={k}"
                );
            }
        }
    }

    #[test]
    fn impulse_and_cosine_by_hand() {
        let plan = RealFftPlan::new(512);
        let mut x = vec![0.0; 512];
        x[100] = 1.0;
        let (re, im) = run(&plan, &x);
        for k in 0..512 {
            assert!((re[k].hypot(im[k]) - 1.0).abs() < 1e-12, "impulse bin {k}");
        }
        let x: Vec<f64> = (0..512)
            .map(|t| (2.0 * std::f64::consts::PI * 5.0 * t as f64 / 512.0).cos())
            .collect();
        let (re, im) = run(&plan, &x);
        for k in 0..512 {
            let want = if k == 5 || k == 507 { 256.0 } else { 0.0 };
            assert!((re[k].hypot(im[k]) - want).abs() < 1e-9, "cosine bin {k}");
        }
    }

    #[test]
    fn both_paths_agree_where_both_apply() {
        // The radix-2 path and the mixed-radix recursion are two
        // implementations of one transform: at a power of two, run the
        // recursion directly and hold it to the radix-2 result.
        let n = 512;
        let plan = RealFftPlan::new(n);
        let x: Vec<f64> = (0..n)
            .map(|i| ((i * 104_729 % 997) as f64 / 997.0) - 0.5)
            .collect();
        let (re2, im2) = plan.transform(&x);
        let mixed_plan = RealFftPlan {
            tw_re: (0..n)
                .map(|j| (-2.0 * std::f64::consts::PI * (j as f64) / (n as f64)).cos())
                .collect(),
            tw_im: (0..n)
                .map(|j| (-2.0 * std::f64::consts::PI * (j as f64) / (n as f64)).sin())
                .collect(),
            bit_reverse: Vec::new(),
            n,
        };
        let (mut rem, mut imm) = (vec![0.0; n], vec![0.0; n]);
        mixed_plan.mixed(&x, &vec![0.0; n], 0, 1, n, &mut rem, &mut imm);
        let l1: f64 = x.iter().map(|v| v.abs()).sum();
        let tol = 4.0 * n as f64 * f64::EPSILON * l1;
        for k in 0..n {
            assert!(
                (re2[k] - rem[k]).abs() <= tol && (im2[k] - imm[k]).abs() <= tol,
                "bin {k}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "prime factors are 2, 3 and 5")]
    fn rejects_sizes_with_a_larger_prime_factor() {
        let _ = RealFftPlan::new(14);
    }
}
