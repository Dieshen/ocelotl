//! A radix-2 FFT in f64 for real frames.
//!
//! In-crate rather than a dependency: the frontends need one power-of-two size
//! each, and f64 throughout, which keeps the low mel bands accurate near their
//! log guard. Twiddles come from exact integer angles `j / n`, so no argument
//! ever needs a lossy range reduction.

/// Twiddles and the bit-reversal permutation for an `n`-point transform.
#[derive(Debug, Clone)]
pub struct RealFftPlan {
    n: usize,
    tw_re: Vec<f64>,
    tw_im: Vec<f64>,
    bit_reverse: Vec<usize>,
}

impl RealFftPlan {
    /// A plan for `n` points; `n` must be a power of two, at least 2.
    pub fn new(n: usize) -> Self {
        assert!(
            n >= 2 && n.is_power_of_two(),
            "RealFftPlan needs a power of two >= 2, got {n}"
        );
        let (tw_re, tw_im) = (0..n / 2)
            .map(|j| {
                let angle = -2.0 * std::f64::consts::PI * (j as f64) / (n as f64);
                (angle.cos(), angle.sin())
            })
            .unzip();
        let bits = n.trailing_zeros();
        let bit_reverse = (0..n)
            .map(|i| ((i as u64).reverse_bits() >> (64 - bits)) as usize)
            .collect();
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

    /// Where input sample `i` goes before [`Self::forward_in_place`].
    #[inline]
    pub fn bit_reverse(&self, i: usize) -> usize {
        self.bit_reverse[i]
    }

    /// Forward transform `X_k = sum_n x_n exp(-2 pi i k n / N)`, in place, over
    /// input already in bit-reversed order (see [`Self::bit_reverse`]); the
    /// output is in natural order. Iterative radix-2 decimation in time.
    pub fn forward_in_place(&self, re: &mut [f64], im: &mut [f64]) {
        let n = self.n;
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
        for n in [2usize, 8, 64, 512] {
            let plan = RealFftPlan::new(n);
            let x: Vec<f64> = (0..n)
                .map(|i| ((i * 7919 % 211) as f64 / 211.0) - 0.4)
                .collect();
            let (re, im) = run(&plan, &x);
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
    #[should_panic(expected = "power of two")]
    fn rejects_sizes_that_are_not_powers_of_two() {
        let _ = RealFftPlan::new(400);
    }
}
