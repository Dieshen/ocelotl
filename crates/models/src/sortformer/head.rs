//! What turns the encoder's rows of 80 ms into speakers, every 10 ms.
//!
//! Each row is narrowed, and with the rows on either side of it makes eight finer ones.
//! Two more layers and a sigmoid give the probability that each speaker is talking. They
//! are independent: several can talk at once, and nobody.

use ocelotl_core::{InvalidRequestError, OcelotlError, Result};
use ocelotl_kernels::CpuKernelBackend;
use ocelotl_kernels::activation::{relu_inplace, sigmoid_inplace};

use super::weights::{Affine, FRAMES_PER_ROW, Head};

impl Head {
    pub fn speakers(&self) -> usize {
        self.speakers.bias.len()
    }

    /// `[frame][speaker]` for rows of the encoder, [`FRAMES_PER_ROW`] frames for each.
    pub fn probabilities(&self, kernels: &CpuKernelBackend, encoded: &[f32]) -> Result<Vec<f32>> {
        let narrow = self.project(kernels, encoded)?;
        let fine = self.upsample(kernels, &narrow)?;
        Ok(probabilities_of(self.logits(kernels, fine)?))
    }

    fn project(&self, kernels: &CpuKernelBackend, encoded: &[f32]) -> Result<Vec<f32>> {
        self.project.apply(kernels, encoded)
    }

    /// Eight rows for each, made from it and its neighbours. There is silence, all zeros,
    /// before the first and after the last.
    fn upsample(&self, kernels: &CpuKernelBackend, rows: &[f32]) -> Result<Vec<f32>> {
        let width = self.project.bias.len();
        let silence = vec![0.0; width];
        let padded = [&silence, rows, &silence].concat();
        let three: Vec<f32> = (0..rows.len() / width)
            .flat_map(|row| &padded[row * width..(row + 3) * width])
            .copied()
            .collect();
        // Its outputs are the eight rows, one after the other.
        self.upsample.apply(kernels, &three)
    }

    fn logits(&self, kernels: &CpuKernelBackend, mut fine: Vec<f32>) -> Result<Vec<f32>> {
        relu_inplace(&mut fine);
        let mut hidden = self.hidden.apply(kernels, &fine)?;
        relu_inplace(&mut hidden);
        self.speakers.apply(kernels, &hidden)
    }
}

impl Affine {
    /// `weight * x + bias` for each row of `x`.
    fn apply(&self, kernels: &CpuKernelBackend, x: &[f32]) -> Result<Vec<f32>> {
        let inputs = self.weight.in_features();
        if x.len() % inputs != 0 {
            return Err(invalid(x.len(), inputs));
        }
        let mut out = vec![0.0; x.len() / inputs * self.bias.len()];
        self.add_to(kernels, x, &mut out)?;
        Ok(out)
    }
}

fn probabilities_of(mut logits: Vec<f32>) -> Vec<f32> {
    sigmoid_inplace(&mut logits);
    logits
}

/// One row of 80 ms for every [`FRAMES_PER_ROW`] frames of `[frame][speaker]`
/// probabilities, for the speaker cache: their mean. A last row with fewer frames is the
/// mean of those.
pub fn coarse(probabilities: &[f32], speakers: usize) -> Result<Vec<f32>> {
    if speakers == 0 || probabilities.len() % speakers != 0 {
        return Err(invalid(probabilities.len(), speakers));
    }
    let rows = probabilities.chunks(FRAMES_PER_ROW * speakers);
    let mean = |row: &[f32], speaker: usize| {
        let of_one = row.iter().skip(speaker).step_by(speakers);
        of_one.sum::<f32>() / (row.len() / speakers) as f32
    };
    Ok(rows
        .flat_map(|row| (0..speakers).map(move |speaker| mean(row, speaker)))
        .collect())
}

fn invalid(values: usize, width: usize) -> OcelotlError {
    OcelotlError::InvalidRequest(InvalidRequestError {
        field: "rows".into(),
        message: format!("{values} values are not rows of {width}"),
    })
}

#[cfg(test)]
pub(super) mod tests {
    use std::path::PathBuf;

    use ocelotl_kernels::CpuKernelMode;
    use serde_json::Value;

    use super::super::audio::FrontEnd;
    use super::super::encoder::tests::widened as encoder_in_f32;
    use super::super::reference::{
        Distance, Reference, backends, fixtures, in_f32, tiny_weights, warn_unless_rounded,
    };
    use super::super::weights::{Encoder, HeadSize, SortformerWeights};
    use super::*;

    /// The fixture's head, put together as the released one is.
    pub fn tiny(about: &Value, eight_bit: bool) -> Head {
        let mut tensors = tiny_weights(about, "head", eight_bit, |name| {
            match name.contains("hidden") {
                true => format!("head.{name}"),
                false => name.into(),
            }
        });
        let size = HeadSize {
            width: 32,
            inner: 8,
            speakers: 3,
        };
        let head = tensors.head(size).unwrap();
        assert!(tensors.0.is_empty());
        head
    }

    pub fn widened(head: &Head) -> Head {
        let mut head = head.clone();
        head.project.weight = in_f32(&head.project.weight);
        head
    }

    /// The largest difference between probabilities, and the mean one.
    pub fn apart(got: &[f32], want: &[f32]) -> (f64, f64) {
        assert_eq!(got.len(), want.len());
        let off = got
            .iter()
            .zip(want)
            .map(|(g, w)| (f64::from(*g) - f64::from(*w)).abs());
        // Not `f64::max`, which would let a NaN pass.
        let most = off
            .clone()
            .fold(0.0, |most, d| if d <= most { most } else { d });
        (most, off.sum::<f64>() / got.len() as f64)
    }

    impl Reference {
        /// Fails if probabilities are past `limit`, and returns the larger part of it used.
        pub fn hold_near(&self, name: &str, got: &[f32], limit: &Value) -> f64 {
            let (most, mean) = apart(got, self.stage(name).1);
            let limit = |of: &str| limit[of].as_f64().unwrap();
            let parts = [most / limit("max"), mean / limit("mean")];
            assert!(
                parts.iter().all(|p| *p <= 1.0),
                "{name}: {parts:.2?} of {:.1e} at most and {:.1e} on average",
                limit("max"),
                limit("mean")
            );
            parts[0].max(parts[1])
        }

        /// Holds each stage alone, on the reference's input, and the head as a whole to their
        /// limits. Returns the largest parts used. Only the first layer can be in Q8_0, so
        /// only it and the whole have a reference that rounds its inputs.
        fn check_head(&self, head: &Head, kernels: &CpuKernelBackend, rounded: bool) -> [f64; 2] {
            let f32_limits = &self.about["limits"]["f32"];
            let (limits, before) = match rounded {
                true => (&self.about["limits"]["eight_bit"], "rounded_"),
                false => (f32_limits, ""),
            };
            let nemo = |name: &str| self.stage(name).1;
            let rows = |limit: &Value| Distance::read(limit);

            let projected = head.project(kernels, nemo("encoded")).unwrap();
            let upsampled = head.upsample(kernels, nemo("projected")).unwrap();
            let logits = head.logits(kernels, nemo("upsampled").to_vec()).unwrap();
            let sigmoid = probabilities_of(nemo("logits").to_vec());
            let coarse = coarse(nemo("probabilities"), head.speakers()).unwrap();
            let alone = [
                self.hold(
                    &format!("{before}projected"),
                    &projected,
                    rows(&limits["projected"]),
                ),
                self.hold("upsampled", &upsampled, rows(&f32_limits["upsampled"])),
                self.hold("logits", &logits, rows(&f32_limits["logits"])),
                self.hold_near("probabilities", &sigmoid, &f32_limits["sigmoid"]),
                self.hold_near("coarse", &coarse, &f32_limits["coarse"]),
            ];
            let whole = head.probabilities(kernels, nemo("encoded")).unwrap();
            let whole = self.hold_near(
                &format!("{before}probabilities"),
                &whole,
                &limits["probabilities"],
            );
            [alone.into_iter().fold(0.0, f64::max), whole]
        }
    }

    fn check_all(name: &str, nemo: &Reference, wide: &Head, eight_bit: &Head) {
        for kernels in backends() {
            for (weights, head) in [("f32", wide), ("Q8_0", eight_bit)] {
                let rounded = weights == "Q8_0" && kernels.rounds_q8_inputs();
                let used = nemo.check_head(head, &kernels, rounded);
                let mode = kernels.mode();
                println!(
                    "{name} {weights} {mode:?}, inputs rounded {rounded}: {used:.2?} of the limits"
                );
            }
        }
    }

    #[test]
    fn a_tiny_head_gives_nemos_values() {
        warn_unless_rounded();
        let nemo = Reference::read(&fixtures(), "head");
        let (wide, eight_bit) = (tiny(&nemo.about, false), tiny(&nemo.about, true));
        check_all("SORTFORMER_TINY_HEAD", &nemo, &wide, &eight_bit);
    }

    #[test]
    fn a_last_average_is_over_the_frames_it_has() {
        // Two speakers. Eight frames, then two.
        let fine: Vec<f32> = (0..10).flat_map(|i| [i as f32 / 16.0, 0.5]).collect();
        assert_eq!(
            coarse(&fine, 2).unwrap(),
            [3.5 / 16.0, 0.5, 8.5 / 16.0, 0.5]
        );
        assert!(coarse(&fine[1..], 2).is_err());
        assert!(coarse(&[], 2).unwrap().is_empty());
    }

    #[test]
    fn rows_that_do_not_fit_are_refused_and_none_give_none() {
        let head = tiny(&Reference::read(&fixtures(), "head").about, false);
        let kernels = CpuKernelBackend::scalar();
        assert!(head.probabilities(&kernels, &[0.0; 33]).is_err());
        assert!(head.probabilities(&kernels, &[]).unwrap().is_empty());
        // One row has silence on both sides.
        assert_eq!(
            head.probabilities(&kernels, &[0.0; 32]).unwrap().len(),
            8 * 3
        );
    }

    fn path(name: &str) -> PathBuf {
        PathBuf::from(std::env::var(name).expect(name))
    }

    fn network(
        kernels: &CpuKernelBackend,
        joined: &[f32],
        encoder: &Encoder,
        head: &Head,
    ) -> Vec<f32> {
        let encoded = encoder.encode(kernels, joined).unwrap();
        head.probabilities(kernels, &encoded).unwrap()
    }

    /// The released model on a recording, against `generate_head.py`'s second form: the head
    /// alone, and the network from the joined rows on.
    #[test]
    #[ignore = "requires OCELOTL_SORTFORMER_GGUF and OCELOTL_SORTFORMER_HEAD, a folder"]
    fn sortformer_head_gives_nemos_values() {
        let nemo = Reference::read(&path("OCELOTL_SORTFORMER_HEAD"), "head");
        let file = SortformerWeights::from_gguf(&path("OCELOTL_SORTFORMER_GGUF")).unwrap();
        let (encoder, head) = (encoder_in_f32(&file.encoder), widened(&file.head));
        check_all("SORTFORMER_HEAD", &nemo, &head, &file.head);
        let joined = nemo.stage("joined").1;
        for kernels in backends() {
            let limit = &nemo.about["limits"]["f32"]["network"];
            assert!(limit["max"].as_f64().unwrap() <= 1e-3);
            let got = network(&kernels, joined, &encoder, &head);
            let used = nemo.hold_near("probabilities", &got, limit);
            println!(
                "SORTFORMER_NETWORK f32 {:?}: {used:.2} of the limit",
                kernels.mode()
            );
            if kernels.rounds_q8_inputs() {
                let got = network(&kernels, joined, &file.encoder, &file.head);
                let limit = &nemo.about["limits"]["eight_bit"]["network"];
                let used = nemo.hold_near("rounded_network", &got, limit);
                println!("SORTFORMER_NETWORK 8-bit: {used:.2} of the limit");
            }
        }
    }

    /// What 8 bits cost, next to what they cost NVIDIA's NeMo-Speech.cpp.
    ///
    /// Not a question of right or wrong. Each program's 8-bit probabilities are compared with
    /// its own in f32, in one pass over a recording. ocelotl may lose twice as much. The two
    /// is a choice, made before this was first run.
    #[test]
    #[ignore = "requires OCELOTL_SORTFORMER_GGUF, and a CPU with AVX2 and VNNI"]
    fn sortformer_eight_bits_cost_at_most_twice_nemo_speech_cpps() {
        // NeMo-Speech.cpp 0ebf18b: largest and mean difference, frames that change sides.
        const THEIRS: [(&str, f64, f64, usize); 3] = [
            ("parity_short", 9.9296e-3, 3.6619e-4, 0),
            ("parity_jfk", 1.9676e-2, 1.4914e-4, 2),
            ("parity_long_quiet", 2.8196e-2, 1.2521e-4, 20),
        ];
        let kernels = CpuKernelBackend::with_mode_and_threads(CpuKernelMode::Avx2, 8).unwrap();
        assert!(kernels.rounds_q8_inputs(), "this CPU has no VNNI");
        let file = SortformerWeights::from_gguf(&path("OCELOTL_SORTFORMER_GGUF")).unwrap();
        let (encoder, head) = (encoder_in_f32(&file.encoder), widened(&file.head));
        let front_end = FrontEnd::new(&file.filterbank).unwrap();
        let mut missed = Vec::new();
        for (name, their_most, their_mean, their_flips) in THEIRS {
            let mut audio = recording(name);
            // In one pass, and only then, NeMo and NeMo-Speech.cpp scale to the peak.
            let peak = audio.iter().copied().fold(f32::MIN, f32::max) + 1e-3;
            audio.iter_mut().for_each(|x| *x /= peak);
            let mel = front_end.log_mel(&audio, &kernels).unwrap().values;
            let in_f32 = network(
                &kernels,
                &encoder.join(&kernels, &mel).unwrap(),
                &encoder,
                &head,
            );
            let joined = file.encoder.join(&kernels, &mel).unwrap();
            let in_8_bits = network(&kernels, &joined, &file.encoder, &file.head);
            let (most, mean) = apart(&in_8_bits, &in_f32);

            let speakers = head.speakers();
            let frames = in_8_bits
                .chunks_exact(speakers)
                .zip(in_f32.chunks_exact(speakers));
            // How far from the middle the f32 value was, for the clearest speaker that flipped.
            let flips: Vec<f32> = frames
                .filter_map(|(a, b)| {
                    let flipped = a.iter().zip(b).filter(|(a, b)| (**a > 0.5) != (**b > 0.5));
                    flipped.map(|(_, b)| (b - 0.5).abs()).reduce(f32::max)
                })
                .collect();
            let clear = flips.iter().filter(|d| **d > 0.05).count();
            let furthest = flips.iter().copied().fold(0.0, f32::max);
            println!(
                "SORTFORMER_COST {name}: largest {most:.1e} (theirs {their_most:.1e}), mean {mean:.1e} \
                 ({their_mean:.1e}), {} of {} frames flip ({their_flips}), {clear} of them from over \
                 0.05 away, the furthest from {furthest:.3}",
                flips.len(),
                in_f32.len() / speakers
            );
            let allowed = (2 * their_flips).max(their_flips + 2);
            if !(most <= 2.0 * their_most && mean <= 2.0 * their_mean && flips.len() <= allowed) {
                missed.push(name);
            }
        }
        assert!(missed.is_empty(), "over the rule: {missed:?}");
    }

    fn recording(name: &str) -> Vec<f32> {
        let wav = std::fs::read(fixtures().join(format!("../asr/{name}.wav"))).unwrap();
        let data = wav.windows(4).position(|w| w == b"data").unwrap() + 8;
        let samples = wav[data..].chunks_exact(2);
        samples
            .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0)
            .collect()
    }
}
