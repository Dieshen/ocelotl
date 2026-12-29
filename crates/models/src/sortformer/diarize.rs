//! Who speaks when, in a whole recording.
//!
//! The network reads a recording a chunk at a time. In front of each chunk it is given
//! rows it has read before, chosen by the [speaker cache](super::speaker_cache), so that a
//! voice keeps its number from one chunk to the next. After the chunk it is given a little
//! of what follows, which it reads again, and then answers for, in the next step.
//!
//! This is NeMo's `forward_streaming`. The audio is used at the volume it was recorded at:
//! NeMo scales it only when it reads a recording in one pass.

use std::path::Path;

use ocelotl_core::{InvalidRequestError, OcelotlError, Result};
use ocelotl_kernels::CpuKernelBackend;

use super::audio::FrontEnd;
use super::head::coarse;
use super::speaker_cache::{SpeakerCache, SpeakerCacheConfig};
use super::weights::{Encoder, FRAMES_PER_ROW, Head, SortformerWeights};
use crate::cpu_embedding_backend;

/// How a recording is cut up, in rows of 80 ms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sizes {
    pub cache: SpeakerCacheConfig,
    /// Rows answered for in a step.
    pub chunk: usize,
    /// Rows read after them.
    pub look_ahead: usize,
}

impl Sizes {
    /// The model card's for whole recordings: 27.2 s at a time.
    pub const OFFLINE: Self = Self {
        cache: SpeakerCacheConfig::OFFLINE,
        chunk: 340,
        look_ahead: 40,
    };

    /// The model card's for live audio: 0.72 s at a time, a second behind. Far more work
    /// for the same recording.
    pub const LOW_LATENCY: Self = Self {
        cache: SpeakerCacheConfig::LOW_LATENCY,
        chunk: 9,
        look_ahead: 4,
    };
}

/// How likely each speaker is to be talking, every 10 ms.
#[derive(Debug, Clone, PartialEq)]
pub struct Diarization {
    pub speakers: usize,
    /// `[frame][speaker]`. Several can talk at once. Speakers are numbered in the order
    /// the model gives them, and ones that are never heard stay near 0.
    pub probabilities: Vec<f32>,
}

/// A loaded Sortformer.
pub struct Sortformer {
    front_end: FrontEnd,
    silence: Vec<f32>,
    encoder: Encoder,
    head: Head,
    kernels: CpuKernelBackend,
}

impl Sortformer {
    /// Load `Nemotron-3-Diarization` from its GGUF.
    pub fn from_gguf(path: &Path) -> Result<Self> {
        let weights = SortformerWeights::from_gguf(path)?;
        Ok(Self {
            front_end: FrontEnd::new(&weights.filterbank)?,
            silence: weights.silence,
            encoder: weights.encoder,
            head: weights.head,
            kernels: cpu_embedding_backend(),
        })
    }

    /// Diarize 16 kHz mono audio, a frame for every 160 samples.
    pub fn diarize(&self, audio: &[f32], sizes: &Sizes) -> Result<Diarization> {
        let mel = self.front_end.log_mel(audio, &self.kernels)?;
        Ok(Diarization {
            speakers: self.head.speakers(),
            probabilities: self.network().run(&mel.values, sizes)?,
        })
    }

    fn network(&self) -> Network<'_> {
        Network {
            kernels: &self.kernels,
            encoder: &self.encoder,
            head: &self.head,
            silence: &self.silence,
        }
    }
}

/// What a step carries over to the next.
struct State {
    cache: SpeakerCache,
    /// The joined rows of the cache, then of the queue.
    context: Vec<f32>,
}

impl State {
    fn new(sizes: &Sizes) -> Result<Self> {
        if sizes.chunk == 0 {
            return Err(invalid("chunk", "a chunk needs at least one row".into()));
        }
        Ok(Self {
            cache: SpeakerCache::new(sizes.cache)?,
            context: Vec::new(),
        })
    }
}

/// Mel frames for one step: `frames` to answer for, then the look-ahead.
#[derive(Debug, Clone, Copy)]
struct Piece<'a> {
    mel: &'a [f32],
    frames: usize,
}

fn pieces<'a>(mel: &'a [f32], bands: usize, sizes: &Sizes) -> impl Iterator<Item = Piece<'a>> {
    let chunk = sizes.chunk * FRAMES_PER_ROW * bands;
    let ahead = sizes.look_ahead * FRAMES_PER_ROW * bands;
    (0..mel.len()).step_by(chunk).map(move |start| {
        let end = (start + chunk).min(mel.len());
        Piece {
            mel: &mel[start..(end + ahead).min(mel.len())],
            frames: (end - start) / bands,
        }
    })
}

/// The parts of a [`Sortformer`] that a step needs.
#[derive(Clone, Copy)]
struct Network<'a> {
    kernels: &'a CpuKernelBackend,
    encoder: &'a Encoder,
    head: &'a Head,
    silence: &'a [f32],
}

impl Network<'_> {
    fn bands(&self) -> usize {
        self.encoder.stack.in_features() / FRAMES_PER_ROW
    }

    fn run(&self, mel: &[f32], sizes: &Sizes) -> Result<Vec<f32>> {
        let speakers = self.head.speakers();
        if sizes.cache.speakers != speakers {
            return Err(invalid(
                "speakers",
                format!(
                    "{} given, but the model has {speakers}",
                    sizes.cache.speakers
                ),
            ));
        }
        let mut state = State::new(sizes)?;
        let mut probabilities = Vec::new();
        for piece in pieces(mel, self.bands(), sizes) {
            probabilities.extend(self.step(&mut state, piece)?);
        }
        Ok(probabilities)
    }

    /// The probabilities of the piece's own frames.
    fn step(&self, state: &mut State, piece: Piece<'_>) -> Result<Vec<f32>> {
        let width = self.silence.len();
        let before = state.context.len() / width;
        let mut rows = std::mem::take(&mut state.context);
        rows.extend(self.encoder.join(self.kernels, piece.mel)?);
        let encoded = self.encoder.encode(self.kernels, &rows)?;
        let probabilities = self.head.probabilities(self.kernels, &encoded)?;

        let speakers = self.head.speakers();
        let chunk = piece.frames.div_ceil(FRAMES_PER_ROW);
        let next = state
            .cache
            .advance(&coarse(&probabilities, speakers)?, chunk)?;
        for row in next.cache {
            state.context.extend_from_slice(match row {
                Some(row) => &rows[row * width..(row + 1) * width],
                None => self.silence,
            });
        }
        let queue = next.queue.start * width..next.queue.end * width;
        state.context.extend_from_slice(&rows[queue]);

        // A last row can reach past the end of the recording.
        let first = before * FRAMES_PER_ROW * speakers;
        Ok(probabilities[first..first + piece.frames * speakers].to_vec())
    }
}

fn invalid(field: &str, message: String) -> OcelotlError {
    OcelotlError::InvalidRequest(InvalidRequestError {
        field: field.into(),
        message,
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use serde_json::Value;

    use super::super::encoder::tests::{tiny as tiny_encoder, widened as encoder_in_f32};
    use super::super::head::tests::{apart, tiny as tiny_head, widened as head_in_f32};
    use super::super::reference::{Reference, backends, fixtures, warn_unless_rounded};
    use super::*;

    fn sizes(case: &Value, speakers: usize) -> Sizes {
        let of: Vec<usize> = serde_json::from_value(case["sizes"].clone()).unwrap();
        Sizes {
            cache: SpeakerCacheConfig {
                speakers,
                cache_len: of[0],
                queue_len: of[1],
                update_period: of[4],
                ..SpeakerCacheConfig::OFFLINE
            },
            chunk: of[2],
            look_ahead: of[3],
        }
    }

    /// Runs one case step by step, and as a whole. What is carried over to the next step is
    /// made of rows the network was given, so a frame kept in place of another shows at once.
    fn check(nemo: &Reference, case: &Value, network: Network, rounded: bool) -> f64 {
        let name = case["name"].as_str().unwrap();
        let sizes = sizes(case, network.head.speakers());
        let mel = nemo.stage("mel").1;
        let mut state = State::new(&sizes).unwrap();
        let mut stepped = Vec::new();
        let mut steps = 0;
        for piece in pieces(mel, network.bands(), &sizes) {
            stepped.extend(network.step(&mut state, piece).unwrap());
            if !rounded {
                let carried = format!("{name}_carried_{steps:02}");
                // The joined rows have their own limit, 3.2e-6 of a row on the tiny encoder
                // and 4.0e-4 on the released one.
                let off = nemo.distance(&carried, &state.context).furthest;
                assert!(off <= 4.0e-4, "{carried}: {off:.1e}");
            }
            steps += 1;
        }
        assert_eq!(steps, case["steps"].as_u64().unwrap());
        assert_eq!(
            network.run(mel, &sizes).unwrap(),
            stepped,
            "{name}: as a whole"
        );

        let (kind, of) = match rounded {
            true => ("eight_bit", format!("{name}_rounded")),
            false => ("f32", format!("{name}_probabilities")),
        };
        match &case["limits"][kind] {
            Value::Null => {
                // No limits were worked out. 1e-3 is what Hugging Face Transformers allows.
                let (most, _) = apart(&stepped, nemo.stage(&of).1);
                assert!(most <= 1e-3, "{of}: {most:.1e}");
                most / 1e-3
            }
            limit => nemo.hold_near(&of, &stepped, limit),
        }
    }

    #[test]
    fn a_tiny_loop_gives_nemos_values() {
        warn_unless_rounded();
        let nemo = Reference::read(&fixtures(), "loop");
        let about = |kind: &str| Reference::read(&fixtures(), kind).about;
        let (for_encoder, for_head) = (about("encoder"), about("head"));
        for kernels in backends() {
            for eight_bit in [false, true] {
                let encoder = tiny_encoder(&for_encoder, eight_bit);
                let head = tiny_head(&for_head, eight_bit);
                let silence = nemo.stage("silence").1;
                let rounded = eight_bit && kernels.rounds_q8_inputs();
                for case in nemo.about["cases"].as_array().unwrap() {
                    let network = Network {
                        kernels: &kernels,
                        encoder: &encoder,
                        head: &head,
                        silence,
                    };
                    let used = check(&nemo, case, network, rounded);
                    let (mode, name) = (kernels.mode(), case["name"].as_str().unwrap());
                    println!(
                        "SORTFORMER_TINY_LOOP {name} {mode:?}, inputs rounded {rounded}: {used:.2} of the limit"
                    );
                }
            }
        }
    }

    #[test]
    fn sizes_that_cannot_work_are_refused() {
        let good = Sizes::OFFLINE;
        assert!(State::new(&good).is_ok());
        assert!(State::new(&Sizes { chunk: 0, ..good }).is_err());
        let cache = SpeakerCacheConfig {
            cache_len: 8,
            ..good.cache
        };
        assert!(State::new(&Sizes { cache, ..good }).is_err());
        // The tiny head knows three speakers. Rows for one would pass for three times as many.
        let about = |kind: &str| Reference::read(&fixtures(), kind).about;
        let network = Network {
            kernels: &CpuKernelBackend::scalar(),
            encoder: &tiny_encoder(&about("encoder"), false),
            head: &tiny_head(&about("head"), false),
            silence: &[0.0; 32],
        };
        let cache = SpeakerCacheConfig {
            speakers: 1,
            ..good.cache
        };
        let error = network.run(&[0.0; 4 * 8], &Sizes { cache, ..good });
        assert!(error.unwrap_err().to_string().contains("has 3"));
    }

    #[test]
    fn a_recording_is_cut_into_chunks_that_each_see_what_follows() {
        let sizes = Sizes {
            chunk: 2,
            look_ahead: 1,
            ..Sizes::OFFLINE
        };
        // 37 frames of one band: chunks of 16, 16 and 5, with 8, 5 and 0 of look-ahead.
        let mel: Vec<f32> = (0..37).map(|i| i as f32).collect();
        let cut: Vec<_> = pieces(&mel, 1, &sizes)
            .map(|p| (p.mel[0], p.mel.len(), p.frames))
            .collect();
        assert_eq!(cut, [(0.0, 24, 16), (16.0, 21, 16), (32.0, 5, 5)]);
        assert_eq!(pieces(&[], 1, &sizes).count(), 0);
    }

    /// The released model on a recording, against `generate_loop.py`'s second form.
    /// `OCELOTL_SORTFORMER_LOOP` can name several folders, with `;` between them.
    #[test]
    #[ignore = "requires OCELOTL_SORTFORMER_GGUF and OCELOTL_SORTFORMER_LOOP, folders"]
    fn sortformer_loop_gives_nemos_values() {
        let path = |name: &str| std::env::var(name).expect(name);
        let model = Sortformer::from_gguf(path("OCELOTL_SORTFORMER_GGUF").as_ref()).unwrap();
        let (encoder, head) = (encoder_in_f32(&model.encoder), head_in_f32(&model.head));
        for folder in path("OCELOTL_SORTFORMER_LOOP").split(';') {
            let nemo = Reference::read(&PathBuf::from(folder), "loop");
            let case = &nemo.about["cases"][0];
            let name = format!("{} {}", nemo.about["recording"], case["name"]);
            let kernels = &model.kernels;
            let network = Network {
                kernels,
                encoder: &encoder,
                head: &head,
                silence: &model.silence,
            };
            let used = check(&nemo, case, network, false);
            println!("SORTFORMER_LOOP {name} f32: {used:.2} of the limit");
            if kernels.rounds_q8_inputs() && !case["limits"].is_null() {
                let used = check(&nemo, case, model.network(), true);
                println!("SORTFORMER_LOOP {name} 8-bit: {used:.2} of the limit");
            }
        }
    }
}
