//! Which frames of the past a streaming Sortformer sees again: NVIDIA's
//! arrival-order speaker cache.
//!
//! The network reads a recording a chunk at a time. Before each chunk it is given
//! two sets of earlier frames, and it has no other memory:
//!
//! ```text
//! [ cache: the best frames of each speaker ][ queue: the latest frames ][ chunk ][ look-ahead ]
//! ```
//!
//! Its speaker channels are in order of first arrival, and the cache is laid out
//! the same way. That is what keeps a voice on its channel from chunk to chunk.
//!
//! [`SpeakerCache`] works on probabilities alone. It answers with row numbers of
//! the input it was asked about, so the embeddings can stay wherever the model
//! keeps them, on the CPU or on a device.
//!
//! The steps are those of NeMo's `SortformerModules.streaming_update` and
//! `_compress_spkcache` at inference (Apache-2.0), with its learned silence
//! embedding. `fixtures/sortformer/README.md` says how they are held to it.

use std::f32::consts::LN_2;
use std::ops::Range;

use ocelotl_core::{InvalidRequestError, OcelotlError, Result};

/// Sizes in frames of 80 ms, and how the cache picks its frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakerCacheConfig {
    pub speakers: usize,
    /// Rows the cache holds once it is full.
    pub cache_len: usize,
    /// Rows the queue holds before its oldest move to the cache.
    pub queue_len: usize,
    /// Fewest rows that move at a time.
    pub update_period: usize,
    /// Rows of each speaker's share that hold silence, to part it from the next.
    pub silence_per_speaker: usize,
    /// Probabilities are raised to this before their logarithm is taken.
    pub floor: f32,
    /// Added to the score of a frame that has just left the queue.
    pub newest_boost: f32,
    /// Part of a speaker's share that is all but promised to its best frames.
    pub strong_share: f64,
    /// Part of a share that its best frames are favoured for. Over 1, so that no
    /// speaker takes the whole cache.
    pub weak_share: f64,
    /// Part of a share a speaker must have in clear frames before the frames it
    /// talks over others in are given up.
    pub clear_share: f64,
}

impl SpeakerCacheConfig {
    /// Whole recordings, in chunks of 340 frames with 40 of look-ahead. These are
    /// the model card's sizes. The ones in the GGUF are from training.
    pub const OFFLINE: Self = Self {
        speakers: 8,
        cache_len: 264,
        queue_len: 40,
        update_period: 300,
        silence_per_speaker: 1,
        floor: 0.25,
        newest_boost: 0.05,
        strong_share: 0.75,
        weak_share: 1.5,
        clear_share: 0.5,
    };

    /// Live audio with a second of delay, in chunks of 9 frames with 4 of
    /// look-ahead. The model card's sizes.
    pub const LOW_LATENCY: Self = Self {
        queue_len: 264,
        update_period: 222,
        ..Self::OFFLINE
    };

    /// Rows of the cache a speaker gets, less its silence.
    fn share(&self) -> usize {
        self.cache_len / self.speakers - self.silence_per_speaker
    }

    fn validate(&self) -> Result<()> {
        if self.speakers == 0 || self.update_period == 0 {
            return Err(invalid("speakers and update_period must be above 0"));
        }
        let least = (1 + self.silence_per_speaker) * self.speakers;
        if self.cache_len < least {
            return Err(invalid(format!(
                "cache_len {} is under {least}, one frame and the silence of {} speakers",
                self.cache_len, self.speakers
            )));
        }
        if !(self.floor > 0.0 && self.floor < 1.0) {
            return Err(invalid(format!("floor {} is not in 0..1", self.floor)));
        }
        Ok(())
    }
}

/// What the network is given before the next chunk, as rows of the input it has
/// just seen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NextContext {
    /// Rows for the cache, in order. `None` is the learned silence embedding.
    pub cache: Vec<Option<usize>>,
    /// Rows for the queue, which follow the cache.
    pub queue: Range<usize>,
}

/// The state of one recording.
#[derive(Debug, Clone)]
pub struct SpeakerCache {
    config: SpeakerCacheConfig,
    /// `[cache rows][speakers]`.
    probabilities: Vec<f32>,
    queue_rows: usize,
    /// Whether the cache has overflowed. Until then it is an unbroken run of
    /// frames, and the network's newest word on them is the best one. After, its
    /// frames are out of their place, and what was said of them first counts.
    compressed: bool,
}

impl SpeakerCache {
    pub fn new(config: SpeakerCacheConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            probabilities: Vec::new(),
            queue_rows: 0,
            compressed: false,
        })
    }

    /// Rows of the cache and the queue: what goes in front of the next chunk.
    pub fn context_rows(&self) -> usize {
        self.cache_rows() + self.queue_rows
    }

    /// `[cache rows][speakers]`, as kept with the cache.
    pub fn probabilities(&self) -> &[f32] {
        &self.probabilities
    }

    fn cache_rows(&self) -> usize {
        self.probabilities.len() / self.config.speakers
    }

    /// Take in a chunk the network has just read.
    ///
    /// `probabilities` is `[rows][speakers]` for its whole input: the cache, the
    /// queue, `chunk` rows, and any look-ahead. The look-ahead opens the next
    /// chunk, so nothing is kept of it here.
    pub fn advance(&mut self, probabilities: &[f32], chunk: usize) -> Result<NextContext> {
        let speakers = self.config.speakers;
        let cache_rows = self.cache_rows();
        let waiting = self.queue_rows + chunk;
        let end = cache_rows + waiting;
        if probabilities.len() % speakers != 0 || probabilities.len() < end * speakers {
            return Err(invalid(format!(
                "{} probabilities are not rows of {speakers} for the {end} rows in use",
                probabilities.len()
            )));
        }
        if let Some(at) = probabilities.iter().position(|p| !(0.0..=1.0).contains(p)) {
            return Err(invalid(format!(
                "row {}, speaker {}: {} is not a probability",
                at / speakers,
                at % speakers,
                probabilities[at]
            )));
        }

        let leaving = if waiting <= self.config.queue_len {
            0
        } else {
            let excess = waiting - self.config.queue_len;
            self.config.update_period.max(excess).min(waiting)
        };
        // The cache, the queue and the chunk are neighbours in the input, so the
        // rows that leave the queue already follow the cache.
        let filled = cache_rows + leaving;
        let mut cache: Vec<Option<usize>> = (0..filled).map(Some).collect();
        if leaving > 0 {
            if !self.compressed {
                self.probabilities.clear();
            }
            let known = self.cache_rows();
            self.probabilities
                .extend_from_slice(&probabilities[known * speakers..filled * speakers]);
            if filled > self.config.cache_len {
                cache = frames_to_keep(&self.config, &self.probabilities);
                // Nobody speaks in a row of silence.
                let mut kept = vec![0.0; cache.len() * speakers];
                for (to, from) in kept.chunks_exact_mut(speakers).zip(&cache) {
                    if let Some(row) = from {
                        to.copy_from_slice(&self.probabilities[row * speakers..][..speakers]);
                    }
                }
                self.probabilities = kept;
                self.compressed = true;
            }
        }
        self.queue_rows = end - filled;
        Ok(NextContext {
            cache,
            queue: filled..end,
        })
    }
}

/// The `cache_len` best rows of `[rows][speakers]` probabilities: speaker by
/// speaker, and in their own order for each. A row can serve several speakers, and
/// is then there several times. Silence ends each speaker's part, and fills what
/// nobody's speech does.
fn frames_to_keep(config: &SpeakerCacheConfig, probabilities: &[f32]) -> Vec<Option<usize>> {
    let speakers = config.speakers;
    let rows = probabilities.len() / speakers;
    let part = |share: f64| (config.share() as f64 * share).floor() as usize;

    // `[speaker][row]`, so that the place of a score is also its place in the cache.
    let mut scores = vec![0.0_f32; speakers * rows];
    for (row, p) in probabilities.chunks_exact(speakers).enumerate() {
        let quiet = |p: f32| (1.0 - p).max(config.floor).ln();
        let all_quiet: f32 = p.iter().map(|p| quiet(*p)).sum();
        for (speaker, p) in p.iter().enumerate() {
            // How likely it is that this speaker talks and nobody else does. Above 0
            // that is the likelier of the two.
            let alone = p.max(config.floor).ln() - quiet(*p) + all_quiet + LN_2;
            let speaks = *p > 0.5;
            scores[speaker * rows + row] = if speaks { alone } else { f32::NEG_INFINITY };
        }
    }

    for scores in scores.chunks_exact_mut(rows) {
        // With enough of a speaker alone, do without the frames shared with others.
        if scores.iter().filter(|s| **s > 0.0).count() >= part(config.clear_share) {
            for score in scores.iter_mut().filter(|s| **s <= 0.0) {
                *score = f32::NEG_INFINITY;
            }
        }
        for score in &mut scores[config.cache_len.min(rows)..] {
            *score += config.newest_boost;
        }
        for (share, boost) in [(config.strong_share, 2.0 * LN_2), (config.weak_share, LN_2)] {
            for row in highest(scores, part(share)) {
                scores[row] += boost;
            }
        }
    }

    // The silence is not up for choice, so only the rest of the cache is.
    let silence = config.silence_per_speaker;
    let mut best = highest(&scores, config.cache_len - silence * speakers);
    best.retain(|place| scores[*place] > f32::NEG_INFINITY);
    best.sort_unstable();

    let mut keep = Vec::with_capacity(config.cache_len);
    for speaker in 0..speakers {
        let theirs = best.iter().filter(|place| **place / rows == speaker);
        keep.extend(theirs.map(|place| Some(place % rows)));
        keep.extend(std::iter::repeat_n(None, silence));
    }
    keep.resize(config.cache_len, None);
    keep
}

/// Places of the `count` highest scores. **Of equal scores the one at the lower
/// place wins.**
///
/// Equal scores are common: a frame kept for two speakers is in the cache twice.
/// Between such copies the rule decides only the order of the cache. Between two
/// frames that happen to score the same it decides which is kept. NeMo leaves both to
/// `torch.topk`, which promises no order; this is the rule of NVIDIA's NeMo-Speech.cpp.
fn highest(scores: &[f32], count: usize) -> Vec<usize> {
    let mut places: Vec<usize> = (0..scores.len()).collect();
    // A stable sort, so equal scores stay in order of place.
    places.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
    places.truncate(count);
    places
}

fn invalid(message: impl Into<String>) -> OcelotlError {
    OcelotlError::InvalidRequest(InvalidRequestError {
        field: "speaker_cache".into(),
        message: message.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two speakers, four rows each: three frames and one of silence.
    const SMALL: SpeakerCacheConfig = SpeakerCacheConfig {
        speakers: 2,
        cache_len: 8,
        queue_len: 2,
        update_period: 3,
        ..SpeakerCacheConfig::OFFLINE
    };

    #[test]
    fn of_equal_scores_the_lower_place_wins() {
        assert_eq!(highest(&[1.0, 3.0, 2.0, 3.0, 2.0], 3), [1, 3, 2]);
        assert_eq!(highest(&[f32::NEG_INFINITY, 0.0], 5), [1, 0]);
        assert_eq!(highest(&[0.0; 3], 0), [0; 0]);
    }

    /// Both talk throughout, so all frames tie but the last, which is past the
    /// cache's length and so new. Each speaker's best two are safe: the new one and,
    /// by the rule, the first. That leaves two of six places, and the next best of
    /// both speakers tie: the lower places are the first speaker's.
    #[test]
    fn the_lower_place_wins_within_a_speaker_and_between_them() {
        let keep = frames_to_keep(&SMALL, &[0.75; 2 * 9]);
        assert_eq!(keep[..5], [Some(0), Some(1), Some(2), Some(8), None]);
        assert_eq!(keep[5..], [Some(0), Some(8), None]);
    }

    #[test]
    fn frames_wait_in_the_queue_until_it_overflows() {
        let mut state = SpeakerCache::new(SMALL).unwrap();
        let next = state.advance(&[0.1; 2 * 2], 2).unwrap();
        assert_eq!((next.cache, next.queue), (vec![], 0..2));
        // Four are waiting for two places: the update moves three.
        let next = state.advance(&[0.1; 2 * 5], 2).unwrap();
        assert_eq!(next.cache, [0, 1, 2].map(Some));
        assert_eq!(next.queue, 3..4);
        assert_eq!(state.context_rows(), 4);
        assert_eq!(state.probabilities(), [0.1; 2 * 3]);
    }

    #[test]
    fn nobody_speaking_leaves_a_cache_of_silence() {
        let mut state = SpeakerCache::new(SMALL).unwrap();
        let next = state.advance(&[0.1; 2 * 12], 12).unwrap();
        assert_eq!(next.cache, [None; 8]);
        assert_eq!(next.queue, 10..12);
        assert_eq!(state.probabilities(), [0.0; 2 * 8]);
    }

    #[test]
    fn bad_input_is_refused_and_changes_nothing() {
        let mut state = SpeakerCache::new(SMALL).unwrap();
        state.advance(&[0.1; 2 * 4], 4).unwrap();
        let rows = state.context_rows();
        for (bad, why) in [
            (vec![0.1; 2 * 4 + 1], "not rows"),
            (vec![0.1; 2 * 4], "for the 5 rows"),
            ([vec![0.1; 9], vec![f32::NAN]].concat(), "row 4, speaker 1"),
            ([vec![1.5], vec![0.1; 9]].concat(), "row 0, speaker 0"),
        ] {
            let error = state.advance(&bad, 1).unwrap_err().to_string();
            assert!(error.contains(why), "{error}");
        }
        assert_eq!(state.context_rows(), rows);
    }

    #[test]
    fn a_cache_too_small_for_its_speakers_is_refused() {
        let small = SpeakerCacheConfig {
            cache_len: 3,
            ..SMALL
        };
        assert!(SpeakerCache::new(small).is_err());
        assert!(SpeakerCache::new(SpeakerCacheConfig::OFFLINE).is_ok());
        assert!(SpeakerCache::new(SpeakerCacheConfig::LOW_LATENCY).is_ok());
    }
}
