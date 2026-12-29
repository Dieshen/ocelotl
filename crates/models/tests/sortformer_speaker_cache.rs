//! The speaker cache against NVIDIA's own code, on synthetic recordings.
//!
//! `fixtures/sortformer/README.md` says where the expected frames come from and what
//! they do not cover. No model file and no GPU.

use std::collections::HashMap;

use ocelotl_models::sortformer::speaker_cache::{SpeakerCache, SpeakerCacheConfig};
use serde_json::Value;

const ONE: i64 = 65_536;
const SILENCE: i64 = -1;

/// The fixture's hash. The generating script has the same one.
fn mix(words: &[i64]) -> i64 {
    let mut h: u32 = 0x811C_9DC5;
    for word in words {
        h = (h ^ *word as u32).wrapping_mul(0x0100_0193);
    }
    h = (h ^ (h >> 16)).wrapping_mul(0x85EB_CA6B);
    h = (h ^ (h >> 13)).wrapping_mul(0xC2B2_AE35);
    i64::from(h ^ (h >> 16))
}

/// One recording: what the network would say of each frame.
struct Recipe {
    seed: i64,
    /// `[speaker, start, end, low, high]`; the last that covers a frame counts.
    segments: Vec<Vec<i64>>,
}

impl Recipe {
    /// For `speaker` at `frame`, before it varies by step.
    fn level(&self, frame: i64, speaker: i64) -> i64 {
        if frame == SILENCE {
            return 655;
        }
        let (mut low, mut high) = (64, 2_600);
        for s in &self.segments {
            if s[0] == speaker && (s[1]..s[2]).contains(&frame) {
                (low, high) = (s[3], s[4]);
            }
        }
        low + mix(&[self.seed, frame, speaker]) % (high - low)
    }

    fn probabilities(&self, frames: &[i64], step: usize, speakers: i64) -> Vec<f32> {
        let seed = self.seed + 1_000;
        let mut out = Vec::new();
        for (place, frame) in frames.iter().enumerate() {
            for speaker in 0..speakers {
                let wobble = mix(&[seed, step as i64, place as i64, speaker]) % 525 - 262;
                let value = (self.level(*frame, speaker) + wobble).clamp(32, ONE - 32);
                out.push(value as f32 / ONE as f32);
            }
        }
        out
    }
}

fn numbers(v: &Value) -> Vec<i64> {
    let v = v.as_array().expect("a list");
    v.iter().map(|n| n.as_i64().unwrap()).collect()
}

fn counts(frames: &[i64]) -> HashMap<i64, usize> {
    let mut counts = HashMap::new();
    for frame in frames {
        *counts.entry(*frame).or_default() += 1;
    }
    counts
}

/// Fails for the frames first and their order second, so the message says which moved.
fn assert_same_frames(name: &str, got: &[i64], want: &[i64]) {
    let (have, need) = (counts(got), counts(want));
    if have != need {
        let differ = |a: &HashMap<i64, usize>, b: &HashMap<i64, usize>| {
            let mut frames: Vec<i64> = a.keys().filter(|f| a.get(f) != b.get(f)).copied().collect();
            frames.sort_unstable();
            frames
        };
        panic!(
            "{name}: other FRAMES were kept. Too many or unexpected: {:?}; too few or missing: {:?}",
            differ(&have, &need),
            differ(&need, &have)
        );
    }
    if let Some(at) = got.iter().zip(want).position(|(g, w)| g != w) {
        panic!(
            "{name}: the right frames in another ORDER, first at slot {at}: {} for {}",
            got[at], want[at]
        );
    }
}

#[test]
fn the_cache_keeps_the_frames_nemo_keeps() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/sortformer/speaker_cache.json"
    );
    let fixture: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let speakers = fixture["about"]["speakers"].as_i64().unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 14);

    for value in cases {
        let size = |key: &str| value[key].as_u64().unwrap_or_else(|| panic!("{key}")) as usize;
        let segments = value["segments"].as_array().unwrap();
        let recipe = Recipe {
            seed: value["seed"].as_i64().unwrap(),
            segments: segments.iter().map(numbers).collect(),
        };
        let name = value["name"].as_str().unwrap();
        let config = if name.starts_with("offline/") {
            SpeakerCacheConfig::OFFLINE
        } else {
            SpeakerCacheConfig::LOW_LATENCY
        };
        assert_eq!(config.queue_len, size("fifo_len"), "{name}");
        assert_eq!(config.update_period, size("update_period"), "{name}");

        let (total, chunk) = (size("frames"), size("chunk_len"));
        let ahead = size("look_ahead");
        let mut state = SpeakerCache::new(config).unwrap();
        // What a model would hold as embeddings: here, each frame's number.
        let (mut cache, mut queue): (Vec<i64>, Vec<i64>) = (Vec::new(), Vec::new());
        let mut changes = value["cache_changes"].as_array().unwrap().iter().peekable();
        for (step, start) in (0..total).step_by(chunk).enumerate() {
            let end = (start + chunk).min(total);
            let seen = (start..(end + ahead).min(total)).map(|f| f as i64);
            let input: Vec<i64> = cache.iter().chain(&queue).copied().chain(seen).collect();
            let probabilities = recipe.probabilities(&input, step, speakers);

            let next = state.advance(&probabilities, end - start).unwrap();
            let before = std::mem::replace(
                &mut cache,
                next.cache
                    .iter()
                    .map(|row| row.map_or(SILENCE, |r| input[r]))
                    .collect(),
            );
            queue = input[next.queue].to_vec();

            let at = format!("{name}, step {step}");
            if let Some(want) = changes.next_if(|c| c["step"] == step) {
                assert_same_frames(&at, &cache, &numbers(&want["cache"]));
                let digest = state.probabilities().iter().fold(0, |digest, p| {
                    mix(&[digest, (p * ONE as f32).round() as i64])
                });
                assert_eq!(
                    digest,
                    want["probs_hash"].as_i64().unwrap(),
                    "{at}: the right frames with other PROBABILITIES"
                );
            } else {
                assert_same_frames(&at, &cache, &before);
            }
        }
        assert!(changes.next().is_none(), "{name}: a change never came");
        assert_eq!(queue, numbers(&value["final_queue"]), "{name}: the queue");
    }
}
